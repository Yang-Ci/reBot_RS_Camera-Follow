"""Associate Gemini 305 hand detections with one control target across frames."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Palm:
    index: int
    xy: np.ndarray       # image-width units on both axes
    span: float
    side: str
    depth: float


def candidates(result, shape, depth, scale):
    height, width = shape
    aligned = depth is not None and depth.shape == shape
    palms = []
    for i, hand in enumerate(result.hand_landmarks):
        coords = np.array([(hand[k].x, hand[k].y * height / width) for k in (0, 5, 9, 17)])
        if not np.isfinite(coords).all():
            continue
        xy = coords[2]
        u, v = np.rint(xy * width).astype(int)
        if not (0 <= u < width and 0 <= v < height):
            continue
        span = max(np.linalg.norm(coords[1] - coords[3]), np.linalg.norm(coords[0] - xy))
        sides = result.handedness[i] if i < len(result.handedness) else []
        side = sides[0].category_name if sides and sides[0].score >= .85 else ''
        z = 0.
        if aligned:
            patch = depth[max(0,v-2):v+3, max(0,u-2):u+3]
            valid = patch[patch > 0] * scale
            if len(valid) >= 8 and np.ptp(np.percentile(valid, [20, 80])) < .045:
                z = float(np.median(valid))
        palms.append(Palm(i, xy, max(.025, span), side, z))
    return palms


class PalmIdentity:
    """Require one unambiguous hand to acquire, then follow its local trajectory."""
    def __init__(self):
        self.target = None
        self.velocity = np.zeros(2)
        self.seen = 0.
        self.empty_since = None
        self.confirmations = 0
        self.crowded_at = -np.inf
        self.other = None
        self.state = 'waiting'
        self.allow_bridge = False

        self.pending = None
        self.pending_seen = 0.
        self.pending_count = 0
        self.reacquired = False

    @staticmethod
    def _score(palm, anchor, dt, velocity=0.):
        predicted = anchor.xy + velocity * min(dt, .08)
        distance = np.linalg.norm(palm.xy - predicted)
        radius = np.clip(.85 * anchor.span + min(dt, .15) * .35, .055, .18)
        ratio = palm.span / anchor.span
        if (distance > radius or not .55 <= ratio <= 1.8
                or (anchor.side and palm.side and anchor.side != palm.side)):
            return np.inf
        dz = abs(palm.depth - anchor.depth) if palm.depth and anchor.depth else 0.
        if dz > .10 + .6 * min(dt, .2):
            return np.inf
        return distance / radius + .4 * abs(np.log(ratio)) + 2. * dz

    def _confirm_return(self, palm, now):
        owner, other = self.target, self.other
        if owner.side and palm.side and owner.side != palm.side:
            self.pending = None
            return False
        if self.crowded_at >= self.seen or other is not None:
            # After a crossing, a lone survivor can be the other hand.
            owner_dist = np.linalg.norm(palm.xy - owner.xy)
            side_identifies_owner = (other is not None and palm.side and palm.side == owner.side
                                     and other.side and palm.side != other.side)
            if not side_identifies_owner and (
                    owner_dist > max(.055, min(.18, owner.span * 1.2))
                    or (other is None and not (palm.side and palm.side == owner.side
                                               and owner_dist <= .055))
                    or (other is not None and np.linalg.norm(palm.xy - other.xy) <= owner_dist + .02)):
                self.pending = None
                return False
        dt = now - self.pending_seen
        same_candidate = (self.pending is not None and 0 < dt <= .15
                          and np.isfinite(self._score(palm, self.pending, dt)))
        self.pending_count = self.pending_count + 1 if same_candidate else 1
        self.pending, self.pending_seen = palm, now
        return self.pending_count >= 3

    def select(self, palms, detected, now):
        self.reacquired = False
        if detected != 1 or len(palms) != 1:
            self.pending = None
        self.allow_bridge = False
        if detected > 1:
            self.crowded_at = now
        if not detected:
            if self.empty_since is None:
                self.empty_since = now
            if now - self.empty_since >= .55 or self.confirmations < 3:
                self.target = self.other = None
                self.crowded_at = -np.inf
                self.confirmations = 0
            self.allow_bridge = (self.target is not None and now - self.seen <= .15
                                 and now - self.crowded_at > .30 and self.state in ('locked', 'gap'))
            self.state = 'gap' if self.allow_bridge else 'missing'
            return None
        self.empty_since = None
        if self.confirmations < 3 and (detected != 1 or len(palms) != 1):
            self.target = None
            self.confirmations = 0
            self.state = 'waiting_single'
            return None
        dt = now - self.seen
        if self.confirmations < 3:
            palm = palms[0]
            if self.target is None or dt > .15 or not np.isfinite(self._score(palm, self.target, dt, self.velocity)):
                self.confirmations = 0
                self.velocity.fill(0.)
            self.confirmations += 1
        elif dt > .55:
            if (detected != 1 or len(palms) != 1 or now - self.crowded_at <= .30
                    or not self._confirm_return(palms[0], now)):
                self.state = 'waiting_target'
                return None
            palm = palms[0]
            self.pending = None
            self.reacquired = True
        else:
            scores = sorted(((self._score(p, self.target, dt, self.velocity), p) for p in palms), key=lambda item: item[0])
            if not scores or not np.isfinite(scores[0][0]):
                self.state = 'waiting_target'
                return None
            score, palm = scores[0]
            if ((len(scores) > 1 and scores[1][0] - score < .40)
                    or (self.other is not None and now - self.crowded_at < .30
                        and not (self.target.side and palm.side == self.target.side
                                 and self.other.side and self.other.side != palm.side)
                        and np.linalg.norm(palm.xy-self.other.xy) + .02
                        < np.linalg.norm(palm.xy-self.target.xy))):
                self.state = 'ambiguous'
                return None
        if self.target is not None and .001 <= dt <= .15 and self.confirmations > 1:
            self.velocity = .5 * self.velocity + .5 * np.clip((palm.xy-self.target.xy)/dt, -1.5, 1.5)
        else:
            self.velocity.fill(0.)
        # Carry reliable handedness across frames with weak classification.
        if self.target is not None and self.confirmations > 1 and not palm.side:
            palm.side = self.target.side
        if detected > 1:
            self.other = next((p for p in palms if p.index != palm.index), None)
        self.target, self.seen = palm, now
        self.state = 'locked' if self.confirmations >= 3 else 'acquiring'
        return palm.index if self.state == 'locked' else None
