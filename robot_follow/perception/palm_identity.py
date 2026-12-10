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
        self.solo_since = None
        self.last_frame_time = -np.inf
        self.crowded_at = -np.inf
        self.other = None
        self.state = 'waiting'
        self.allow_bridge = False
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

    def _track_other(self, palm):
        other = self.other
        if other is None or not np.isfinite(self._score(palm, other, .15)):
            return False
        if np.linalg.norm(palm.xy - other.xy) + .02 >= np.linalg.norm(palm.xy - self.target.xy):
            return False
        self.other = palm
        return True

    def select(self, palms, detected, now):
        self.reacquired = False
        self.allow_bridge = False
        solo = detected == 1 and len(palms) == 1
        if not solo:
            self.solo_since = None
        elif self.solo_since is None or not 0 < now - self.last_frame_time <= .15:
            self.solo_since = now
        self.last_frame_time = now
        if detected > 1:
            self.crowded_at = now
        if not detected:
            if self.empty_since is None:
                self.empty_since = now
            if now - self.empty_since >= .55:
                self.target = self.other = None
            # A resolved second hand outside the owner's LK patch need not interrupt
            # a short detector dropout. Keep the deadline tied to the last RGB match.
            separated = (self.target is not None and self.other is not None
                         and np.linalg.norm(self.target.xy - self.other.xy)
                         > max(.18, self.target.span + self.other.span))
            self.allow_bridge = (self.target is not None and 0 <= now - self.seen <= .20
                                 and (now - self.crowded_at > .30 or separated)
                                 and self.state in ('locked', 'gap'))
            self.state = 'gap' if self.allow_bridge else 'missing'
            return None
        self.empty_since = None
        if not palms:
            self.state = 'no_valid_palm'
            return None
        dt = now - self.seen
        if solo:
            palm = palms[0]
            if self.target is not None:
                competing = self._track_other(palm)
                if competing and now - self.solo_since < .15:
                    self.state = 'waiting_target'
                    return None
                # A single measured palm can move quickly or flip handedness.
                # Reset motion history only when its image trajectory is discontinuous.
                self.reacquired = competing or dt > .55 or np.linalg.norm(palm.xy - self.target.xy) > .18
                if competing:
                    self.other = None
        else:
            if self.target is None:
                self.state = 'waiting_single'
                return None
            velocity = self.velocity if dt <= .55 else 0.
            scores = sorted(((self._score(p, self.target, dt, velocity), p) for p in palms),
                            key=lambda item: item[0])
            if not scores or not np.isfinite(scores[0][0]):
                self.state = 'waiting_target'
                return None
            score, palm = scores[0]
            if len(scores) > 1 and scores[1][0] - score < .40:
                self.state = 'ambiguous'
                return None
            if (self.other is not None
                    and not (self.target.side and palm.side == self.target.side
                             and self.other.side and self.other.side != palm.side)
                    and np.linalg.norm(palm.xy - self.other.xy) + .02
                    < np.linalg.norm(palm.xy - self.target.xy)):
                self.state = 'ambiguous'
                return None
            if dt > .55:
                # Both old tracks must match separate current palms after a gap.
                if self.other is None or not any(p.index != palm.index and
                        np.isfinite(self._score(p, self.other, dt)) for p in palms):
                    self.state = 'waiting_target'
                    return None
                self.reacquired = True

        if self.target is not None and not self.reacquired and .001 <= dt <= .15:
            self.velocity = .5 * self.velocity + .5 * np.clip((palm.xy-self.target.xy)/dt, -1.5, 1.5)
        else:
            self.velocity.fill(0.)
        if not self.reacquired and self.target is not None and not palm.side:
            palm.side = self.target.side
        if detected > 1:
            self.other = next((p for p in palms if p.index != palm.index), None)
        elif now - self.crowded_at > .55:
            self.other = None
        self.target, self.seen = palm, now
        self.state = 'locked'
        return palm.index
