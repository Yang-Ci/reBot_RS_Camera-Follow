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
    flow_window_s = .20
    solo_return_delay = .25

    def __init__(self, *, max_return_depth=0.):
        self.max_return_depth = max_return_depth
        self.target = None
        self.velocity = np.zeros(2)
        self.seen = 0.
        self.empty_since = None
        self.confirmations = 0
        self.crowded_at = -np.inf
        self.other = None
        self.other_seen = -np.inf
        self.overlap_at = -np.inf
        self.frame_candidates = ()
        self.reason = ''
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

    def supports_flow(self, uv, width, now):
        """Validate a short optical-flow step without changing the locked identity."""
        owner = self.target
        age = now - self.seen
        palms = self.frame_candidates
        if owner is None or not 0 <= age <= self.flow_window_s or not owner.depth or not palms:
            return False
        if len(palms) == 1 and now - self.crowded_at <= .30:
            if self.reason != 'confirm_next_frame' or not owner.side or palms[0].side != owner.side:
                return False
        predicted = owner.xy + self.velocity * min(age, .08)
        xy = np.asarray(uv, dtype=float) / width
        if np.linalg.norm(xy - predicted) > min(.14, max(.05, owner.span)):
            return False
        # All current detections must support the same local image motion.
        # This does not assign landmarks, a new identity, or an axial target.
        if len(palms) == 2:
            a, b = palms
            if (np.linalg.norm(a.xy - b.xy) > .05 or abs(a.depth - b.depth) > .04
                    or (a.side and b.side and a.side != b.side)
                    or (owner.side and any(p.side and p.side != owner.side for p in palms))):
                return False
        return all(p.depth > 0 and abs(p.depth - owner.depth) <= .08
                   and .65 <= p.span / owner.span <= 1.55
                   and np.linalg.norm(p.xy - xy) <= min(.05, .45 * owner.span)
                   for p in palms)

    def _solo_conflict(self, palm, now, owner_score):
        other, owner = self.other, self.target
        age = now - self.other_seen
        if other is None or (age > .55 and now - self.overlap_at > .15):
            return ''
        d_other = np.linalg.norm(palm.xy - other.xy)
        d_owner = np.linalg.norm(palm.xy - owner.xy)
        if (d_other > min(.15, max(.055, other.span + .25 * age)) or d_other > d_owner + .02
                or (palm.side and other.side and palm.side != other.side)):
            return ''
        # The pixel can pass across the other palm's last position. Compare
        # shape, depth and predicted owner motion before assigning that identity.
        other_score = self._score(palm, other, age)
        if np.isfinite(owner_score) and owner_score + .40 < other_score:
            return ''
        if np.isfinite(other_score) and other_score + .40 < owner_score:
            return 'other_hand'
        return 'overlap'

    def _matches_physical_size(self, palm):
        owner = self.target
        if not (palm.side and palm.side == owner.side and owner.depth > 0
                and 0 < palm.depth <= self.max_return_depth):
            return False
        # Apparent span scales inversely with range for a similar hand pose.
        scale = (palm.span * palm.depth) / (owner.span * owner.depth)
        return .75 <= scale <= 1.33

    def _confirm_return(self, palm, now, *, solo, scaled_return=False):
        owner = self.target
        side_matches = bool(palm.side and palm.side == owner.side)
        depth_matches = bool(palm.depth and owner.depth and abs(palm.depth - owner.depth) <= .12)
        near_owner = np.linalg.norm(palm.xy - owner.xy) <= max(.055, owner.span)
        side_conflict = bool(palm.side and owner.side and not side_matches)
        # A left/right classification can flip when the palm turns. Once the
        # old track has expired, allow a consistent solo candidate at similar depth.
        solo_return = (side_conflict and solo and now - self.seen >= self.solo_return_delay
                       and now - self.crowded_at >= self.solo_return_delay and depth_matches)
        if ((side_conflict and not solo_return)
                or (not scaled_return and not .55 <= palm.span / owner.span <= 1.8)
                or not (near_owner or side_matches or depth_matches)):
            self.pending = None
            return False
        # After a crossing require corroboration before accepting a relocated palm.
        if now - self.crowded_at <= .30 and not near_owner and not (scaled_return or (side_matches and depth_matches)):
            self.pending = None
            return False
        dt = now - self.pending_seen
        same_candidate = (self.pending is not None and 0 < dt <= .15
                          and np.isfinite(self._score(palm, self.pending, dt)))
        self.pending_count = self.pending_count + 1 if same_candidate else 1
        self.pending, self.pending_seen = palm, now
        return self.pending_count >= (3 if solo_return or scaled_return else 2)

    def select(self, palms, detected, now):
        self.reacquired = False
        self.frame_candidates = tuple(palms)
        self.reason = ''
        if not palms or detected != len(palms):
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
            self.allow_bridge = (self.target is not None and now - self.seen <= self.flow_window_s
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
        else:
            scores = sorted(((self._score(p, self.target, dt, self.velocity), p) for p in palms),
                            key=lambda item: item[0])
            if not scores:
                self.state = 'waiting_target'
                return None
            score, palm = scores[0]
            solo = detected == len(palms) == 1
            conflict = self._solo_conflict(palm, now, score) if solo else ''
            if conflict:
                self.reason = conflict
                if conflict == 'other_hand':
                    self.other, self.other_seen = palm, now
                else:
                    # A tie supplies no evidence for moving either identity's anchor.
                    self.overlap_at = now
                self.pending = None
                self.state = 'ambiguous' if conflict == 'overlap' else 'waiting_target'
                return None
            scaled_return = False
            if (not np.isfinite(score) and dt >= .55 and detected == len(palms) and
                    (not solo or not .55 <= palm.span / self.target.span <= 1.8)):
                # With two hands, require an explicit opposite label on every rival.
                matches = [p for p in palms if self._matches_physical_size(p)
                           and (solo or all(q is p or (q.side and q.side != p.side) for q in palms))]
                if len(matches) == 1:
                    palm = matches[0]
                    scaled_return = True
            if not scaled_return and len(scores) > 1 and (not np.isfinite(score) or scores[1][0] - score < .40):
                self.pending = None
                self.state = 'ambiguous'
                return None
            if not solo and not scaled_return and (detected != len(palms) or not np.isfinite(score)):
                self.state = 'waiting_target'
                return None
            if (not np.isfinite(score) or dt > .55
                    or (solo and (self.state == 'ambiguous' or self.pending is not None))):
                if not self._confirm_return(palm, now, solo=solo, scaled_return=scaled_return):
                    self.reason = 'confirm_next_frame' if self.pending is not None else 'owner_mismatch'
                    self.state = 'waiting_target'
                    return None
                self.reacquired = True
            self.pending = None
        if not self.reacquired and self.target is not None and .001 <= dt <= .15 and self.confirmations > 1:
            self.velocity = .5 * self.velocity + .5 * np.clip((palm.xy-self.target.xy)/dt, -1.5, 1.5)
        else:
            self.velocity.fill(0.)
        # Carry reliable handedness across frames with weak classification.
        if self.target is not None and self.confirmations > 1 and not palm.side:
            palm.side = self.target.side
        self.overlap_at = -np.inf
        if detected > 1:
            self.other_seen = now
            self.other = next((p for p in palms if p.index != palm.index), None)
        self.target, self.seen = palm, now
        self.state = 'locked' if self.confirmations >= 3 else 'acquiring'
        return palm.index if self.state == 'locked' else None
