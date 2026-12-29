"""Associate hand detections with one control target across frames."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Palm:
    index: int
    xy: np.ndarray       # image-width units on both axes
    span: float
    side: str
    depth: float
    visual_track: object | None = None
    texture: np.ndarray | None = None
    inferred_side: bool = False
    excluded_track: object | None = None
    returned_from: object | None = None
    image_height: float | None = None
    track_number: int | None = None
    uncontested: bool = False
    solo: bool = False
    matched_owner: bool = False  # Unique continuation of the active wrist track among other hands.

    def texture_score(self, anchor):
        if self.texture is None or anchor is None or anchor.texture is None:
            return -1.
        return float(np.dot(self.texture, anchor.texture))

    def matches_appearance(self, anchor):
        if (anchor is None or not self.side or self.inferred_side or anchor.inferred_side
                or self.side != anchor.side or self.texture_score(anchor) < .80):
            return False
        if self.depth > 0 and anchor.depth > 0:
            ratio = self.span * self.depth / (anchor.span * anchor.depth)
            return .75 <= ratio <= 1.33
        return True


# Sample only the interior between the wrist and the two outside knuckles.
# Landmark-relative coordinates follow translation, scale and in-plane rotation.
_across = np.linspace(.15, .85, 16, dtype=np.float32)[None, :, None]
_along = np.linspace(.28, .84, 16, dtype=np.float32)[:, None, None]


def palm_texture(image, coords, width):
    wrist, index, _, pinky = (coords * width).astype(np.float32)
    if abs(float(np.linalg.det(np.stack((index - wrist, pinky - wrist))))) < 120:
        return None
    grid = wrist + _along * (index + _across * (pinky - index) - wrist)
    h, w = image.shape[:2]
    if (grid.min() < 0 or grid[..., 0].max() >= w - 1 or grid[..., 1].max() >= h - 1):
        return None
    patch = cv2.remap(image, grid, None, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = (gray - cv2.GaussianBlur(gray, (0, 0), 2)).ravel()
    detail -= detail.mean()
    norm = np.linalg.norm(detail)
    return detail / norm if norm >= 2. * np.sqrt(detail.size) else None


def candidates(result, shape, depth, scale, *, image=None):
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
        palms.append(Palm(i, xy, max(.025, span), side, z,
                          texture=palm_texture(image, coords, width) if image is not None else None,
                          image_height=height / width))
    return palms


@dataclass
class BorderReturn:
    """A measured exit and a possible reverse crossing of the same image edge."""
    palm: Palm
    stamp: float
    axis: int
    inward: int
    crossing: np.ndarray
    entry: Palm | None = None
    entry_time: float = 0.

    @classmethod
    def from_exit(cls, palm, velocity, stamp):
        if palm is None or not palm.side or palm.inferred_side or palm.depth <= 0:
            return None
        edges = [(0, 0., 1), (0, 1., -1), (1, 0., 1)]
        if palm.image_height is not None:
            edges.append((1, palm.image_height, -1))
        for axis, edge, inward in edges:
            distance = inward * (palm.xy[axis] - edge)
            speed = -inward * velocity[axis]
            if speed > .45 and 0 <= distance <= min(.12, .70 * palm.span):
                travel_time = distance / speed
                if travel_time <= .12:
                    return cls(palm, stamp, axis, inward, palm.xy + velocity * travel_time)
        return None

    def observe(self, palm, now):
        if (palm.side != self.palm.side or palm.inferred_side or palm.depth <= 0
                or palm.visual_track is None):
            return False
        if self.entry is None:
            if not .15 <= now - self.stamp <= 1.0:
                return False
            span = min(palm.span, self.palm.span)
            delta = palm.xy - self.crossing
            size_ratio = palm.span * palm.depth / (self.palm.span * self.palm.depth)
            if (abs(delta[1 - self.axis]) > min(.09, .65 * span)
                    or abs(delta[self.axis]) > min(.08, .60 * span)
                    or abs(palm.depth - self.palm.depth) > .075 or not .8 <= size_ratio <= 1.25):
                return False
            if palm.texture is not None and self.palm.texture is not None and not palm.matches_appearance(self.palm):
                return False
            self.entry, self.entry_time = palm, now
        elif palm.visual_track is not self.entry.visual_track or now - self.entry_time > 1.25:
            return False
        elif self.inward * (palm.xy[self.axis] - self.entry.xy[self.axis]) >= .06:
            # This nominates a track. Only fresh RGB-D measurements can release the EKF.
            palm.returned_from = self.palm.visual_track
        return True


class PalmIdentity:
    """Require one unambiguous hand to acquire, then follow its local trajectory."""
    def __init__(self):
        self.target = None
        self.candidates = ()
        self.track_number = 0
        self.velocity = np.zeros(2)
        self.seen = 0.
        self.empty_since = None
        self.crowded_at = -np.inf
        self.keep_owner = False
        self.release_on_empty = False
        self._guard_owner = False
        self._owner_probe = None
        self.wrist_reference = None
        self.other = None
        self.state = 'waiting'
        self.allow_bridge = False
        self.reacquired = False
        self.recovery_palm = None
        self.recovery_rival = None
        self.rival = None
        self.rival_seen = 0.
        self.rival_token = None
        self.border_return = None

    @property
    def ambiguous_palms(self):
        return self.candidates if len(self.candidates) == 2 and (
            self.state == 'ambiguous' or self._overlap()) else ()

    def _overlap(self):
        if len(self.candidates) != 2:
            return False
        first, second = self.candidates
        overlap = np.linalg.norm(first.xy - second.xy) <= .65 * min(first.span, second.span)
        separate_depth = min(first.depth, second.depth) > 0 and abs(first.depth - second.depth) > .10
        return overlap and not separate_depth

    @staticmethod
    def match_score(palm, anchor, dt, velocity=0.):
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

    def _matches_other(self, palm):
        other = self.other
        if other is None or not np.isfinite(self.match_score(palm, other, .15)):
            return False
        return np.linalg.norm(palm.xy - other.xy) + .02 < np.linalg.norm(palm.xy - self.target.xy)

    @staticmethod
    def _same_edge(a, b):
        if a.image_height is None:
            return False
        pair = np.stack((a.xy, b.xy))
        margins = np.concatenate((pair, np.array([1., a.image_height]) - pair), axis=1)
        return np.min(np.max(margins, axis=0)) <= .4 * min(a.span, b.span)

    def _observe_overlap(self, now):
        """Keep a provisional location through an overlap, never a control sample."""
        probe, self._owner_probe = self._owner_probe, None
        owner = self.target
        if (self.other is not None or not owner.side or owner.depth <= 0.
                or not self._overlap() or not 0. < now - self.seen <= .65):
            return
        first, second = self.candidates
        if min(first.depth, second.depth) <= 0. or abs(first.depth - second.depth) > .025:
            return
        previous, stamp, _ = probe or (owner, self.seen, 0)
        dt = now - stamp
        for palm in self.candidates:
            if ((palm.side and palm.side != owner.side)
                    or abs(palm.depth - owner.depth) > .06):
                continue
            # A short exit and re-entry must be at the same edge.
            if (0. < dt <= .12 and np.isfinite(self.match_score(palm, previous, dt))
                    or (probe is None and dt > .12 and self._same_edge(owner, palm)
                        and np.linalg.norm(owner.xy - palm.xy) < 2.5 * owner.span)):
                self._owner_probe = (palm, now, 0)
                break

    def _confirm_owner_return(self, palm, now):
        """Require consecutive solo observations after a possible split detection."""
        owner, other = self.target, self.other
        probe, self._owner_probe = self._owner_probe, None
        if (not owner.side or (palm.side and palm.side != owner.side)
                or not 0. < now - self.seen <= .90
                or not 0. < palm.depth or abs(palm.depth - owner.depth) > .06):
            return False
        if probe is None:
            # Both old centres must have been clipped at the same edge, at
            # essentially the same range. A separate rival remains excluded.
            if other is None or self.state != 'locked' or now - self.seen > .12:
                return False
            span = min(owner.span, other.span)
            if (not self._same_edge(owner, other) or min(owner.depth, other.depth) <= 0.
                    or abs(owner.depth - other.depth) > .025
                    or (other.side and other.side != owner.side)
                    or np.linalg.norm(owner.xy - other.xy) > span
                    or np.linalg.norm(palm.xy - owner.xy) > 1.5 * span):
                return False
            count = 1
        else:
            previous, stamp, count = probe
            dt = now - stamp
            if (not 0. < dt <= .12 or abs(palm.depth - previous.depth) > .03
                    or not np.isfinite(self.match_score(palm, previous, dt))):
                return False
            count += 1
        if count >= 3 and palm.side == owner.side and not palm.inferred_side:
            return True
        # Keep following the evidence in image space only. Until confirmed,
        # neither the active identity nor the depth reference may be updated.
        self._owner_probe = (palm, now, count)
        return False

    def _return_in_range(self):
        """Use the last validated range when only one candidate can be reached."""
        if self.wrist_reference is None or len(self.candidates) != 2:
            return None
        owner, limit = self.wrist_reference
        near, far = sorted(self.candidates, key=lambda p: p.depth)
        if (0. < near.depth <= limit < far.depth and far.depth - near.depth > .15
                and owner.depth > 0. and abs(near.depth - owner.depth) < .12
                and owner.side and near.side == owner.side
                and np.linalg.norm(near.xy - far.xy) > max(near.span, far.span)):
            return near
        return None

    def _return_beside_rival(self, palms, now):
        # Follow the already identified distractor independently. Two similar
        # palms can be separated when that track remains visible and unambiguous.
        token = self.recovery_rival
        if token is None or self.recovery_palm is None:
            self.rival = self.rival_token = None
            return None
        if self.target is not None and self.target.visual_track is token:
            self.rival, self.rival_seen, self.rival_token = self.target, self.seen, token
        dt = now - self.rival_seen
        if self.rival is None or self.rival_token is not token or not 0 < dt <= .15:
            return None
        nearby = [p for p in palms if self.match_score(p, self.rival, dt) <= .85]
        if len(nearby) != 1:
            self.rival = None
            return None
        self.rival, self.rival_seen = nearby[0], now
        if len(palms) != 2:
            return None
        owner = next(p for p in palms if p is not self.rival)
        anchor = self.recovery_palm
        separated = np.linalg.norm(owner.xy - self.rival.xy) > max(.18, .65 * (owner.span + self.rival.span))
        if (separated and anchor.side and owner.side == anchor.side and not anchor.inferred_side
                and owner.depth > 0 and anchor.depth > 0
                and .75 <= owner.span * owner.depth / (anchor.span * anchor.depth) <= 1.33):
            owner.excluded_track = token
            return owner
        return None

    def select(self, palms, detected, now):
        self.candidates = tuple(palms)
        self.reacquired = False
        self.allow_bridge = False
        if not detected and self.release_on_empty:
            # An actual empty image ends ownership, including any pending
            # rivalry. A new sole hand gets fresh depth, velocity and rings.
            self.target = self.other = self.border_return = None
            self.rival = self.rival_token = self._owner_probe = None
            self.keep_owner = self._guard_owner = False
            self.crowded_at = -np.inf
            self.velocity.fill(0.)
            self.state = 'missing'
            return None
        solo = detected == 1 and len(palms) == 1
        # Preserve the original association across intrusions. Do this before
        # the depth filter can absorb the position of a remaining bystander.
        if not self.keep_owner or self.target is None:
            self._guard_owner = False
        elif detected > 1 or self.other is not None:
            self._guard_owner = True
        if not self._guard_owner or (not solo and not self._overlap()):
            self._owner_probe = None
        if detected > 1:
            self.crowded_at = now
            # Near-identical overlapping proposals can be duplicate detections.
            # A separate or unresolved second palm invalidates the crossing.
            if self.border_return is not None and not (
                    len(palms) == detected == 2 and palms[0].side and palms[0].side == palms[1].side
                    and np.linalg.norm(palms[0].xy - palms[1].xy) < .035
                    and min(palms[0].depth, palms[1].depth) > 0
                    and abs(palms[0].depth - palms[1].depth) < .025):
                self.border_return = None
        if not detected:
            if self.empty_since is None:
                self.empty_since = now
                if (self.border_return is None and self.other is None and now - self.crowded_at > .55
                        and 0 < now - self.seen <= .15):
                    self.border_return = BorderReturn.from_exit(self.target, self.velocity, self.seen)
            if now - self.empty_since >= .55:
                self.target = self.other = None
                self._guard_owner = False
            # A resolved second hand outside the owner's LK patch need not interrupt
            # a short detector dropout. Keep the deadline tied to the last RGB match.
            separated = (self.target is not None and self.other is not None
                         and np.linalg.norm(self.target.xy - self.other.xy)
                         > max(.18, self.target.span + self.other.span))
            self.allow_bridge = (self.target is not None and 0 <= now - self.seen <= .50
                                 and (now - self.crowded_at > .30 or separated)
                                 and self.state in ('locked', 'gap'))
            self.state = 'gap' if self.allow_bridge else 'missing'
            return None
        if (self.border_return is not None and self.border_return.entry is not None
                and now - self.seen > .15):
            self.border_return = None
        self.empty_since = None
        if not palms:
            self.state = 'no_valid_palm'
            return None
        dt = now - self.seen
        # Keep ordinary two-hand association while the original track is
        # current. After it times out, a distant bystander must not keep a
        # matching, in-range hand blocked indefinitely.
        returned = self._return_in_range() if not self.keep_owner or dt > .30 else None
        if self._guard_owner and returned is None:
            if solo:
                candidate = palms[0]
                speed = self.velocity if dt <= .15 else 0.
                if (self._owner_probe is not None or self._matches_other(candidate) or not np.isfinite(
                        self.match_score(candidate, self.target, dt, speed))):
                    if not self._confirm_owner_return(candidate, now):
                        self.state = 'waiting_owner'
                        return None
                    # Require fresh depth and ring confirmation. Never carry
                    # pre-interruption velocity into a newly confirmed track.
                    self.reacquired = True
                self._guard_owner = False
            elif self._overlap() or dt > .30:
                self._observe_overlap(now)
                self.state = 'ambiguous'
                return None
        paired = returned if returned is not None else (None if solo else self._return_beside_rival(palms, now))
        matches = ([p for p in palms if p.matches_appearance(self.recovery_palm)]
                   if not solo and self.recovery_palm is not None else [])
        if paired is not None or (len(matches) == 1 and all(
                p is matches[0] or p.texture_score(self.recovery_palm) + .15
                < matches[0].texture_score(self.recovery_palm) for p in palms)):
            palm = paired if paired is not None else matches[0]
            self.reacquired = (self.target is None or dt > .30 or not np.isfinite(
                self.match_score(palm, self.target, dt, self.velocity)))
        elif solo:
            palm = palms[0]
            if self.target is not None:
                # The wrist owner check above has already excluded a rival.
                self.reacquired = (self.reacquired or self._matches_other(palm) or self.state == 'ambiguous'
                                   or self.recovery_palm is not None or dt > .55
                                   or np.linalg.norm(palm.xy - self.target.xy) > .18)
            self.other = self.rival = self.rival_token = None
        else:
            if self.target is None:
                self.state = 'waiting_single'
                return None
            velocity = self.velocity if dt <= .55 else 0.
            scores = sorted(((self.match_score(p, self.target, dt, velocity), p) for p in palms),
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
                        np.isfinite(self.match_score(p, self.other, dt)) for p in palms):
                    self.state = 'waiting_target'
                    return None
                self.reacquired = True

        # Keep this token through depth dropouts while consecutive RGB matches
        # still support the same palm. A fresh acquisition gets its own token.
        continuous = False
        if self.target is not None and not self.reacquired and 0. < dt <= .30:
            continuous = np.isfinite(self.match_score(palm, self.target, dt, self.velocity))
            if solo and not continuous and self.other is None and dt <= .15:
                # One side-label flip is common during rotation. Corroborate it
                # with the measured trajectory, range and apparent palm size.
                step = np.linalg.norm(palm.xy - self.target.xy)
                span_ratio = palm.span / self.target.span
                continuous = (step <= min(.12, .035 + 1.0 * dt) and .65 <= span_ratio <= 1.55
                              and palm.depth > 0 and self.target.depth > 0
                              and abs(palm.depth - self.target.depth) < .055)
        if not continuous:
            self.track_number += 1
            if solo and self.target is not None:
                self.reacquired = True
        palm.track_number = self.track_number
        # Count all detections, including a second hand without valid depth.
        palm.solo = solo
        palm.uncontested = solo and now - self.crowded_at > .55
        palm.matched_owner = not solo and continuous and (self.keep_owner or returned is palm)
        palm.visual_track = self.target.visual_track if continuous else object()
        if self.target is not None and not self.reacquired and .001 <= dt <= .15:
            self.velocity = .5 * self.velocity + .5 * np.clip((palm.xy-self.target.xy)/dt, -1.5, 1.5)
        else:
            self.velocity.fill(0.)
        if not self.reacquired and self.target is not None and not palm.side:
            palm.side = self.target.side
            palm.inferred_side = True
        if detected > 1:
            self.other = next((p for p in palms if p.index != palm.index), None)
        if self.border_return is not None and not self.border_return.observe(palm, now):
            self.border_return = None
        self.target, self.seen = palm, now
        self.state = 'locked'
        return palm.index
