"""Keep a Gemini 305 EKF track tied to its last measured palm across jumps."""
from collections import deque

import numpy as np

from robot_follow.perception.palm_identity import PalmIdentity


class PalmContinuity:
    reject_limit = 6

    def __init__(self):
        self.history = deque(maxlen=24)
        self.recent_sizes = deque(maxlen=48)
        self.reset()

    def reset(self):
        self.history.clear()
        self.recent_sizes.clear()
        self.initial_sizes = []
        self.size_side = None
        self.reference = self.palm = self.other = self.paired_other = None
        self.rival_track = None
        self.rival_palm = None
        self.rival_votes = self.side_votes = 0
        self.resumed = False
        self.stamp = self.sequence = None
        self.rejected = self.matches = 0
        self.holding = False
        self.decision = "waiting"
        self.match_count = 0
        self.frame_stamp = None
        self.blocked = False
        self.identity_track = None
        self.identity_votes = 0
        self.return_track = self.return_origin = self.return_direction = None

    def _previous_path_direction(self, point, palm):
        """Match a moving return against a measured section of the original path."""
        if palm is None or not palm.side:
            return None
        distant_matches = 0
        recent_direction = None
        for anchor, descriptor, direction in reversed(self.history):
            if descriptor is None or descriptor.side != palm.side:
                continue
            if (palm.texture is not None and descriptor.texture is not None
                    and palm.texture_score(descriptor) < .35):
                continue
            ratio = point[2] * palm.span / (anchor[2] * descriptor.span)
            near_in_3d = (np.linalg.norm(point - anchor) <= .055
                          and np.isfinite(PalmIdentity.match_score(palm, descriptor, .08)))
            if not .75 <= ratio <= 1.33:
                continue
            if near_in_3d:
                return direction
            if np.linalg.norm(palm.xy - descriptor.xy) <= .065:
                if recent_direction is None:
                    recent_direction = direction
                if .67 <= point[2] / anchor[2] <= 1.5:
                    return recent_direction
                # At a very different depth, a single image crossing also fits
                # a distractor. Require support from several measured path points.
                distant_matches += 1
                if distant_matches >= 3:
                    return recent_direction
        return None

    def _identify_return(self, palm, depth, competitor, *, enforce_side):
        """Weigh identity evidence independently of travel from the frozen point."""
        opposite = (self.side_votes >= 3 and palm.side and not palm.inferred_side
                    and palm.side != self.palm.side)
        if opposite and palm.visual_track is not None:
            self.rival_votes = (self.rival_votes + 1 if self.rival_palm is not None
                                and palm.visual_track is self.rival_palm.visual_track else 1)
            self.rival_palm = palm
            if self.rival_votes >= self.reject_limit:
                self.rival_track = palm.visual_track
        owner_score = palm.texture_score(self.palm)
        rival_score = palm.texture_score(self.paired_other)
        size_ratio = palm.span * depth / (self.palm.span * self.reference[2])
        owner_match = (palm.matches_appearance(self.palm) and .75 <= size_ratio <= 1.33
                       and owner_score > rival_score + .15)
        pair_match = self.rival_track is not None and palm.excluded_track is self.rival_track
        size = palm.span * depth
        learned_size = sum(.85 * size <= v <= 1.15 * size for v in self.initial_sizes) >= 3
        if not learned_size:
            learned_size = sum(.85 * size <= v <= 1.15 * size for v in self.recent_sizes) >= 3
        separated_return = (self.rival_votes >= self.reject_limit and palm.side == self.palm.side
                            and not palm.inferred_side and not self.palm.inferred_side
                            and self.rival_palm.visual_track is self.rival_track
                            and palm.visual_track is not self.rival_track
                            and np.linalg.norm(palm.xy - self.rival_palm.xy) > .18
                            and learned_size)
        border_match = (self.palm.visual_track is not None and palm.returned_from is self.palm.visual_track
                        and abs(palm.depth - depth) <= .06 and .75 <= size_ratio <= 1.33)
        owner_match |= pair_match or separated_return or (border_match and not competitor)
        if competitor and not owner_match and palm.visual_track is not None:
            self.rival_track = palm.visual_track
        same_rival = self.rival_track is not None and palm.visual_track is self.rival_track
        competitor = same_rival or (competitor and not owner_match) or (
            not pair_match and not separated_return and rival_score >= .80 and rival_score > owner_score + .15)
        if enforce_side:
            competitor |= bool(palm.side and self.palm.side and not palm.inferred_side
                               and not self.palm.inferred_side and palm.side != self.palm.side)
        return owner_match, competitor

    def _range_return(self, palm, depth):
        """Validate a depth step using the independent RGB scale and centre depth."""
        anchor = self.palm
        if (not palm.side or palm.side != anchor.side or palm.inferred_side or anchor.inferred_side
                or palm.depth <= 0 or anchor.depth <= 0 or abs(palm.depth - depth) > .04):
            return False
        depth_step = depth - self.reference[2]
        centre_step = palm.depth - anchor.depth
        if abs(centre_step) < .08 or centre_step * depth_step <= 0:
            return False
        size_ratio = palm.span * depth / (anchor.span * self.reference[2])
        return (.86 <= size_ratio <= 1.16 and abs(depth_step) >= .10
                and np.linalg.norm(palm.xy - anchor.xy) <= .10)

    def _confirm_return(self, point, palm, stamp, dt, offset, error, visual_match, competitor, owner_match):
        # Seed a returning track near the original palm; once seeded, match
        # successive RGB frames on that track even as the hand keeps moving.
        near = min(error, np.linalg.norm(offset)) <= .045 and abs(offset[2]) <= .035
        token = palm.visual_track if palm is not None else None
        moving_return = False
        if self.palm is not None:
            near = near and palm is not None and np.isfinite(PalmIdentity.match_score(palm, self.palm, dt))
            if palm is not None and self.palm.side and palm.side == self.palm.side:
                ratio = palm.span * point[2] / (self.palm.span * self.reference[2])
                gap = stamp - self.stamp
                reach = min(.18, .045 + .95 * gap)
                moving_return = (0 < gap <= .75 and .65 <= ratio <= 1.55
                                 and np.linalg.norm(offset) <= reach)
        if owner_match and not competitor and token is not None:
            self.identity_votes = self.identity_votes + 1 if token is self.identity_track else 1
            self.identity_track = token
            if self.identity_votes >= 3:
                return True
        else:
            self.identity_votes = 0
        continuing = token is not None and token is self.return_track
        direction = None
        if not (near or visual_match or continuing or competitor):
            direction = self._previous_path_direction(point, palm)
        if competitor or not (near or visual_match or continuing or moving_return or direction is not None):
            self.matches = 0
            self.return_track = self.return_origin = None
        else:
            if not continuing:
                if self.return_track is not None:
                    self.matches = 0
                self.return_origin = point.copy() if (moving_return or direction is not None) and not near else None
                self.return_direction = direction if direction is not None else offset
            self.return_track = token
            self.matches += 1
        # A displaced return must actually travel from the old trajectory.
        # A stationary substitute cannot confirm itself by repeating a point.
        moving_confirmed = self.return_origin is None or near or visual_match
        if not moving_confirmed:
            travel = point - self.return_origin
            distance = np.linalg.norm(travel)
            projection = abs(np.dot(travel, self.return_direction))
            # A hand can retrace the same path in either direction.
            moving_confirmed = (distance >= .015 and projection >=
                                .65 * distance * max(np.linalg.norm(self.return_direction), 1e-6))
        return self.matches >= 3 and moving_confirmed

    def permits_pinch(self, palm, *, fresh, rejected):
        if palm is None or self.palm is None or self.holding or self.blocked:
            return False
        if fresh:
            return not rejected and palm is self.palm
        return (palm.visual_track is not None and palm.visual_track is self.palm.visual_track
                and not (palm.side and self.palm.side and palm.side != self.palm.side))

    def observe(self, point, palm, other, sequence, stamp, velocity, *, fresh, predicted=None):
        """Return False for every control tick using a rejected or unconfirmed frame."""
        self.resumed = False
        if not fresh:
            self.decision = "no_fresh_depth"
            self.match_count = 0
            self.matches = 0
            self.rejected = 0
            self.return_track = None
            self.identity_votes = 0
            # LK and frozen depth can bridge nearby motion, but cannot introduce
            # a distant target or cast a vote for releasing the hold.
            near = point is None or self.reference is None or np.linalg.norm(point - self.reference) <= .06
            return not self.blocked and near
        if sequence == self.sequence:
            return not self.blocked
        if self.frame_stamp is not None and not 0 < stamp - self.frame_stamp <= .15:
            self.rejected = self.matches = 0
            self.return_track = None
            self.identity_votes = 0
        self.match_count = 0
        self.decision = "accepted"
        self.frame_stamp = stamp
        self.sequence = sequence
        if self.reference is not None:
            dt = np.clip(stamp - self.stamp, 0., .08)
            step = velocity * dt
            step *= min(1., .035 / max(np.linalg.norm(step), 1e-9))
            offset = point - self.reference
            error = np.linalg.norm(offset - step)
            # A known competing palm can be selected upstream after it stays solo.
            competitor = (self.other is not None and palm is not None and self.palm is not None
                          and np.linalg.norm(self.other.xy - self.palm.xy) > .075
                          and np.isfinite(PalmIdentity.match_score(palm, self.other, dt))
                          and np.linalg.norm(palm.xy - self.other.xy) + .02
                          < np.linalg.norm(palm.xy - self.palm.xy))
            same_track = (palm is not None and self.palm is not None
                          and palm.visual_track is not None and palm.visual_track is self.palm.visual_track)
            # Fresh RGB matches can explain lateral travel during a depth gap,
            # even when the old constant-velocity prediction lags behind.
            visual_match = same_track and abs(offset[2]) <= .06
            close = error <= .06 + np.linalg.norm(step)
            if predicted is not None:
                close = close and np.linalg.norm(point - predicted) <= .06 + 2 * np.linalg.norm(step)
            long_gap = palm is not None and self.palm is not None and stamp - self.stamp > .75 and not same_track
            range_return = (same_track and .12 <= stamp - self.stamp <= .75
                            and other is None and self.other is None and self._range_return(palm, point[2]))
            owner_match = False
            if palm is not None and self.palm is not None and (self.blocked or long_gap or competitor or range_return):
                owner_match, competitor = self._identify_return(
                    palm, point[2], competitor, enforce_side=self.holding or long_gap)
                owner_match |= range_return and not competitor
            if self.holding or long_gap or (not (close or visual_match) or competitor):
                if not self._confirm_return(point, palm, stamp, dt, offset, error, visual_match, competitor, owner_match):
                    self.match_count = max(self.matches, self.identity_votes)
                    self.decision = ("competing_palm" if competitor else
                                     "confirming_return" if self.match_count else "unmatched_jump")
                    self.blocked = True
                    self.rejected += 1
                    if not self.holding and self.rejected >= self.reject_limit:
                        self.holding = True
                        self.matches = self.identity_votes = 0
                    return False
                self.match_count = max(self.matches, self.identity_votes)
                self.decision = "confirmed_return"
                self.resumed = self.holding or long_gap or range_return
        self.return_track = self.return_origin = None
        self.rejected = self.matches = self.identity_votes = 0
        self.holding = False
        self.blocked = False
        if self.reference is not None and 0 < stamp - self.stamp <= .15:
            delta = point - self.reference
            if np.linalg.norm(delta) >= .005:
                self.history.append((self.reference, self.palm, delta))
        self.rival_track = self.rival_palm = None
        self.rival_votes = 0
        if palm is None or not palm.side or palm.inferred_side:
            self.side_votes = 0
        elif self.palm is not None and self.palm.side == palm.side:
            self.side_votes += 1
        else:
            self.side_votes = 1
        if self.side_votes >= 3:
            if palm.side != self.size_side:
                self.initial_sizes.clear()
                self.recent_sizes.clear()
                self.size_side = palm.side
            size = palm.span * point[2]
            self.recent_sizes.append(size)
            if len(self.initial_sizes) < 8:
                self.initial_sizes.append(size)
        self.reference = point.copy()
        self.stamp = stamp
        if other is not None and palm is not None and np.linalg.norm(other.xy - palm.xy) > .075:
            self.paired_other = other
        self.palm, self.other = palm, other
        return True
