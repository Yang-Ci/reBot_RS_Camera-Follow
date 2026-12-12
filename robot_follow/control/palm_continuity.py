"""Keep a Gemini 305 EKF track tied to its last measured palm across jumps."""
from collections import deque

import numpy as np

from robot_follow.perception.palm_identity import PalmIdentity


class PalmContinuity:
    reject_limit = 6

    def __init__(self):
        self.history = deque(maxlen=24)
        self.recent_sizes = deque(maxlen=48)
        self.solo_samples = deque(maxlen=3)
        self.reset()

    def reset(self):
        self.history.clear()
        self.solo_samples.clear()
        self.image_velocity = self.last_image_step = None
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
        self.identity_conflict = False
        self.conflicting_side = None
        self.lookalikes = ()
        self.decision = "waiting"
        self.match_count = 0
        self.frame_stamp = None
        self.blocked = False
        self.identity_track = None
        self.identity_votes = 0
        self.return_track = self.return_origin = self.return_direction = None

    def expire_blocked(self, now, timeout):
        # Count elapsed time since an accepted measurement even when intermittent
        # flow/depth gaps keep breaking the consecutive rejection counter.
        if self.blocked and self.stamp is not None and now - self.stamp >= timeout:
            self.holding = True

    def _solo_return(self, palm, point, stamp, same_track):
        """Confirm a range change or a fast sweep without admitting a stationary substitute."""
        anchor = self.palm
        gap = stamp - self.stamp
        if (anchor is None or palm is None or not anchor.uncontested or not palm.uncontested
                or self.side_votes < 3 or not palm.side or palm.side != anchor.side
                or palm.inferred_side or anchor.inferred_side or palm.visual_track is None
                or not 0 < gap <= .75 or min(anchor.depth, palm.depth) <= 0
                or abs(palm.depth - point[2]) > .025 or abs(anchor.depth - self.reference[2]) > .025
                or (anchor.texture is not None and palm.texture is not None
                    and palm.texture_score(anchor) < .35)):
            self.solo_samples.clear()
            return False

        dz = point[2] - self.reference[2]
        delta = palm.xy - anchor.xy
        size_ratio = palm.span * point[2] / (anchor.span * self.reference[2])
        # The ordinary visual match covers <=6 cm and _range_return covers
        # >=10 cm. In between, require actual inverse change in the RGB span.
        if same_track:
            expected = self.reference[2] / point[2] - 1.
            measured = palm.span / anchor.span - 1.
            valid = (.06 < abs(dz) < .10 and abs(palm.depth - anchor.depth - dz) <= .02
                     and .91 <= size_ratio <= 1.09 and .5 <= measured / expected <= 1.5
                     and np.linalg.norm(delta) <= .10)
        else:
            valid = (self.image_velocity is not None and abs(dz) <= .06
                     and .85 <= size_ratio <= 1.15 and gap <= .40)
        samples = self.solo_samples
        if not valid:
            samples.clear()
            return False
        if samples:
            previous, last, last_time = samples[-1]
            if (palm.visual_track is not previous.visual_track or not 0 < stamp - last_time <= .12
                    or abs(point[2] - last[2]) > .04):
                samples.clear()
        if not same_track and not samples:
            # The first point must be on the incoming path. Allow a turn only
            # after this check, with two more observations on this RGB track.
            prediction = self.image_velocity * gap
            distance = np.linalg.norm(delta)
            if (gap > .22 or distance < .09 or np.linalg.norm(prediction) < .06
                    or np.linalg.norm(delta - prediction) > .045 + .45 * gap
                    or delta @ prediction < .90 * distance * np.linalg.norm(prediction)):
                return False
        samples.append((palm, point.copy(), stamp))
        if len(samples) < 3:
            return False
        if same_track:
            return True
        first = samples[1][1][:2] - samples[0][1][:2]
        second = point[:2] - samples[1][1][:2]
        return (np.linalg.norm(first + second) >= .015 and first @ second > 0.
                and min(np.linalg.norm(first), np.linalg.norm(second)) >= .003)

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
        if self.lookalikes:
            # Only use texture if it can distinguish the return from at least
            # one of the two overlapping proposals. Edge/pair evidence below
            # remains usable without image texture.
            if any(p.texture is None for p in self.lookalikes):
                rival_score = max(rival_score, owner_score)
            else:
                rival_score = max(rival_score, min(palm.texture_score(p) for p in self.lookalikes))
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
                needs_travel = bool(self.lookalikes) or ((moving_return or direction is not None) and not near)
                self.return_origin = point.copy() if needs_travel else None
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
        if self.lookalikes and self.return_origin is not None:
            # A lookalike remaining stationary at the crossing cannot vote
            # itself back in. Require motion on the independently matched path.
            moving_confirmed &= np.linalg.norm(point - self.return_origin) >= .015
        return self.matches >= 3 and moving_confirmed

    def _resolve_overlap(self, palm, point, stamp, offset, owner_match, competitor):
        if palm is None or self.palm is None or competitor:
            return False, True
        if owner_match:
            return True, False
        if palm.texture is not None and self.palm.texture is not None and palm.texture_score(self.palm) < .35:
            return False, True
        size_ratio = point[2] * palm.span / (self.reference[2] * self.palm.span)
        if (not palm.side or palm.inferred_side or palm.side != (self.palm.side or self.size_side)
                or not .65 <= size_ratio <= 1.55):
            return False, True
        # Three measured owner-side frames can rejoin a turning hand without
        # requiring it to travel along the frozen velocity vector.
        gap = stamp - self.stamp
        moving_owner = (not self.lookalikes and self.conflicting_side is not None and palm.side != self.conflicting_side
                        and 0 < gap <= .55 and np.linalg.norm(offset) <= min(.18, .045 + .95 * gap))
        return moving_owner, False

    def permits_pinch(self, palm, *, fresh, rejected):
        if palm is None or self.palm is None or self.holding or self.blocked:
            return False
        if fresh:
            return not rejected and palm is self.palm
        return (palm.visual_track is not None and palm.visual_track is self.palm.visual_track
                and not (palm.side and self.palm.side and palm.side != self.palm.side))

    def observe(self, point, palm, other, sequence, stamp, velocity, *, fresh, predicted=None, ambiguous_palms=()):
        """Return False for every control tick using a rejected or unconfirmed frame."""
        self.resumed = False
        # RGB ambiguity also arrives on frames with no usable range (and hence
        # no new measurement sequence). Stop both actuators on that very tick.
        conflicting_track = False
        if fresh and self.palm is not None and palm is not None:
            broken_track = (palm.visual_track is not None and self.palm.visual_track is not None
                            and palm.visual_track is not self.palm.visual_track)
            opposite = (palm.side and self.palm.side and palm.side != self.palm.side
                        and not palm.inferred_side and not self.palm.inferred_side)
            if (broken_track and opposite and self.side_votes >= 3 and 0 < stamp - self.stamp <= .55
                    and np.linalg.norm(palm.xy - self.palm.xy) <= .18):
                conflicting_track = True
                self.conflicting_side = palm.side
        if ambiguous_palms or conflicting_track:
            if len(ambiguous_palms) == 2:
                a, b = ambiguous_palms
                if a.side == b.side and not a.inferred_side and not b.inferred_side:
                    self.lookalikes = ambiguous_palms
                elif (self.palm is not None and self.side_votes >= 3 and a.side and b.side and a.side != b.side
                      and not a.inferred_side and not b.inferred_side and self.palm.side in (a.side, b.side)):
                    self.conflicting_side = b.side if self.palm.side == a.side else a.side
            self.blocked = self.holding = self.identity_conflict = True
            self.matches = self.match_count = self.identity_votes = 0
            self.return_track = self.return_origin = None
            self.solo_samples.clear()
            self.decision = "ambiguous_owner"
            return False
        if not fresh:
            self.solo_samples.clear()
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
            if self.identity_conflict:
                owner_match, competitor = self._resolve_overlap(palm, point, stamp, offset, owner_match, competitor)
                if not competitor and palm is not None:
                    # A hand can rotate through an overlap, then re-enter the
                    # old palm-sized image region at the original range.
                    near_anchor = (palm.side and palm.side == self.palm.side and not palm.inferred_side
                                   and palm.depth > 0 and abs(palm.depth - point[2]) <= .035
                                   and abs(offset[2]) <= .045 and np.linalg.norm(palm.xy - self.palm.xy)
                                   <= min(.10, 1.25 * self.palm.span))
                    visual_match = visual_match or near_anchor or self._range_return(palm, point[2])
            if self.holding or long_gap or (not (close or visual_match) or competitor):
                if (self.identity_conflict or competitor or self.rival_track is not None
                        or self.other is not None or other is not None):
                    self.solo_samples.clear()
                    solo_return = False
                else:
                    solo_return = self._solo_return(palm, point, stamp, same_track)
                if not solo_return and not self._confirm_return(
                        point, palm, stamp, dt, offset, error, visual_match, competitor, owner_match):
                    self.match_count = max(self.matches, self.identity_votes, len(self.solo_samples))
                    self.decision = ("competing_palm" if competitor else
                                     "confirming_return" if self.match_count else "unmatched_jump")
                    self.blocked = True
                    self.rejected += 1
                    if not self.holding and self.rejected >= self.reject_limit:
                        self.holding = True
                        self.matches = self.identity_votes = 0
                    return False
                self.match_count = max(self.matches, self.identity_votes, len(self.solo_samples))
                self.decision = "confirmed_return"
                self.resumed = self.holding or long_gap or range_return or solo_return
        self.solo_samples.clear()
        self.image_velocity = None
        if (self.palm is not None and palm is not None and not self.blocked
                and self.palm.uncontested and palm.uncontested and palm.visual_track is not None
                and palm.visual_track is self.palm.visual_track and .01 <= stamp - self.stamp <= .12):
            speed = (palm.xy - self.palm.xy) / (stamp - self.stamp)
            # A single noisy jump must not establish an incoming sweep.
            prior = self.last_image_step
            if (prior is not None and min(np.linalg.norm(prior), np.linalg.norm(speed)) > .35
                    and prior @ speed > .85 * np.linalg.norm(prior) * np.linalg.norm(speed)):
                self.image_velocity = (prior + speed) * .5
            self.last_image_step = speed
        else:
            self.last_image_step = None
        self.return_track = self.return_origin = None
        self.rejected = self.matches = self.identity_votes = 0
        self.holding = self.identity_conflict = False
        self.conflicting_side = None
        self.lookalikes = ()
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
