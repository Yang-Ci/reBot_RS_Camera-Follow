"""Accept a single measured Gemini 305 palm immediately. Resolve identity only in multi-hand scenes."""
from collections import deque
from dataclasses import replace

import numpy as np

from robot_follow.perception.palm_identity import PalmIdentity


class PalmContinuity:
    reject_limit = 6

    def __init__(self):
        self.history = deque(maxlen=24)
        self.recent_sizes = deque(maxlen=48)
        self.owner_views = deque(maxlen=48)
        self.return_samples = deque(maxlen=3)
        self.reset()

    def reset(self):
        self.return_samples.clear()
        self.pair_overlap = False
        self.solo_acquired = False
        self.warmup = None
        self.return_moving = False
        self.history.clear()
        self.recent_sizes.clear()
        self.owner_views.clear()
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
        self.owner_similarity = None
        self.decision = "waiting"
        self.match_count = 0
        self.frame_stamp = None
        self.blocked = False
        self.identity_track = None
        self.identity_votes = 0
        self.return_track = self.return_origin = self.return_direction = None

    @property
    def owner_side(self):
        # A rotation can flip one label just before a dropout. Use the side
        # established on this RGB track, never one from a previous track.
        if self.owner_views:
            return self.owner_views[-1][0].side
        return self.palm.side if self.palm is not None else ''

    def _opposite_side(self, palm):
        return bool(palm.side and not palm.inferred_side and self.owner_side
                    and palm.side != self.owner_side)

    @property
    def _owner_anchor(self):
        # Preserve the measured geometry and the detector's original result.
        if self.owner_views and self.palm.side != self.owner_side:
            return replace(self.palm, side=self.owner_side)
        return self.palm

    @property
    def recovery_palm(self):
        if not self.blocked:
            return None
        # The last view is often edge-on. Give the visual selector a measured
        # view of typical size for finding the owner beside a tracked rival.
        if self.rival_track is not None and len(self.owner_views) >= 3:
            views = sorted(self.owner_views, key=lambda item: item[0].span * item[0].depth)
            return views[len(views) // 2][0]
        return self._owner_anchor

    def expire_blocked(self, now, timeout):
        # Count elapsed time since an accepted measurement even when intermittent
        # flow/depth gaps keep breaking the consecutive rejection counter.
        if self.blocked and self.stamp is not None and now - self.stamp >= timeout:
            self.holding = True

    def _sample_return(self, palm, point, stamp, *, separated=False):
        """Collect only distinct RGB/depth measurements on one new track."""
        samples = self.return_samples
        if (palm is None or not (palm.solo or separated) or palm.visual_track is None
                or not 0 < palm.depth or not 0 < point[2] or abs(point[2] - palm.depth) > .025):
            samples.clear()
            return
        if samples:
            previous, last, t = samples[-1]
            if (palm.solo != previous.solo or palm.visual_track is not previous.visual_track
                    or not .008 <= stamp - t <= .10
                    or np.linalg.norm(palm.xy - previous.xy) > .14 or abs(point[2] - last[2]) > .055):
                samples.clear()
        samples.append((palm, point.copy(), stamp))

    def _moving_return(self, *, include_depth=False):
        if len(self.return_samples) != 3:
            return False
        (_, a, _), (_, b, _), (_, c, _) = self.return_samples
        # Range-only motion can release a stationary latch after confirmation,
        # but never establish the identity of a displaced hand.
        dims = 3 if include_depth else 2
        first, second = b[:dims] - a[:dims], c[:dims] - b[:dims]
        u, v = np.linalg.norm(first), np.linalg.norm(second)
        if min(u, v) < .005:
            return False
        threshold = .018 if include_depth else .015
        return np.linalg.norm(first + second) >= threshold and first @ second >= .7 * u * v

    def _pair_overlap(self, pair):
        """Only coincident proposals at the owner may precede a two-palm return."""
        if (len(pair) != 2 or self.palm is None or self.other is None or not self.owner_side
                or self.conflicting_side or self.rival_track is not None
                or (self.identity_conflict and not self.pair_overlap)):
            return False
        a, b = pair
        return (a.side == b.side == self.owner_side and not a.inferred_side and not b.inferred_side
                and min(a.depth, b.depth) > 0 and abs(a.depth - b.depth) <= .025
                and np.linalg.norm(a.xy - b.xy) <= .65 * min(a.span, b.span)
                and (a.texture is None or b.texture is None or a.texture_score(b) >= .35)
                and all(np.linalg.norm(p.xy - self.palm.xy) <= self.palm.span
                        and np.linalg.norm(p.xy - self.other.xy) > max(.18, p.span + self.other.span)
                        for p in pair))

    def _separated_pair(self, palm, other, depth):
        """Match the second palm separately, using only actual two-palm frames."""
        known = self.other
        if (palm is None or palm.solo or other is None or known is None
                or known.side == self.owner_side or other.side == self.owner_side
                or known.inferred_side or other.inferred_side or min(known.depth, other.depth) <= 0
                or abs(other.depth - depth) < .10
                or np.linalg.norm(palm.xy - other.xy) <= max(.18, palm.span + other.span)):
            return False
        shift = np.linalg.norm(other.xy - known.xy)
        dz = abs(other.depth - known.depth)
        if self.identity_conflict:
            return self.pair_overlap and shift <= .08 and dz <= .06
        return bool(other.side and known.side and shift <= .15 and dz <= .15)

    def _rejoins_path(self, stamp):
        """A turn can cross the old path without following its old velocity."""
        if (self.rival_track is not None or len(self.owner_views) < 6
                or not 0. < stamp - self.stamp <= 3. or not self._moving_return()):
            return False
        # Require three independent range/size/position matches, not just
        # travel away from a stale anchor. All three must share an RGB token.
        for palm, point, _ in self.return_samples:
            if (not palm.side or palm.inferred_side or palm.side != self.owner_side
                    or (palm.texture is not None and self.palm.texture is not None
                        and palm.texture_score(self.palm) < .35)):
                return False
            if not any(abs(depth - point[2]) <= .06
                       and .80 <= palm.span * point[2] / (view.span * depth) <= 1.25
                       and np.linalg.norm(view.xy - palm.xy) <= .08
                       and (view.texture is None or palm.texture is None or palm.texture_score(view) >= .35)
                       for view, depth in self.owner_views):
                return False
        return True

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
        opposite = self._opposite_side(palm)
        if opposite and (self.side_votes >= 3 or self.owner_views) and palm.visual_track is not None:
            self.rival_votes = (self.rival_votes + 1 if self.rival_palm is not None
                                and palm.visual_track is self.rival_palm.visual_track else 1)
            self.rival_palm = palm
            if self.rival_votes >= self.reject_limit:
                self.rival_track = palm.visual_track
        owner_score = palm.texture_score(self.palm)
        if self.palm.texture is not None and palm.texture is not None:
            self.owner_similarity = owner_score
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
        owner_match = (palm.matches_appearance(self._owner_anchor) and .75 <= size_ratio <= 1.33
                       and owner_score > rival_score + .15)
        pair_match = self.rival_track is not None and palm.excluded_track is self.rival_track
        size = palm.span * depth
        learned_size = sum(.85 * size <= v <= 1.15 * size for v in self.initial_sizes) >= 3
        if not learned_size:
            learned_size = sum(.85 * size <= v <= 1.15 * size for v in self.recent_sizes) >= 3
        separated_return = (self.rival_votes >= self.reject_limit and palm.side == self.owner_side
                            and not palm.inferred_side and (self.owner_views or not self.palm.inferred_side)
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
        if enforce_side and (self.owner_views or not self.palm.inferred_side):
            competitor |= opposite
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
            near = near and palm is not None and np.isfinite(PalmIdentity.match_score(palm, self._owner_anchor, dt))
            if palm is not None and self.owner_side and palm.side == self.owner_side:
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
        if (not palm.side or palm.inferred_side or palm.side != (self.owner_side or self.size_side)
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

    def observe(self, point, palm, other, sequence, stamp, velocity, *, fresh,
                predicted=None, ambiguous_palms=(), flow=False, stale=False):
        """Return False for every control tick using a rejected or unconfirmed frame."""
        self.resumed = self.solo_acquired = False
        fresh = fresh and not (stale or flow)
        solo = fresh and palm is not None and palm.solo and other is None
        if not fresh or ambiguous_palms or sequence != self.sequence:
            self.return_moving = False
            self.owner_similarity = None
        # RGB ambiguity also arrives on frames with no usable range (and hence
        # no new measurement sequence). Stop both actuators on that very tick.
        conflicting_track = False
        if fresh and not solo and self.palm is not None and palm is not None:
            broken_track = (palm.visual_track is not None and self.palm.visual_track is not None
                            and palm.visual_track is not self.palm.visual_track)
            if (broken_track and self._opposite_side(palm) and (self.side_votes >= 3 or self.owner_views)
                    and 0 < stamp - self.stamp <= .55
                    and np.linalg.norm(palm.xy - self.palm.xy) <= .18):
                conflicting_track = True
                self.conflicting_side = palm.side
        if ambiguous_palms or conflicting_track:
            self.warmup = None
            self.return_samples.clear()
            self.pair_overlap = not conflicting_track and self._pair_overlap(ambiguous_palms)
            if len(ambiguous_palms) == 2:
                a, b = ambiguous_palms
                if a.side == b.side and not a.inferred_side and not b.inferred_side:
                    self.lookalikes = ambiguous_palms
                elif ((self.side_votes >= 3 or self.owner_views) and a.side and b.side and a.side != b.side
                      and not a.inferred_side and not b.inferred_side and self.owner_side in (a.side, b.side)):
                    self.conflicting_side = b.side if self.owner_side == a.side else a.side
            self.blocked = self.holding = self.identity_conflict = True
            self.matches = self.match_count = self.identity_votes = 0
            self.return_track = self.return_origin = None
            self.decision = "ambiguous_owner"
            return False
        if fresh and (point is None or np.shape(point) != (3,) or not np.isfinite(point).all() or point[2] <= 0):
            self.decision = "no_fresh_depth"
            return False
        if not fresh:
            # A repeated servo tick can age out before the next image arrives.
            # Never use that tick as a vote, nor erase distinct fresh samples.
            if not (stale and sequence == self.sequence):
                self.warmup = None
                self.return_samples.clear()
                self.match_count = self.matches = self.rejected = self.identity_votes = 0
                self.return_track = None
            self.decision = "no_fresh_depth"
            # LK and frozen depth can bridge nearby motion, but cannot introduce
            # a distant target or cast a vote for releasing the hold.
            near = point is None or self.reference is None or np.linalg.norm(point - self.reference) <= .06
            return not self.blocked and near
        if sequence == self.sequence:
            return not self.blocked
        # Palm.solo comes from the detector count, including detections
        # without usable depth. Never infer it from a missing second descriptor.
        if solo:
            changed = self.palm is None or palm.visual_track is not self.palm.visual_track
            if not changed:
                # Nearby replacements can share the visual token. A jump
                # beyond the current motion estimate starts a new filter.
                dt = np.clip(stamp - self.stamp, 0., .08)
                travel = min(.035, float(np.linalg.norm(velocity)) * dt)
                changed = stamp - self.stamp > .30 or np.linalg.norm(point - self.reference) > .06 + travel
            if changed or self.blocked or self.holding:
                restarting = self.reference is not None or self.blocked or self.holding
                self.reset()
                self.solo_acquired = True
                self.resumed = restarting
        if self.frame_stamp is not None and not 0 < stamp - self.frame_stamp <= .15:
            self.rejected = self.matches = 0
            self.return_track = None
            self.identity_votes = 0
        self.match_count = 0
        self.decision = "solo_acquired" if self.resumed else "accepted"
        self.frame_stamp = stamp
        self.sequence = sequence
        if not solo and self.reference is not None:
            dt = np.clip(stamp - self.stamp, 0., .08)
            step = velocity * dt
            step *= min(1., .035 / max(np.linalg.norm(step), 1e-9))
            offset = point - self.reference
            error = np.linalg.norm(offset - step)
            # Multiple detections still need an unambiguous owner.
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
            replayed_path = False
            if self.identity_conflict:
                if (not competitor and self.rival_track is None and stamp - self.stamp <= 1.5
                        and self._separated_pair(palm, other, point[2])):
                    # Geometry may seed the first frame. The last two must
                    # explicitly identify the other hand as the opposite side.
                    if not other.side:
                        self.return_samples.clear()
                    self._sample_return(palm, point, stamp, separated=True)
                    replayed_path = self._rejoins_path(stamp)
                else:
                    self.return_samples.clear()
                owner_match, competitor = self._resolve_overlap(
                    palm, point, stamp, offset, owner_match or replayed_path, competitor)
                replayed_path = replayed_path and not competitor
                if not competitor and palm is not None:
                    # A hand can rotate through an overlap, then re-enter the
                    # old palm-sized image region at the original range.
                    near_anchor = (palm.side and palm.side == self.owner_side and not palm.inferred_side
                                   and palm.depth > 0 and abs(palm.depth - point[2]) <= .035
                                   and abs(offset[2]) <= .045 and np.linalg.norm(palm.xy - self.palm.xy)
                                   <= min(.10, 1.25 * self.palm.span))
                    visual_match = visual_match or near_anchor or self._range_return(palm, point[2])
            if self.holding or long_gap or (not (close or visual_match) or competitor):
                self.warmup = None
                if not self.identity_conflict:
                    if (not competitor and self.rival_track is None
                            and self._separated_pair(palm, other, point[2])):
                        self._sample_return(palm, point, stamp, separated=True)
                        replayed_path = self._rejoins_path(stamp)
                    else:
                        self.return_samples.clear()
                if not replayed_path and not self._confirm_return(
                        point, palm, stamp, dt, offset, error, visual_match, competitor, owner_match):
                    self.match_count = max(self.matches, self.identity_votes)
                    self.decision = ("competing_palm" if competitor else
                                     "confirming_return" if self.match_count else "unmatched_jump")
                    self.blocked = True
                    self.rejected += 1
                    if not self.holding and self.rejected >= self.reject_limit:
                        self.holding = True
                        self.matches = self.identity_votes = 0
                    return False
                self.match_count = max(self.matches, self.identity_votes,
                                       len(self.return_samples) if replayed_path else 0)
                self.decision = "confirmed_return"
                self.resumed = self.holding or long_gap or range_return or replayed_path
        # Reuse the last few measured positions only while the freshly reset
        # filter warms up. No old velocity or stale target is carried over.
        if self.resumed:
            self.warmup = stamp
            if solo:
                self._sample_return(palm, point, stamp)
        elif (self.warmup is not None and 0 < stamp - self.warmup <= .20 and palm is not None
              and self.palm is not None and palm.visual_track is self.palm.visual_track
              and palm.solo and other is None):
            self._sample_return(palm, point, stamp)
        else:
            self.warmup = None
            self.return_samples.clear()
        self.return_moving = self.warmup is not None and self._moving_return(include_depth=True)
        self.pair_overlap = False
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
        if (palm is None or self.palm is None or palm.visual_track is None
                or palm.visual_track is not self.palm.visual_track):
            self.owner_views.clear()
            if palm is not None and palm.visual_track is not None:
                self.side_votes = 0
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
                self.owner_views.clear()
            if palm.visual_track is not None and palm.depth > 0 and abs(palm.depth - point[2]) <= .025:
                self.owner_views.append((palm, point[2]))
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
