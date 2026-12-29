"""Shared run controls; callers protect follow state with the runtime lock."""
from dataclasses import dataclass, field
from threading import Event

from robot_follow.control.hand_rings import MAX_GAP_S


EMPTY_RETURN_S = 5.


@dataclass
class RunControl:
    following: bool = False
    gesture_start_allowed: bool = True
    servo_failed: bool = False
    quit_requested: Event = field(default_factory=Event)
    returning_home: bool = False
    cancel_home: Event = field(default_factory=Event)
    boundary_arrived_at: float | None = None
    empty_since: float | None = None
    last_empty_frame: float | None = None

    def clear_empty_scene(self):
        self.empty_since = self.last_empty_frame = None

    def observe_hands(self, count, stamp, now):
        """Count only consecutive, fresh captures with zero detections."""
        if (not self.following or self.returning_home or self.servo_failed
                or count != 0 or not 0. <= now - stamp <= MAX_GAP_S):
            self.clear_empty_scene()
            return
        if self.last_empty_frame is None or not 0. < stamp - self.last_empty_frame <= MAX_GAP_S:
            self.empty_since = stamp
        self.last_empty_frame = stamp

    def empty_remaining(self, now):
        # Never advance the countdown on a servo tick or a stalled camera.
        if (not self.following or self.returning_home or self.servo_failed
                or self.quit_requested.is_set() or self.last_empty_frame is None):
            self.clear_empty_scene()
            return None
        age = now - self.last_empty_frame
        if not 0. <= age <= MAX_GAP_S:
            # Allow the next image to finish inference. It must still meet
            # both the capture interval and the publication age checks.
            if age > 2 * MAX_GAP_S or age < 0.:
                self.clear_empty_scene()
            return None
        return max(0., EMPTY_RETURN_S - (self.last_empty_frame - self.empty_since))
