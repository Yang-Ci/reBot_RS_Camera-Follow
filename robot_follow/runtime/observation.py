"""Observation shared between perception and servo threads.

The caller owns the lock: compound updates and snapshots must hold the same
lock as the servo state. Times use the monotonic clock, in seconds.
"""

from dataclasses import dataclass, field

from robot_follow.perception.palm_identity import Palm


@dataclass
class TargetObservation:
    position_cam: list[float] | None = None
    frozen: bool = False
    sequence: int = 0
    observed_at: float = 0.0
    arrived_at: float = 0.0
    published_at: float = 0.0
    processing_ms: float = 0.0
    hardware_time: bool = False
    visible: bool = False
    bridged: bool = False

    ambiguous_palms: tuple = ()
    guard_pinch: bool = False
    pinch_sequence: int = 0
    pinch_sample: tuple | None = None

    def publish_pinch(self, sample):
        self.pinch_sequence += 1
        self.pinch_sample = sample

    recovery_palm: Palm | None = None
    recovery_rival: object | None = None
    measured_palm: Palm | None = None
    other_palm: Palm | None = None
    measured_point: tuple | None = None

    frame_id: int = 0
    frame_fields: dict = field(default_factory=dict)

    def record_frame(self, track, source, *, target_wait=''):
        """Publish diagnostic fields independently from target validity and sequence."""
        self.frame_id += 1
        self.frame_fields = {
            'frame_id': self.frame_id,
            'hand_mode': 'selecting' if target_wait else {'rgb': 'detected', 'lk': 'bridged', 'none': 'missing'}[source],
            'hand_source': source,
            'depth_status': target_wait or (track.get('depth_status', '') if track else '未检测到手'),
            'depth_source': track.get('depth_source', '') if track else '',
        }

    def publish(self, track, *, observed_at, arrived_at, published_at, hardware_time, ambiguous_palms=()):
        """Publish a valid target or mark it missing; the caller holds the lock."""
        self.ambiguous_palms = ambiguous_palms
        self.bridged = track is not None and bool(track.get('bridged', False))
        if track is not None and track['lost'] == 0 and track['z3d'] > 0:
            self.measured_palm = track.get('measured_palm')
            self.other_palm = track.get('other_palm')
            self.measured_point = track.get('measured_point')
            self.position_cam = [track['x3d'], track['y3d'], track['z3d']]
            self.frozen = bool(track.get('z3d_frozen', False))
            self.sequence += 1
            self.observed_at = observed_at
            self.arrived_at = arrived_at
            self.published_at = published_at
            self.hardware_time = hardware_time
            self.processing_ms = (published_at - arrived_at) * 1000.0
            self.visible = True
        else:
            self.visible = False
            if track is None:
                self.position_cam = None
