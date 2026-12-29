"""Observation shared between perception and servo threads.

The caller owns the lock: compound updates and snapshots must hold the same
lock as the servo state. Times use the monotonic clock, in seconds.
"""

from dataclasses import dataclass, field

from robot_follow.perception.palm_identity import Palm
from robot_follow.control.planar import PlanarSample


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

    planar_sample: PlanarSample | None = None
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
    depth_window: tuple = ()

    frame_id: int = 0
    frame_fields: dict = field(default_factory=dict)
    # An ambiguous RGB frame may have no target or valid depth. Keep its
    # time separate from the last valid measurement used by the watchdog.
    ambiguous_at: float = 0.0

    def record_frame(self, track, source, *, target_wait='', detected_hands=None):
        """Publish diagnostic fields independently from target validity and sequence."""
        self.frame_id += 1
        self.frame_fields = {
            'frame_id': self.frame_id,
            'detected_hands': detected_hands,
            'hand_mode': 'selecting' if target_wait else {'rgb': 'detected', 'lk': 'bridged', 'none': 'missing'}[source],
            'hand_source': source,
            'depth_status': target_wait or (track.get('depth_status', '') if track else '未检测到手'),
            'depth_source': track.get('depth_source', '') if track else '',
        }

    def publish(self, track, *, observed_at, arrived_at, published_at, hardware_time, ambiguous_palms=()):
        """Publish a valid target or mark it missing; the caller holds the lock."""
        self.ambiguous_palms = ambiguous_palms
        self.ambiguous_at = observed_at if ambiguous_palms else 0.0
        self.bridged = track is not None and bool(track.get('bridged', False))
        # Keep only bearing evidence during depth acquisition. These samples
        # cannot change visibility, sequence, the control target or the pinch.
        run = track.get('reference_samples', 0) if track is not None else 0
        palm = track.get('measured_palm') if run else None
        if (palm is not None and palm.solo and palm.visual_track is not None
                and not (ambiguous_palms or self.bridged or track.get('other_palm'))
                and track.get('measured_point') is not None):
            prior = self.depth_window if run > 1 and self.depth_window and (
                self.depth_window[-1][0] is palm.visual_track) else ()
            self.depth_window = (*prior[-2:], (palm.visual_track, observed_at, tuple(track['measured_point'])))
        else:
            self.depth_window = ()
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
