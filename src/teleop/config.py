"""Teleop tuning constants and per-motor config."""

from dataclasses import dataclass, field

# How often to recompute follower goals from the latest leader state.
TELEOP_REFRESH_INTERVAL_S = 0.020  # 50 Hz

# Inference data older than this is considered stale and skipped.
MAX_DATA_AGE_NS = 100_000_000  # 100 ms


@dataclass
class MotorConfig:
    """Per-motor tuning shared across all motors on the follower bus."""

    # Ignore movement smaller than this many encoder steps. Stops the follower
    # from twitching when the leader is "still" but jittering by 1-2 ticks.
    deadband: int = 20

    # Pad each end of the follower's calibrated arc by this much, so we never
    # command the follower into a hard stop.
    safety_margin: int = 20

    # Distance-proportional speed/accel envelope. The further the follower has
    # to travel, the faster it goes.
    min_speed: int = 300
    max_speed: int = 3300
    min_accel: int = 5
    max_accel: int = 100

    # Encoder resolution (4096 for ST3215).
    max_steps: int = 4096

    # Default current threshold (raw units). When the follower's measured
    # current exceeds this, freeze the goal at the present position to prevent
    # overload. 0 disables protection.
    current_threshold: int = 100

    # Per-motor overrides for current_threshold. Keyed by motor id.
    per_motor_current_threshold: dict[int, int] = field(default_factory=dict)

    # --- Angle mapping (our change vs. the norma-core example) ---------------
    # Leader and follower ElRobot arms share kinematics and encoder zero, so for
    # arm joints the follower goes to the leader's *raw encoder angle* (+ a fixed
    # per-joint offset), clamped into the follower's calibrated arc. This avoids
    # the percentage mapping's scale error when the two calibrated arcs differ.
    # Joints not listed here (the gripper, M8) keep the percentage mapping.
    angle_joints: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6, 7})

    # follower_raw = leader_raw + offset (encoder steps). Measured with
    # `main.py --capture-offsets` with both arms in the same pose.
    joint_offsets: dict[int, int] = field(default_factory=dict)

    # Percentage-mapped joints (gripper): use this leader arc instead of the
    # calibrated one. The leader gripper's calibrated arc (1099-2997) is wider
    # than what the operator can actually reach while holding it (~1106-2352,
    # measured 2026-12-03), so with the calibrated arc the follower only opened
    # to ~65%. Mapping the usable arc to the follower's full arc fixes that.
    leader_range_override: dict[int, tuple[int, int]] = field(
        default_factory=lambda: {8: (1106, 2352)})

    def get_current_threshold(self, motor_id: int) -> int:
        return self.per_motor_current_threshold.get(motor_id, self.current_threshold)
