# Fork of norma-core `st3215-remote-teleop-py`

Copied from `~/norma-core/software/station/examples/st3215-remote-teleop-py` (2026-12-03). Changes:

- `mirror.py`: `map_goal_position()` — joints in `config.angle_joints` (M1–M7) follow the leader's raw
  encoder angle + `joint_offsets[id]`, clamped into the follower's calibrated arc (`clamp_to_arc`, wrap-aware).
  Gripper keeps the original percentage mapping.
- `config.py`: `angle_joints`, `joint_offsets`.
- `main.py`: imports norma-core from `$NORMA_CORE` (default `~/norma-core`); flags `--mapping angle|percent`,
  `--offsets`, `--capture-offsets`.

Why: measured on 2026-12-03, the follower-leader raw-angle offset matched the percentage mapping's prediction
within ~1° (M7 18°→30°, M5 2°→9° depending on pose) — the drift was the mapping, not accumulation.
- Gripper (M8): `config.leader_range_override[8] = (1106, 2352)` — the leader gripper's usable arc while
  held (measured), mapped to the follower's full calibrated arc. CLI override: `--gripper-leader-range CLOSED OPEN`.
- Offsets: `--capture-offsets leader|follower|both` writes `configs/teleop_offsets.json`
  (two-step: pose leader → capture, pose follower to match → capture).
- `mirror.py`: no longer skips a motor just because it already sits within the deadband of its goal — the
  servo's goal register must also match. After torque-on the register can hold a stale value (seen: M7 = 0),
  which was recorded into datasets as goal/goal_norm (goal_norm 20.99) until the leader moved that joint.
