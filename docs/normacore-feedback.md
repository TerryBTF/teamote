# Feedback for NormaCore: ElRobot and Station

Team OOD used one ElRobot leader/follower pair with NormaCore Station at the *Embodied with North Star* hackathon
(Eindhoven, 3–4 Dec 2026). Over two days we recorded about 80 teleop demonstrations of a tea-bag pick-and-place,
trained SmolVLA and Diffusion Policy on them, and ran the policies on the follower.

This document lists what got in our way and what we changed to work around it. Every point names the file in this
repository where the fix or the evidence lives. We checked each point against `norma-core` `main` on 2026-12-06
(commit `78dd9f3`), and all of them still apply there.

**Short version**
- Two small fixes to the teleop example are ready to upstream as PRs:
  - [stale goal register](#1-stale-goal-register-is-recorded-into-datasets)
  - [raw-angle mapping](#2-percent-of-arc-mapping-drifts-by-up-to-30)
- The biggest time sink was calibration. Offsets live in the servos, nothing exports them, and one recalibration
  invalidated our dataset. See [section 4](#4-calibration-cannot-be-saved-or-restored).
- NormVLA frames don't say which joint or camera is which. See [section 7](#7-normvla-frames-carry-no-joint-or-camera-identity).

## Teleop example (`software/station/examples/st3215-remote-teleop-py`)

### 1. Stale goal register is recorded into datasets
- **What happens.** `mirror.py` skips a motor when the follower's *present position* is within the deadband of the
  new goal. Right after torque-on, the servo's *goal register* can still hold an old value (we saw M7 = 0). When the
  motor happens to sit near the goal, nothing is sent and the stale goal stays in the register. Station then records
  it as `goal` / `goal_norm` (we saw `goal_norm` 20.99) until the leader moves that joint.
- **Impact.** Corrupt action labels in the training data.
- **Our fix.** Skip only when the goal register also matches. This is a change of about 5 lines; see
  [src/teleop/mirror.py](../src/teleop/mirror.py) and [CHANGES.md](../src/teleop/CHANGES.md). We also drop
  out-of-range goals at export, in `drop_stale_goal_frames` in
  [scripts/record_episodes.py](../scripts/record_episodes.py).
- **Upstream:** ready as a PR.

### 2. Percent-of-arc mapping drifts by up to 30°
- **What happens.** The example maps each joint as "leader % of its calibrated arc → same % of the follower's arc".
  On our pair the arcs differ a lot: M5 is 279° vs 339°, and M7 is 356° vs 272°. So the follower is off by up to 30°,
  depending on pose. [scripts/teleop_diag.py](../scripts/teleop_diag.py) showed that the error matches the
  mapping's prediction within about 1°, so it is not accumulated drift.
- **Our fix.** Map M1–M7 by raw encoder angle plus a per-joint offset, clamped to the follower's arc (wrap-aware).
  The gripper is not angle-mapped (see section 3). The relevant pieces are:
  - `--mapping angle|percent`
  - `--capture-offsets leader|follower|both` (pose the leader and capture, then pose the follower to match and
    capture; or both at once)
  - `clamp_to_arc` / `map_goal_position` in [src/teleop/mirror.py](../src/teleop/mirror.py)
- **Upstream:** ready as a PR, as an option or as the default for ElRobot pairs.

### 3. Leader gripper range
- **What happens.** While the leader gripper is held, its usable travel (ticks 1106–2352) is much smaller than its
  calibrated arc. So the follower gripper never fully opens or closes.
- **Our fix.** `leader_range_override` / `--gripper-leader-range`. Our teleop now also drives the gripper binary
  by default: above 20 % of the leader's usable range it opens fully, otherwise it closes fully
  (`--gripper-proportional` keeps the % mapping). The deployment runner also has a gripper "squeeze" so that a thin
  tea bag doesn't slip.
- **Suggestion.** Either calibrate the leader gripper over the range a hand actually reaches, or expose this override.

### 4. Calibration cannot be saved or restored
- **What happens.** A calibration lives in two places: the EEPROM offset in each servo (register `0x1F`), and
  Station's frozen arc per motor. Recordings carry the arcs but not the offsets. During the event, a recalibration
  shifted M2 and M7 by about 34°. Every recorded episode and trained checkpoint then stopped matching the arm.
- **More details:**
  - **Reset** on the calibration page writes zero offsets to the servo EEPROM, and there is no backup.
  - Station reads the EEPROM only at startup, so a restore shows up only after a restart.
- **Our fix.** [scripts/calibration_sync.py](../scripts/calibration_sync.py) does four things:
  - recovers the offsets that were in use at any moment from Station's own history (`scan`, `history`)
  - shows the live state (`live`)
  - restores offsets and arcs in one `FreezeCalibration` command (`restore`)
  - lets several Station computers share one calibration

  The calibration we recorded with is in
  [configs/follower_calibration_2026-12-03.json](../configs/follower_calibration_2026-12-03.json).
- **Suggestions:**
  - Export and import calibration as a file.
  - Store the offsets (or a calibration id) in every recording.
  - Warn before Reset when recordings exist that used the current calibration.

### 5. `FreezeCalibration`: `midpoint = 0` means "not provided"
- **What happens.** The offset Station writes is `midpoint − 2048`, and Station treats `midpoint = 0` as "not
  provided". So an offset of −2048 cannot be restored.
- **Suggestion.** Use `optional` (or a wrapper) for the field.

### 6. Stopping teleop or a policy drops the arm
- **What happens.** On exit, follower torque goes off and the arm falls. With torque off, the goal register keeps old
  values, so the next torque-on jumps the arm to them.
- **Our fix.**
  - [scripts/torque_hold.py](../scripts/torque_hold.py) writes goal = present position, reads it back, and only
    then turns torque on.
  - [scripts/move_home.py](../scripts/move_home.py) homes the arm slowly.
  - The policy runners hold the last pose instead of releasing it.
- **Suggestions:**
  - Add a "hold pose on exit" option.
  - Make Station's torque-on set goal = present position.

## Station data and inference

### 7. NormVLA frames carry no joint or camera identity
- **What happens.** `normvla.Frame` has `repeated Joint` and `repeated Image`, with no `motor_id`, camera id or
  name. Before every run we had to check which image slot is the wrist camera, with a labelled preview image in
  [scripts/run_remote_policy.py](../scripts/run_remote_policy.py). The order can change after a camera is
  replugged.
- **Suggestion.** Add `motor_id` to `Joint`, and a camera id or product name to `Image`.

### 8. Camera ids change on replug
- **What happens.** A camera queue is `<instance>/usbvideo/<md5 of camera id>`, and the id contains the USB bus and
  device address. So the queue changes when a camera moves to another port. We now match cameras by product name;
  see `StationCamera` in [voice-agent/voice_agent/camera.py](../voice-agent/voice_agent/camera.py).
- **Suggestion.** Use a stable id: the USB serial, or the port path instead of the device address.

### 9. Camera setup on Linux
- **What happens:**
  - `Failed to open device for camera ...: -3` means `LIBUSB_ERROR_ACCESS`. It needs a udev rule, which we wrote:
    [configs/99-station-cameras.rules](../configs/99-station-cameras.rules).
  - A camera that fails to open at hotplug is ignored until Station restarts. Hence our
    [scripts/station.sh](../scripts/station.sh) `restart`.
  - Station detaches the kernel UVC driver from the cameras it opens, so they are unavailable to OpenCV while
    Station runs.
  - Our two robot cameras shared a USB 2 bus with the laptop's built-in camera. While Station streamed them, the
    built-in camera could not start (`No space left on device`; kernel: `Not enough bandwidth`), so the browser had
    no camera for gesture input.
- **Suggestions:**
  - Ship the udev rule, or print a hint for error −3.
  - Retry failed cameras.
  - Add an allow-list of cameras in `station.yaml`.
  - Document how `formats` picks a capture mode, so a lower mode can save USB bandwidth.

### 10. No ElRobot example `station.yaml`
- **What happens.** The default config has `st3215` disabled and no `inference` queue. We had to write the NormVLA
  setup ourselves: 224-px images, an `inference/normvla` queue pinned to the follower bus, and the update interval.
  See [configs/station.yaml](../configs/station.yaml).
- **Related issue.** Frames are published only while the follower has torque (`skipped_no_torque`). When the arm is
  limp, the result is "no new inference frames", which confused us more than once.
- **Suggestions:**
  - Ship this config as `examples/elrobot/station.yaml`.
  - Document the torque condition.

### 11. Telling leader from follower
- **What happens.** `ttyACM*` numbers swap after replugging, and both buses use the same CH34x chip. Only the supply
  voltage (12 V vs 7.6 V) tells the two arms apart.
- **Our fix.** [scripts/probe_buses.py](../scripts/probe_buses.py) prints serial, voltage and motors per bus.
- **Suggestion.** Show the role, or at least the voltage, on the bus card in the web UI, or label the boards.

## Dataset generator

### 12. Episode splitting can't be controlled while recording
- **What happens.** `episodes.go` ends an episode only after `-episode.duration` *and* 5 s of stillness. The 5 s is
  hard-coded. Stopping early does not end the episode, and there is no way to mark episode boundaries explicitly.
- **Our fix:**
  - [scripts/record_episodes.py](../scripts/record_episodes.py) is a space-bar recorder. It marks start and end on
    Station's frame pointers, exports each episode, and merges them.
  - [scripts/episode_monitor.py](../scripts/episode_monitor.py) shows the generator's own rule live.
- **Suggestions:**
  - Accept explicit start/end markers (TAG, or `-episodes episodes.json`).
  - Make the stillness time a flag.

### 13. One `-task` per export
- **What happens.** Mixed-task sessions have to be exported per episode, so `record_episodes.py` passes a task per
  episode.
- **Suggestion.** Take the task from a per-episode file.

## Training and deployment

### 14. `smolvla_py` additions
Our [training/](../training/) package started as a copy of `software/ai/smolvla_py`, and its SmolVLA code is still
identical to upstream. Three parts could go upstream:
- `lerobot_v21.py`: trains directly on LeRobot v2.1 datasets.
- `diffusion_policy.py` + [`scripts/train_dp.py`](../training/scripts/train_dp.py): a Diffusion Policy baseline that shares the same data, normalisation
  and statistics code. A 96-px DP had 42 % lower action error on the training set than the 224-px one.
- `train.yaml` + `training_config.py`: a single YAML config, with CLI overrides.

The upstream README also targets SO-101. An ElRobot section would help: 8 joints, two cameras, NormVLA keys.

### 15. A deployment runner tested on the arm
[scripts/run_remote_policy.py](../scripts/run_remote_policy.py) runs SmolVLA or DP against Station over TCP. It adds:
- asynchronous replanning at 10 Hz, skipping actions for time that has already passed
- 10-step DDIM for DP (about 150 ms instead of about 1.3 s)
- homing to the dataset's start pose before every run
- per-step and target-vs-position limits, a separate gripper limit, a frame-age limit, and a stop when predictions
  leave the calibrated arc

It could replace or extend `smolvla_py/scripts/run_policy.py`.

### 16. LeRobot integration
LeRobot's `so100` / `so101` robot types don't fit a 7+1 DoF arm. Station's own export is a raw Parquet file (our
[`BTF66/elrobot-teabag`](https://huggingface.co/datasets/BTF66/elrobot-teabag)). Getting to a LeRobot v2.1 dataset
([`FN8211/Hackthon-OOD`](https://huggingface.co/datasets/FN8211/Hackthon-OOD)) took custom conversion.
- **Suggestions:**
  - Add a `dataset-generator --format lerobot-v2.1` export.
  - Or add an `elrobot` robot type to LeRobot.

## Candidate pull requests

| # | Change | Upstream target | Size |
|---|---|---|---|
| 1 | Don't skip a motor while its goal register is stale | `st3215-remote-teleop-py/mirror.py` | ~5 lines |
| 2 | Raw-angle joint mapping, offset capture, clamp to arc, gripper range override, binary gripper | `st3215-remote-teleop-py` | ~140 lines |
| 3 | Camera udev rule | `software/station` docs or packaging | 3 lines |
| 4 | ElRobot NormVLA `station.yaml` example | `software/station/bin/station` | 20 lines |
| 5 | `calibration_sync.py` (scan / history / live / restore) | `software/station/examples` | ~270 lines |
| 6 | `probe_buses.py`, `torque_hold.py`, `move_home.py` | `software/station/examples` | ~240 lines |
| 7 | Space-bar episode recorder + live episode monitor | `software/station/examples` or `dataset-generator` | ~490 lines |
| 8 | LeRobot v2.1 reader, Diffusion Policy, YAML config | `software/ai/smolvla_py` | ~600 lines |
| 9 | Async policy runner with safety limits | `software/ai/smolvla_py/scripts` | ~450 lines |

All of this repository is MIT-licensed, the same as `norma-core`. `training/` keeps the Apache-2.0 notice of the
Hugging Face code it contains.
