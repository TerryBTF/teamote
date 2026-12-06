# Feedback for NormaCore: ElRobot and Station

From Team OOD, *Embodied with North Star* hackathon (Benelux Robotics Hackathon 2026, 3–4 Dec 2026).

Thank you for the ElRobot arms and Station. Over two days we used them to:
- record about 80 teleop demonstrations of a tea-bag pick-and-place
- train SmolVLA and Diffusion Policy on them
- run them on the follower, and drive the arm from a voice and gesture ordering app with a Claude agent

This document lists what slowed us down, with evidence, how we worked around it, and what we suggest. Most
workarounds are small and we're happy to send them as pull requests (see [the list at the end](#pull-requests-we-can-send)).

- Our code: [github.com/TerryBTF/teamote](https://github.com/TerryBTF/teamote) (MIT, same as norma-core)
- Our data: [`BTF66/elrobot-teabag`](https://huggingface.co/datasets/BTF66/elrobot-teabag) (raw Station export) and
  [`FN8211/Hackthon-OOD`](https://huggingface.co/datasets/FN8211/Hackthon-OOD) (LeRobot v2.1)
- Demo video: [youtu.be/CiTRjBiUMGI](https://youtu.be/CiTRjBiUMGI)

## Setup

| | |
|---|---|
| Station | `0.1.0-beta.10 (5f4f805)`, the build we ran at the event |
| norma-core | checked against `main` at [`78dd9f3`](https://github.com/norma-core/norma-core/tree/78dd9f3774f16d0be0f5c7409943dbabc0d4096e) (2026-12-03) |
| Host | Ubuntu 22.04, kernel 6.8, one laptop running Station for both arms |
| Arms | one ElRobot pair (8 × ST3215 each); follower bus at 12 V, leader at 7.6 V, both on CH34x USB serial |
| Cameras | wrist "USB Camera" (`1e45:0209`) and a "Trust Full HD Webcam" as table camera, both through `usb-video` |
| Teleop | the Python example `st3215-remote-teleop-py` (not Station's built-in mirroring) |

Each item below says how we know:
- **Code**: we found it in the code on `main`. Links go to that commit.
- **Observed**: we saw it on the beta.10 build at the event and didn't trace it in the code.

## Summary

| # | Issue | Impact | Evidence |
|---|---|---|---|
| **High** | | | |
| [1](#1-stale-goal-register-ends-up-in-recorded-actions) | Stale goal register ends up in recorded actions | wrong action labels in training data | Code |
| [2](#2-percent-of-arc-mapping-is-off-by-up-to-30) | Percent-of-arc teleop mapping is off by up to 30° | demonstrations don't match what the operator did | Code + measured |
| [3](#3-a-calibration-cant-be-exported-or-restored) | A calibration can't be exported or restored | one recalibration invalidated our dataset and checkpoints | Code + observed |
| [4](#4-stopping-teleop-drops-the-arm-torque-on-can-jump) | Stopping teleop drops the arm; torque-on can jump | safety | Code + observed |
| **Medium** | | | |
| [5](#5-normvla-frames-dont-identify-joints-or-cameras) | NormVLA frames don't identify joints or cameras | camera slots checked by hand before every run | Code |
| [6](#6-camera-queue-ids-change-when-a-camera-is-replugged) | Camera queue ids change when a camera is replugged | configs and scripts break after replugging | Code |
| [7](#7-inference-frames-need-exactly-one-torqued-bus) | Inference frames need exactly one torqued bus | "no new inference frames" with no obvious cause | Code |
| [8](#8-episode-boundaries-cant-be-set-explicitly) | Episode boundaries can't be set explicitly | episodes merged or split wrongly | Code |
| **Low** | | | |
| [9](#9-leader-gripper-range) | Leader gripper's usable range is smaller than its calibrated arc | follower gripper never fully opens | Measured |
| [10](#10-freezecalibration-cant-restore-an-offset-of-2048) | `FreezeCalibration` can't restore an offset of −2048 | edge case in restore | Code |
| [11](#11-camera-setup-on-linux) | Camera setup on Linux: permissions, hotplug, USB bandwidth | setup time | Code + observed |
| [12](#12-telling-leader-and-follower-apart) | Leader and follower buses look identical | wrong arm addressed after replugging | Observed |
| [13](#13-one--task-per-export) | One `-task` per `dataset-generator` export | mixed-task sessions need per-episode exports | Code |

## What worked well

- **Station's TCP API.** The same client library ran teleop, recording, calibration tools and the policies. The policy
  could run on a separate GPU machine with no changes on the robot side.
- **Station keeps the raw bus history.** After a bad recalibration (item 3) we could read the exact servo offsets we
  had recorded with back out of `st3215/rx` and restore them.
- **The raw dataset export.** Ticks, goals, currents, ranges and both camera JPEGs per frame made data problems such as
  item 1 visible and fixable.

## High

### 1. Stale goal register ends up in recorded actions
- **What happens.** The teleop example skips a motor when the follower's *present position* is within the deadband of
  the new goal ([`mirror.py` L197](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/station/examples/st3215-remote-teleop-py/mirror.py#L197)).
  Right after torque-on, the servo's *goal register* can still hold an old value. If the motor already sits near the
  new goal, nothing is sent, the stale goal stays, and Station records it as that joint's `goal` / `goal_norm` until
  the leader moves the joint.
- **Seen.** M7 goal register = 0 (`goal_norm` 20.99) while position matched the leader.
- **Reproduce.** Turn follower torque on with the arm already at the leader's pose, start teleop, record a few seconds
  without moving M7, and export: M7's `goal` differs from its `position` for the whole stretch.
- **Also in Station.** The built-in mirroring has the same check
  ([`motors-mirroring/src/inference/mirror.rs` L190](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/drivers/motors-mirroring/src/inference/mirror.rs#L190)).
  We didn't run it, but the code has the same pattern.
- **Our fix.** Skip only when the goal register also matches (about 5 lines):
  [`src/teleop/mirror.py`](https://github.com/TerryBTF/teamote/blob/main/src/teleop/mirror.py). We also drop
  out-of-range goals at export (`drop_stale_goal_frames` in
  [`scripts/record_episodes.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/record_episodes.py)).

### 2. Percent-of-arc mapping is off by up to 30°
- **What happens.** Teleop maps each joint as "leader's % of its calibrated arc → same % of the follower's arc"
  ([`mirror.py` L143–148](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/station/examples/st3215-remote-teleop-py/mirror.py#L143-L148);
  the same in [`motors-mirroring/.../mirror.rs` L96](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/drivers/motors-mirroring/src/inference/mirror.rs#L96)).
  When the two arms' calibrated arcs differ, the follower's angle differs from the leader's, by an amount that depends
  on the pose.
- **Measured.** Our arcs: M5 279° (leader) vs 339° (follower), M7 356° vs 272°. The follower–leader angle difference
  went from 18° to 30° on M7 and from 2° to 9° on M5 as the pose changed. It matched the mapping's prediction within
  about 1°, so it isn't drift
  ([`scripts/teleop_diag.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/teleop_diag.py)).
- **Our fix.** M1–M7 follow the leader's raw encoder angle plus a per-joint offset, clamped to the follower's arc
  (wrap-aware). The offsets are captured once with both arms in the same pose (`--capture-offsets`), and
  `--mapping percent` keeps the old behaviour.
  See [`src/teleop/`](https://github.com/TerryBTF/teamote/tree/main/src/teleop) and its
  [CHANGES.md](https://github.com/TerryBTF/teamote/blob/main/src/teleop/CHANGES.md).
- **Suggestion.** Offer the angle mapping as an option, or as the default for ElRobot pairs, which share kinematics.

### 3. A calibration can't be exported or restored
- **What happens.** A calibration lives in two places:
  - each servo's EEPROM offset (register `0x1F`)
  - Station's frozen arc per motor

  Recordings carry the arcs but not the offsets: NormVLA `Joint` has `range_min` / `range_max` and no offset
  ([`normvla.proto`](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/protobufs/drivers/inferences/normvla.proto#L13-L23)).
  **Reset** on the calibration page writes a zero offset to every servo
  ([`port.rs` L1157](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/drivers/st3215/src/port.rs#L1157)),
  and the old values aren't kept anywhere.
- **What happened to us.** A recalibration on day 2 shifted M2 and M7 by about 34°. Every recorded episode and trained
  checkpoint then no longer matched the arm, and M2 hit the table.
- **Observed.** After we wrote the old offsets back, Station only reported them after a restart. It seems to read the
  EEPROM offsets only at startup.
- **Our fix.** [`scripts/calibration_sync.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/calibration_sync.py):
  - `scan` / `history` recover the offsets in use at any moment from Station's own history
  - `live` shows the current state
  - `restore` writes offsets and arcs back in one `FreezeCalibration` command, from a JSON file such as
    [`follower_calibration_2026-12-03.json`](https://github.com/TerryBTF/teamote/blob/main/configs/follower_calibration_2026-12-03.json)

  The same file lets several Station computers share one calibration.
- **Suggestions:**
  - Export and import a calibration (offsets and arcs) as a file in the web UI.
  - Store the offsets, or a calibration id, in every recording.
  - Before Reset, warn that existing recordings won't match, and keep the old values so the reset can be undone.

### 4. Stopping teleop drops the arm; torque-on can jump
- **What happens.** On exit the teleop example turns follower torque off
  ([`main.py` L318](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/station/examples/st3215-remote-teleop-py/main.py#L318)),
  so the arm falls unless someone holds it.
- **Observed.** With torque off, the goal register keeps its old value. The next torque-on moves the arm to that
  value at once.
- **Our fix.**
  - [`scripts/torque_hold.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/torque_hold.py) writes goal =
    present position, reads it back, and only then turns torque on.
  - [`scripts/move_home.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/move_home.py) homes the arm slowly.
  - Our policy runners hold the last pose on exit.
- **Suggestions:**
  - Make "hold the pose on exit" an option of the example, or the default.
  - Have Station's torque-on set goal = present position first.

## Medium

### 5. NormVLA frames don't identify joints or cameras
- **What happens.** `normvla.Frame` has `repeated Joint joints` and `repeated Image images`, with no motor id, camera
  id or name ([`normvla.proto`](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/protobufs/drivers/inferences/normvla.proto#L5-L28)).
  A policy has to rely on the order. Before every run we checked which image slot was the wrist camera, using a
  labelled preview image
  ([`run_remote_policy.py --preview-image`](https://github.com/TerryBTF/teamote/blob/main/scripts/run_remote_policy.py)).
- **Suggestion.** Add `motor_id` to `Joint`, and a camera id or product name to `Image`.

### 6. Camera queue ids change when a camera is replugged
- **What happens.** A camera's id is `vid:pid:bus:device`
  ([`usbvideo/src/linux/ffi.rs` L162](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/drivers/usbvideo/src/linux/ffi.rs#L162-L165)),
  and its queue name is the md5 of that id
  ([`pipeline.rs` L257](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/drivers/usbvideo/src/pipeline.rs#L257-L258)).
  The USB device number changes on every replug, so the queue changes too.
- **Our fix.** We find cameras by product name (`StationCamera` in
  [`voice_agent/camera.py`](https://github.com/TerryBTF/teamote/blob/main/voice-agent/voice_agent/camera.py)).
- **Suggestion.** Base the id on the USB serial number when there is one, or on the port path instead of the device
  number.

### 7. Inference frames need exactly one torqued bus
- **What happens.** NormVLA frames are only published while the bus has torque
  ([`normvla.rs` L433](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/drivers/inferences/src/formats/normvla.rs#L433)).
  With the default `st3215-bus: auto`, exactly one bus must have torque; zero or two give no frames
  ([`normvla.rs` L246–270](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/drivers/inferences/src/formats/normvla.rs#L246-L270)).
  With a leader and a follower on one Station, a limp follower or a torqued leader means no frames. The policy then
  reports "no new inference frames", and the reason only appears in Station's log.
- **Our fix.** Pin `st3215-bus` to the follower serial
  ([`configs/station.yaml`](https://github.com/TerryBTF/teamote/blob/main/configs/station.yaml)), and turn torque on
  safely before running (item 4).
- **Suggestions:**
  - Document the torque condition next to `st3215-bus` in the README.
  - Ship an ElRobot leader + follower example config with the follower pinned.
  - Surface skip reasons such as `no_torque` / `no_bus` to clients, for example in a status queue.

### 8. Episode boundaries can't be set explicitly
- **What happens.** `dataset-generator` ends an episode only after `-episode.duration` *and* 5 s without movement. The
  5 s is hard-coded
  ([`episodes.go` L129–130](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/station/bin/dataset-generator/internal/episodes.go#L129-L130)).
  Stopping early doesn't end an episode, and an operator who pauses mid-task splits one.
- **Our fix.**
  - [`scripts/record_episodes.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/record_episodes.py): space
    bar marks start and end on Station's frame pointers; each episode is exported and the episodes are merged.
  - [`scripts/episode_monitor.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/episode_monitor.py) shows
    the generator's rule live while recording.
- **Suggestions:**
  - Accept explicit start/end markers (TAG pairs, or an `-episodes episodes.json` file).
  - Make the 5 s a flag.

## Low

### 9. Leader gripper range
- **What happens.** While the operator holds the leader, the gripper only travels over ticks 1106–2352 of its
  calibrated 1099–2997. Mapped by percent, the follower gripper then opens to only about 65 %.
- **Our fix.** A leader range override (`--gripper-leader-range`). Our teleop also drives the gripper open/closed
  by default, which suited grasping a thin tea bag.
- **Suggestion.** Calibrate the leader gripper over the range a hand actually reaches, or expose the override.

### 10. `FreezeCalibration` can't restore an offset of −2048
- **What happens.** Station writes offset = `midpoint − 2048` and treats `midpoint = 0` as "not provided"
  ([`port.rs` L855](https://github.com/norma-core/norma-core/blob/78dd9f3774f16d0be0f5c7409943dbabc0d4096e/software/drivers/st3215/src/port.rs#L855)).
- **Suggestion.** Make the field `optional`.

### 11. Camera setup on Linux
- **Permissions.** `Failed to open device for camera ...: -3` is `LIBUSB_ERROR_ACCESS`. It needs a udev rule, and
  norma-core doesn't ship one. Ours is
  [`configs/99-station-cameras.rules`](https://github.com/TerryBTF/teamote/blob/main/configs/99-station-cameras.rules)
  (3 lines).
- **Hotplug (observed).** A camera that fails to open when it's plugged in is ignored until Station restarts, so we
  restart Station after every replug
  ([`scripts/station.sh`](https://github.com/TerryBTF/teamote/blob/main/scripts/station.sh)).
- **USB bandwidth (observed).** Our two robot cameras shared a USB 2 bus with the laptop's built-in camera. While
  Station streamed them, the built-in camera couldn't start (`No space left on device`; kernel: `Not enough
  bandwidth`), so the browser had no camera. Station also detaches the kernel driver from the cameras it opens, so
  OpenCV can't use them while it runs.
- **Suggestions:**
  - Ship the udev rule, or print a hint for error −3.
  - Retry cameras that failed to open.
  - Add an allow-list of cameras to `station.yaml`.
  - Mention `usb-video.resolution` as a way to lower USB bandwidth.

### 12. Telling leader and follower apart
- **What happens.** `ttyACM*` numbers swap after replugging, and both arms use the same CH34x chip. Only the supply
  voltage (12 V vs 7.6 V) tells them apart.
- **Our fix.** [`scripts/probe_buses.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/probe_buses.py)
  prints serial, voltage and motors per bus.
- **Suggestion.** Show the bus voltage (or a leader/follower label) on the bus card in the web UI. The calibration
  page already reads the voltage.

### 13. One `-task` per export
- **What happens.** `dataset-generator` takes one `-task` string per export, so a session with several tasks has to be
  exported episode by episode. `record_episodes.py` does that for us.
- **Suggestion.** Read per-episode tasks from a file, together with the boundaries from item 8.

## Beyond the issues

- **`smolvla_py`.** Our [`training/`](https://github.com/TerryBTF/teamote/tree/main/training) started as a copy of
  `software/ai/smolvla_py`, and its SmolVLA code is still identical to upstream. It adds:
  - a LeRobot v2.1 dataset reader (`lerobot_v21.py`)
  - a Diffusion Policy baseline that shares the data, normalisation and statistics code
  - one YAML config with CLI overrides

  The upstream README targets SO-101; an ElRobot section (8 joints, two cameras, NormVLA keys) would help.
- **Policy runner.** [`scripts/run_remote_policy.py`](https://github.com/TerryBTF/teamote/blob/main/scripts/run_remote_policy.py)
  runs SmolVLA or DP against Station over TCP and was tested on the arm. It adds:
  - asynchronous replanning at 10 Hz
  - 10-step DDIM for DP (about 150 ms per prediction instead of about 1.3 s)
  - homing to the dataset's start pose
  - per-step, target-vs-position, gripper and frame-age limits
  - a stop when predictions leave the calibrated arc

  It could extend `smolvla_py/scripts/run_policy.py`.
- **LeRobot.** LeRobot's `so100` / `so101` robot types don't fit a 7+1 DoF arm, and getting from Station's raw Parquet
  export to a LeRobot v2.1 dataset took custom conversion. A `dataset-generator` LeRobot export, or an `elrobot` robot
  type in LeRobot, would save every team that step.

## Pull requests we can send

| # | Change | Upstream target | Size |
|---|---|---|---|
| 1 | Don't skip a motor while its goal register is stale (item 1) | `st3215-remote-teleop-py/mirror.py`; the same idea for `motors-mirroring` | ~5 lines |
| 2 | Raw-angle mapping, offset capture, clamp to arc, gripper range override (items 2, 9) | `st3215-remote-teleop-py` | ~140 lines |
| 3 | Camera udev rule (item 11) | `software/station` docs or packaging | 3 lines |
| 4 | ElRobot leader + follower `station.yaml` example (item 7) | `software/station/bin/station` | ~20 lines |
| 5 | `calibration_sync.py`: scan / history / live / restore (item 3) | `software/station/examples` | ~270 lines |
| 6 | `probe_buses.py`, `torque_hold.py`, `move_home.py` (items 4, 12) | `software/station/examples` | ~240 lines |
| 7 | Space-bar episode recorder and live episode monitor (item 8) | `software/station/examples` or `dataset-generator` | ~490 lines |
| 8 | LeRobot v2.1 reader, Diffusion Policy, YAML config | `software/ai/smolvla_py` | ~600 lines |
| 9 | Async policy runner with safety limits | `software/ai/smolvla_py/scripts` | ~450 lines |

Tell us which ones you'd like, and in what form. For anything in this document, reply in an issue on
[TerryBTF/teamote](https://github.com/TerryBTF/teamote/issues).
