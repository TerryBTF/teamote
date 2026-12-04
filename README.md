# Embodied with North Star — Hackathon Repo

ElRobot leader/follower arm pair driven through NormaCore Station: hardware setup, teleoperation and data recording.

## What's here

| Path | Contents |
|---|---|
| [configs/hardware.md](configs/hardware.md) | **Start here.** Arm ports/serials, cameras, teleop command, recording + export workflow |
| [configs/station.yaml](configs/station.yaml) | Station config in use (recording bus pinned to the follower) |
| [configs/99-station-cameras.rules](configs/99-station-cameras.rules) | udev rule so Station can open the USB cameras |
| [configs/teleop_offsets.json](configs/teleop_offsets.json) | Per-joint leader→follower angle offsets for this arm pair |
| [src/teleop/](src/teleop/) | Teleop (fork of the norma-core example): angle mapping, offsets, gripper range — see [CHANGES.md](src/teleop/CHANGES.md) |
| [scripts/record_episodes.py](scripts/record_episodes.py) | **Recording.** SPACE starts/ends each episode, `q` exports to `~/datasets/<name>.parquet` + mp4; warns if Station stops recording |
| [scripts/episode_monitor.py](scripts/episode_monitor.py) | Live episode start / stillness / end while recording (time-based splitting) |
| [scripts/teleop_diag.py](scripts/teleop_diag.py) | Lag/drift analysis, live or from Station history |
| [scripts/teleop_align.py](scripts/teleop_align.py) | Per-joint leader/follower alignment snapshot |
| [scripts/probe_buses.py](scripts/probe_buses.py) | Per-motor voltage / position / calibration dump |
| [scripts/check_setup.sh](scripts/check_setup.sh) | Laptop sanity check (tools, serial devices, cameras) |

## Quick start

```bash
# 1. Station (web UI http://localhost:8889)
cd ~/tools/station && ./station --web --tcp

# 2. Teleop
uv run --project ~/norma-core/software/station/examples/st3215-remote-teleop-py \
  python src/teleop/main.py --leader-server localhost --leader-bus 5B61034821 \
  --follower-server localhost --follower-bus 5B61034577
```

Ctrl+C on teleop releases follower torque — hold the arm first. Datasets and checkpoints are git-ignored; share them via the HF Hub.

## Remote policy inference

Run Station on the computer connected to the cameras and follower. Enable TCP
and use the competition Station configuration (224-pixel cameras and the
`inference/normvla` queue for follower bus `5B61034577`). The GPU computer
needs the official LeRobot v0.3.3 environment, the competition repository,
and the NormaCore checkout with generated Python bindings in `target/gen_python`.
Set `NORMA_CORE` if that checkout is outside `~/norma-core`.

From the competition repository on the GPU computer:

```bash
~/lerobot/.venv/bin/python scripts/run_remote_policy.py \
  --server STATION_IP:8888 \
  --checkpoint ~/lerobot/outputs/train/smolvla-left-right-20261203-223705/checkpoints/last/pretrained_model \
  --task "Pick up the tea bag on the left side of the box and place it in the white mug." \
  --camera-slots 0 1 --preview-image /tmp/station-cameras.jpg
```

The example treats slot 0 as wrist and slot 1 as third-person. Check the
labeled JPEG against the physical views and swap the indices if needed.
NormVLA frames carry ordered joints and images without identity fields.
Use the configured follower with motors M1–M8 and verify camera order after
reconnecting devices. Inspect current and target ticks in preview. Stop
teleoperation before enabling policy writes. The runner assumes the follower
has already been calibrated and configured for position control.

For DP, select its trained checkpoint and omit `--task`. Preview is the
default. Add `--execute --steps 1` for one command or `--execute --steps 0`
for continuous control. Each motor uses its calibrated encoder arc. The
default command age limit is 500 ms and the maximum delta for arm joints M1–M7
is 200 ticks (`--max-delta-ticks`). The gripper M8 has a separate limit
(`--max-gripper-delta-ticks`, off by default) because a grasped tea bag holds it
far from its goal. DP samples with 10 DDIM steps (`--dp-inference-steps`, ~150 ms
instead of ~1.3 s for the trained 100-step DDPM; 0 restores DDPM). One warm-up
inference runs before the first timed cycle.
Ctrl-C stops the client loop; the follower can hold its last target.
Normalized predictions within 2% of a calibration endpoint are clipped to
the endpoint. Larger excursions stop the loop before sending any command.

Continuous SmolVLA and DP runs both use asynchronous replanning at 10 Hz.
DP keeps its two-frame observation window in the client and plans from a
snapshot in a worker thread; its plans hold 15 actions, of which the defaults
use 8 as lerobot does, and the rest absorb a late plan. The defaults
`--chunk-steps 5 --replan-lead 3` start a background prediction at the third
tick of each five-action block. At handoff the client skips actions in the
new chunk corresponding to elapsed Station observation time. A late chunk
holds the previous goal until a fresh frame, and exceeding `--max-age-ms`
at handoff stops the loop. Each new goal still passes the calibration and
delta checks. Use `--sync` for the original full-chunk queue.
