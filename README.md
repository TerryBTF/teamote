# Embodied with North Star — Hackathon Repo

ElRobot leader/follower arm pair driven through NormaCore Station: hardware setup, teleoperation and data recording.

## What's here

| Path | Contents |
|---|---|
| [configs/hardware.md](configs/hardware.md) | **Start here.** Arm ports/serials, cameras, teleop command, recording + export workflow |
| [configs/station.yaml](configs/station.yaml) | Station config in use (recording bus pinned to the follower) |
| [configs/99-station-cameras.rules](configs/99-station-cameras.rules) | udev rule so Station can open the USB cameras |
| [configs/teleop_offsets.json](configs/teleop_offsets.json) | Per-joint leader→follower angle offsets for this arm pair |
| [src/kitchen_agent/](src/kitchen_agent/) | **Demo app.** Gesture/voice order dialog → Gemini agent → arm; `uv sync --extra voice && uv run python -m kitchen_agent.app` → http://localhost:8000 — see [docs/07-kitchen-agent.md](docs/07-kitchen-agent.md) |
| [docs/08-demo-video.md](docs/08-demo-video.md) | Demo video script (shot list, subtitles, what is still to shoot) |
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
