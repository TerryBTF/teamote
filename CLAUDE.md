# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Team workspace for the **Embodied with North Star** hackathon: build a useful behaviour on a real **ElRobot** leader/follower arm pair using NormaCore Station and/or LeRobot, training on Hugging Face GPUs. The final task is only announced at kickoff, so before the event the repo is mostly docs (`docs/`, `team/`); on the day it becomes the build log and `src/` / `configs/` fill up. There is no build system, test suite or linter yet. The only executable is `scripts/check_setup.sh`, a read-only laptop sanity check.

Read `docs/02-tech-stack.md` before writing any robot code. It is the main architecture reference: the Station data flow, command formats, and the three solution paths (Station + SmolVLA, LeRobot + ACT, LLM agent over a tool API).

## Commands

```bash
scripts/check_setup.sh          # env check; override install locations with STATION_DIR, NORMA_CORE, LEROBOT_ENV
station --web --tcp             # NormaCore Station: web UI http://localhost:8889, TCP :8888
```

External dependencies live outside this repo (default locations that `check_setup.sh` looks in):
- `~/norma-core`: the norma-core repo. It holds the Station Python client/protobufs, `software/station/examples/st3215-remote-teleop-py` (teleop) and `software/ai/smolvla_py` (SmolVLA train/run). Run them with `uv run`.
- `~/tools/station`: the Station binary.
- `~/lerobot-env`: the LeRobot venv (Python 3.12; not 3.13+).

## Hardware constraints that affect code

- ElRobot is **7+1 DoF, 8 ST3215 motors per arm**, not an SO-100/SO-101 (those have 6). LeRobot's `so101_*` robot types won't work as-is; use whatever ElRobot integration the organisers supply.
- Station position command: `st3215.Command(target_bus_serial=..., write=ST3215WriteCommand(motor_id, address=0x2A, value=<pos, 2 bytes LE>))` wrapped in `DriverCommand` → `send_commands`. Read state by subscribing with `client.follow("st3215/inference", queue)`. Bus serial can be `auto` when there is a single bus.
- When teleop or a policy stops, follower torque is turned off and the arm goes limp. Any controller code should handle shutdown deliberately, and safety limits such as `--max-delta-ticks` and the current thresholds in `station.yaml` should stay on.
- In LeRobot, the robot/teleop `id` keys the calibration file, and camera names become dataset keys. Keep both the same across record, train and rollout.

## Repo conventions (from `team/workflow.md`)

- `main` must always run. Use short branches named `<name>/<topic>` and merge quickly.
- Never commit datasets, checkpoints, videos or tokens (`.gitignore` covers `data/`, `outputs/`, `checkpoints/`, `*.safetensors`, `*.parquet`, `*.mp4`, `.env`, …). Datasets and models go to the HF Hub; put their links in `logs/experiments.md`.
- Commit configs that were actually used for a run to `configs/` so the run can be reproduced.
- Logs: `logs/experiments.md` gets **one change per row**. `logs/failures.md` records where behaviour broke and why. `logs/decisions.md` records approach choices and what was dropped.
