# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

**TeaMote**, built by Team OOD at the *Embodied with North Star* hackathon (Benelux Robotics Hackathon 2026).
The user orders tea from an iPhone web app by gesture or voice. A Claude Agent SDK agent looks at the table
through a camera, confirms the plan with the user, and drives an **ElRobot** arm through NormaCore Station.
`README.md` has setup and run instructions.

| Path | What it is |
|---|---|
| `src/kitchen_agent/` | TeaMote app (FastAPI server + `app/static/index.html`). `app/claude_backend.py` connects the app to voice-agent. The sim kitchen and rule/Gemini planners are kept for offline rehearsal. |
| `voice-agent/` | Separate package (editable dependency, `uv sync --extra claude`): the Claude agent, its tools (`camera_capture`, `ask_confirm`, `vla_execute`), camera sources (`dataset` / `webcam` / `station`) and the `VLAPolicy` interface. `ReplayVLAPolicy` replays recorded teleop episodes; `DummyVLAPolicy` doesn't move the arm. |
| `src/teleop/` | Leader → follower teleop that maps joints by raw encoder angle |
| `scripts/` | **Tested policy deployment: `run_remote_policy.py`** (SmolVLA / DP over Station TCP, async replanning, safety limits), calibration (`calibration_sync.py`), Station control (`station.sh`), episode recording / replay, bus probe, teleop diagnostics |
| `configs/` | `hardware.md` (ports, bus serials, cameras), `station.yaml`, camera udev rule, offsets |
| `training/` | Standalone SmolVLA / Diffusion Policy trainers (`train.yaml`). Apache-2.0 code adapted from NormaCore `smolvla_py`. |
| `smolvla/` | Our dataset and SmolVLA checkpoints on the HF Hub |
| `video/`, `docs/08-demo-video.md` | Demo video renderer (Playwright + ffmpeg) |
| `poster/` | Poster |

## Commands

```bash
uv sync --extra voice --extra claude                     # install app + voice-agent
uv run pytest -q                                         # offline tests (tests/)
uv run python -m kitchen_agent.app                       # app at http://localhost:8000 (default planner: claude)
uv run python -m kitchen_agent.app --planner rule        # offline: sim kitchen, no Claude, no arm
scripts/station.sh restart                               # NormaCore Station in the background
```

Keys go in `.env` and `voice-agent/.env` (copy them from the `.env.example` files). Never commit those `.env` files.

External dependencies live outside this repo: `~/norma-core` (Station client, teleop example, SmolVLA),
`~/tools/station` (Station binary), and optionally `~/lerobot-env` (Python 3.12).

## Hardware constraints that affect code

- ElRobot is **7+1 DoF, 8 ST3215 motors per arm**, not an SO-100/SO-101. LeRobot's `so101_*` types don't fit as-is.
- Station position command: `st3215.Command(target_bus_serial=..., write=ST3215WriteCommand(motor_id, address=0x2A, value=<pos, 2 bytes LE>))`
  wrapped in `DriverCommand` → `send_commands`. Read state with `client.follow("st3215/inference", queue)`.
- When teleop or a policy stops, follower torque goes off and the arm drops. Shutdown has to be handled deliberately.
  Keep the safety limits on (`--max-delta-ticks`, current thresholds in `station.yaml`).
- Station opens USB cameras itself, so a camera Station holds can't also be opened through OpenCV.

## Conventions

- Never commit datasets, checkpoints, videos, agent traces (`logs/`) or tokens. `.gitignore` covers them.
  Datasets and models go to the Hugging Face Hub, and the repo links to them.
- Commit the configs that a run actually used to `configs/`.
