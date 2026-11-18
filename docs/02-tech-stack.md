# Tech stack: how the pieces fit

```
 Leader arm (8× ST3215 7.4V, back-drivable)          Follower arm (8× ST3215 12V 30kg) + wrist cam + table cam
        │ USB serial bus driver                                 │ USB serial bus driver / UVC cameras
        ▼                                                       ▼
   ┌─────────────────────── NormaCore Station (single binary, web UI :8889, TCP :8888) ───────────────────────┐
   │ drivers: st3215 (motors), usb-video (cameras) · full history stored · tags → dataset export (parquet)      │
   └──────────────┬───────────────────────────────┬───────────────────────────────┬───────────────────────────┘
                  │ Python client (station_py)    │ inference queue (shm, normvla) │ dataset-generator → .parquet
                  ▼                               ▼                               ▼
         teleop / scripted control        policy runtime (SmolVLA)          training (smolvla_py / LeRobot)
         AI-agent tool API                                                      on HF GPUs
```

## Hardware facts — ElRobot (not an SO-101!)
- **7+1 DoF** (7 arm joints + gripper) → **8 motors per arm**. SO-100/SO-101 have 6 motors.
  ⇒ LeRobot's built-in `so101_follower` / `so101_leader` robot types will **not** match out of the box.
  The organisers say the tested ElRobot software setup and LeRobot integration are being prepared — find out which interface is "the tested one" at kickoff.
- Reach 430 mm, ~800 g, PLA-printed. Follower: 12 V/4 A PSU. Leader: 5 V PSU.
- Cameras: one arm (wrist) camera + one table camera, any UVC USB camera. Use a **powered USB hub** for cameras.
- Use USB **data** cables; charge-only cables make the driver board invisible.
- Web playground (URDF, try joints in browser): https://normacore.dev/elrobot-urdf/

## Path 1 — NormaCore Station (likely the "tested interface")
- Run: `station --web --tcp` → web UI http://localhost:8889 (live state, 3D URDF, servo calibration, video, timeline).
- Config `station.yaml`: `st3215` driver has **current-threshold** safety limits (per-motor overrides), `usb-video` with `resize_target: 224`, `frame-skip`.
- Python client (no deps beyond generated protobufs):
  - subscribe: `client.follow("st3215/inference", queue)` → full register state per motor
  - command: `st3215.Command(target_bus_serial=..., write=ST3215WriteCommand(motor_id, address=0x2A, value=pos LE 2 bytes))` wrapped in `DriverCommand` → `send_commands`
  - you need the **bus serial** (shown on the bus card in the web UI), or `auto` for single-bus stations
- Teleop: `software/station/examples/st3215-remote-teleop-py`
  ```bash
  uv run python main.py --leader-server localhost --leader-bus auto \
                        --follower-server <host> --follower-bus auto
  ```
  Logs ~20 Hz freq + latency. **Ctrl+C disables follower torque → arm goes limp.** Hold / support it.
- Recording with Station: press **Tag** (start) → do episodes (default 45 s, ≥5 s between, ~8 s reset recommended) → **Tag** (end) → copy frame numbers from History →
  ```bash
  dataset-generator -episode.duration 35 -from <start> -to <end> -robot <ip> \
                    -output ~/datasets/<name> -task "put the cube inside box"
  dataset-mp4 --input ~/datasets/<name>.parquet --output ~/datasets/<name>.mp4   # sanity-check video
  ```
  Episodes with too few commands are discarded (`-episode.min-commands`, default 100).
- SmolVLA on Station data: `software/ai/smolvla_py`
  ```bash
  uv sync
  uv run python scripts/train.py --steps 30000 --batch-size 64 --parquets data.parquet --output checkpoints/run
  uv run python scripts/run_policy.py --checkpoint checkpoints/run/final --task "..." \
        --bus-serial <bus> --auto --max-ticks 200            # or interactive: SPACE per tick
  ```
  Fine-tunes from `lerobot/smolvla_base`. No offline eval — evaluation is on the real arm. `--max-delta-ticks` clips motion per step (safety).

## Path 2 — LeRobot (if the event provides an ElRobot integration)
Standard loop from the IL tutorial (shown with SO-101 types; swap for the ElRobot types we're given):
```bash
lerobot-teleoperate --robot.type=... --robot.port=... --robot.id=follower \
                    --teleop.type=... --teleop.port=... --teleop.id=leader
lerobot-record ... --dataset.repo_id=${HF_USER}/<name> --dataset.num_episodes=N \
                   --dataset.single_task="..." --dataset.episode_time_s=20 --dataset.reset_time_s=10
lerobot-train --dataset.repo_id=${HF_USER}/<name> --policy.type=act --policy.device=cuda \
              --steps 20000 --output_dir=outputs/train/act_v1 --job_name=act_v1   # add --job.target=a10g-small for HF Jobs
lerobot-rollout --strategy.type=base --policy.path=${HF_USER}/<policy> --robot.type=... --task="..." --duration=60
```
- `id` must stay the same across teleop/record/rollout (it keys the calibration file).
- Defaults are 50 episodes × 60 s + 60 s reset — **override** for a hackathon.
- Tutorial guidance: ≥50 episodes for pick-and-place; fixed cameras; you should be able to do the task by watching only the camera feed; lighting > resolution.
- Camera names = dataset keys; keep the same names/resolution for record, train and rollout.
- Watch the "Cadence" output — recording below target FPS corrupts timing.
- Recording keys: → / `n` next, ← / `r` redo, Esc / `q` stop & upload.

## Path 3 — AI-assisted control (no training needed)
- Wrap Station in a small tool API: `get_joint_state()`, `move_joints(targets, speed)`, `set_gripper(open|close)`, `get_image(cam)`, `go_home()`.
- Let an LLM/VLM plan a sequence of tool calls; **after every action, read back state/image and verify** (the briefing explicitly mentions checking each action's result).
- Pair with scripted primitives (recorded waypoints from the leader arm = cheap, reliable "skills").
- Good fallback if training doesn't converge in time, and combinable with a learned policy for one sub-skill.

## Choosing quickly at kickoff
| If the task is… | Start with |
|---|---|
| One fixed manipulation (pick/place, push, stack) | Teleop → 30–60 demos → **ACT** |
| Several variants described in language | Demos with distinct task strings → **SmolVLA** |
| Multi-step / needs reasoning / few demos possible | **Waypoint primitives + LLM agent** |
| Judged on reliability | Smallest working baseline first, then measure success rate over N trials |
