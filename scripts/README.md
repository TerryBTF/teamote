# Scripts

Run them from the repository root. Scripts that talk to Station import the norma-core Python client from
`$NORMA_CORE` (default `~/norma-core`), so run them in an environment that has it: the teleop example's
(`uv run --project ~/norma-core/software/station/examples/st3215-remote-teleop-py python scripts/...`), or the
LeRobot environment for the policy scripts. Each script's docstring has its full usage.

| Script | What it does |
|---|---|
| [`run_remote_policy.py`](run_remote_policy.py) | **Tested policy deployment**: SmolVLA or Diffusion Policy on the follower through Station TCP, with async replanning and safety limits (steps below) |
| [`calibration_sync.py`](calibration_sync.py) | Read, recover and restore the follower calibration (`scan` / `history` / `live` / `restore`) |
| [`torque_hold.py`](torque_hold.py) | Turn follower torque on without moving the arm (goal = present position first), or off |
| [`move_home.py`](move_home.py) | Move the follower slowly to the training start pose |
| [`record_episodes.py`](record_episodes.py) | Space-bar episode recorder on top of Station, exports with `dataset-generator` |
| [`episode_monitor.py`](episode_monitor.py) | Shows `dataset-generator`'s episode-splitting rule live while you record |
| [`replay_episode.py`](replay_episode.py) | Replays a recorded episode on the arm (used by `ReplayVLAPolicy`), or runs a SmolVLA checkpoint with `--policy` |
| [`resize_dataset.py`](resize_dataset.py), [`image_resize.py`](image_resize.py) | 96-pixel dataset copy for DP, and the resize shared with the runner |
| [`raw_station_frame.py`](raw_station_frame.py) | Policy observation from raw Station queues (`--raw-ticks` mode) |
| [`probe_buses.py`](probe_buses.py) | Every ST3215 bus on Station: serial, motors, voltage (the follower is the 12 V one) |
| [`teleop_diag.py`](teleop_diag.py), [`teleop_align.py`](teleop_align.py) | Leader/follower lag, drift and alignment per joint |
| [`station.sh`](station.sh) | Station in the background: `start` / `stop` / `restart` / `status` / `log` / `cams` |
| [`check_setup.sh`](check_setup.sh) | Read-only laptop check: Python tools, Hugging Face, LeRobot, Station, serial ports, GPU |

## Station and the policy on the same computer

The [main README](../README.md#policy-training-and-deployment-tested-on-the-arm) covers running the policy on a
separate GPU machine. These are the steps when one computer runs both.

### Terminal 1: Station

```bash
cd ~/tools/station
./station --config <repo>/configs/station.yaml --web --tcp
```

### Terminal 2: the policy

Activate the LeRobot environment and go to the repository root:

```bash
cd <repo>
source ~/lerobot/.venv/bin/activate
```

Pick a checkpoint. The examples below use the folders of our own training runs. The SmolVLA checkpoints are on the
Hub (see [smolvla/](../smolvla/README.md)); our DP checkpoints were not uploaded.

**SmolVLA.** For the tea bag on the right, change `left` to `right` in the task.

```bash
POLICY=(--checkpoint <smolvla-run>/checkpoints/last/pretrained_model
        --task "Pick up the tea bag on the left side of the box and place it in the white mug.")
```

**DP, 96-pixel (recommended DP).** Images are resized to 96 and cropped to 84, so the third-person camera can be
used too. Its action error on the training set was 42 % lower than the 224-pixel DP's. The runner resizes the
224-pixel frames to 96 by itself, based on the checkpoint.

```bash
POLICY=(--checkpoint <dp-96-run>/checkpoints/last/pretrained_model)
```

DP does not take `--task`. We trained one DP per task (prompt 1 and prompt 2) and also a 224-pixel version; use
them the same way.

### Preview

```bash
SLOTS=(0 1)  # wrist, third person; if the preview shows them the other way round, use (1 0)
run_policy() { python scripts/run_remote_policy.py --server localhost:8888 "${POLICY[@]}" --camera-slots "${SLOTS[@]}" "$@"; }
run_policy --preview-image /tmp/station-cameras.jpg && xdg-open /tmp/station-cameras.jpg
```

### One step on the arm

```bash
run_policy --execute --steps 1
```

### Continuous control (Ctrl+C stops)

```bash
run_policy --execute --steps 0
```

### Raw encoder ticks (the calibration ranges at recording time)

`--raw-ticks` reads Station's raw motor and camera queues and uses the encoder ranges stored in a recording, so it
doesn't depend on this computer's Station calibration. The recording is a Parquet file from
[`BTF66/elrobot-teabag`](https://huggingface.co/datasets/BTF66/elrobot-teabag), for example
`put_tea_bag_into_cup.parquet`.

```bash
RAW=(--raw-ticks "$PWD/data/put_tea_bag_into_cup.parquet")
run_policy "${RAW[@]}" --preview-image /tmp/station-cameras.jpg && xdg-open /tmp/station-cameras.jpg
# check that the camera order and encoder zero match the recording, then run one step
run_policy "${RAW[@]}" --execute --steps 1
```

In this mode the cameras are ordered by their queue path, so check the wrist and third-person slots in the preview
first.
