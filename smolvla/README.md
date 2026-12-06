# SmolVLA on ElRobot

We fine-tuned [SmolVLA](https://huggingface.co/lerobot/smolvla_base) on our own teleop demonstrations of the
tea-bag pick-and-place. Both checkpoints have run on the real arm. **The recorded demo does not use them**:
in the demo, `vla_execute` replays recorded demonstrations instead
([`ReplayVLAPolicy`](../voice-agent/voice_agent/replay_policy.py)).

## Data

[`FN8211/Hackthon-OOD`](https://huggingface.co/datasets/FN8211/Hackthon-OOD) is a LeRobot v2.1 dataset with
`robot_type: elrobot`, 69 episodes and 13,053 frames at 10 fps. It was recorded with the leader arm through
NormaCore Station (see [scripts/record_episodes.py](../scripts/record_episodes.py)).

| Key | Shape |
|---|---|
| `observation.state` / `action` | 8: joints M1–M7 + gripper M8 |
| `observation.images.third_person` | 3 × 224 × 224 (table camera) |
| `observation.images.wrist` | 3 × 224 × 224 (wrist camera) |

There are two tasks, and the task label names the box slot, not the tea:
- task `"1"` (episodes 1–28 and 58–69) picks from the **right** slot
- task `"2"` (episodes 29–57) picks from the **left** slot

## Checkpoints

| Model | `chunk_size` / `n_action_steps` |
|---|---|
| [`FN8211/smolvla-best-5000`](https://huggingface.co/FN8211/smolvla-best-5000) | 10 / 10 |
| [`FN8211/smolvla-elrobot-30hz-step6000`](https://huggingface.co/FN8211/smolvla-elrobot-30hz-step6000) | 30 / 30 |

Shared settings, read from the checkpoints' `config.json`:
- base model `lerobot/smolvla_base` (VLM `SmolVLM2-500M-Video-Instruct`)
- frozen vision encoder, action expert trained only (`train_expert_only`)
- learning rate 1e-4, 1,000 warmup steps, cosine decay over 30,000 steps
- images padded to 256 × 256

The Hub checkpoints are in the older LeRobot format. To run them with LeRobot ≥ 0.7, convert them to the
processor format first (`policy_preprocessor.json` / `policy_postprocessor.json`). LeRobot ships a migration
script for this.

## Train

The checkpoints come from a standard `lerobot-train` run on a Hugging Face GPU. A comparable run:

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=FN8211/Hackthon-OOD \
  --policy.chunk_size=10 --policy.n_action_steps=10 \
  --batch_size=64 --steps=5000 \
  --output_dir=outputs/train/smolvla_elrobot --policy.device=cuda
```

## Run on the arm

[`scripts/replay_episode.py`](../scripts/replay_episode.py) runs a checkpoint on the follower through Station.
It uses the same alignment and safety path as a recorded-episode replay:
1. It moves slowly to the first pose of `--episode`.
2. Every `n_action_steps` it reads the live joints and both camera images, which are the training inputs.
3. It infers an action chunk and executes it at the dataset rate.

```bash
# Station running, teleop stopped, hold the arm
python scripts/replay_episode.py --hardware --server localhost --follower-bus <follower-serial> \
  --episode 1 --policy ~/models/smolvla-best-5000-migrated --task 1 --max-steps 300
```

Safety options:
- `--max-jump` aborts the run when a predicted joint goal is too far from the current position.
- `--binary-gripper` turns the gripper output into a plain open/close.
- Ctrl+C stops the run, and the arm holds its current pose.

Run the script in a Python environment that has two things:
- the Station Python client, the same one [`src/teleop`](../src/teleop/) uses from norma-core
- `lerobot[smolvla]`, which isn't in this project's dependencies
