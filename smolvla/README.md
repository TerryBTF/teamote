# SmolVLA on ElRobot

We fine-tuned [SmolVLA](https://huggingface.co/lerobot/smolvla_base) on our own teleop demonstrations of the
tea-bag pick-and-place. Both checkpoints have run on the real arm.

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

## Train and deploy

- **Train:** [training/](../training/) has the SmolVLA fine-tuning and Diffusion Policy trainers that the team
  used. Settings are in [training/train.yaml](../training/train.yaml).
- **Deploy (tested on the arm):** [`scripts/run_remote_policy.py`](../scripts/run_remote_policy.py). The
  [main README](../README.md#policy-training-and-deployment-tested-on-the-arm) has the steps and the safety limits.

[`scripts/replay_episode.py --policy`](../scripts/replay_episode.py) is a simpler alternative runner. It needs the
LeRobot ≥ 0.7 checkpoint format. It moves to the first pose of `--episode`, then infers a chunk every
`n_action_steps` from the live joints and both camera images, and runs it at the dataset rate.
