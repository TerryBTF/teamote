# Prep checklist (before the event)

Tick these off in your own copy, or open a PR that ticks your name in the table at the bottom.

## A. Accounts (everyone, 10 min)
- [ ] GitHub account, added as collaborator to this repo
- [ ] Hugging Face account; create a **write** token (huggingface.co/settings/tokens). Do *not* commit it.
- [ ] Join the NormaCore Discord (link in the NormaCore README) and the event's chat channel
- [ ] Note your HF username in [team/roles.md](../team/roles.md) — we'll pick one HF org/user to push datasets to

## B. Laptop setup (everyone, ~1 h)
Linux or macOS recommended (Station has no Windows build yet).
- [ ] Python ≥ 3.10 and [`uv`](https://docs.astral.sh/uv/) installed
- [ ] `git clone https://github.com/norma-core/norma-core` (we need its Python examples + protobuf code)
- [ ] Download the **Station** binary from the NormaCore releases page (`station-linux-x86_64.tar.gz` or macOS `.dmg/.zip`), run `./station --web --tcp`, open http://localhost:8889 — you should see the web UI even with no robot attached
- [ ] Linux: `sudo usermod -a -G dialout $USER`, then log out/in (serial port access)
- [ ] Install LeRobot in its own env (follow https://huggingface.co/docs/lerobot/installation); check `lerobot-teleoperate --help` runs
- [ ] `hf auth login` works
- [ ] Bring: USB-A↔USB-C **data** cables, a USB hub (cameras eat bandwidth/power), laptop charger, an extension lead
- [ ] Run `scripts/check_setup.sh` and post the output in the team chat

Suggested layout (what `check_setup.sh` looks for by default; override with env vars):
```bash
git clone https://github.com/norma-core/norma-core ~/norma-core          # NORMA_CORE
mkdir -p ~/tools/station && cd ~/tools/station                            # STATION_DIR
curl -LO https://github.com/norma-core/norma-core/releases/download/v0.1.0-beta.10/station-linux-amd64.tar.gz
tar -xzf station-linux-amd64.tar.gz && ./station --web --tcp              # → http://localhost:8889
uv venv ~/lerobot-env --python 3.12                                       # LEROBOT_ENV (don't use Python 3.13+)
VIRTUAL_ENV=~/lerobot-env uv pip install "lerobot[feetech,training,dataset,smolvla]"
```
Teleop example check: `cd ~/norma-core/software/station/examples/st3215-remote-teleop-py && uv run python main.py --help`

## C. Knowledge (split across the team, ~2–3 h each)
Everyone:
- [ ] Read [00-briefing.md](00-briefing.md) and [02-tech-stack.md](02-tech-stack.md)
- [ ] Skim the follower assembly manual — know the joints, gripper, where the cameras mount

Pick at least one deep-dive per person:
- [ ] **Station / teleop**: read the Station README and `st3215-remote-teleop-py` + `so101-autocalibration-py` code. Understand: bus serial, `st3215/inference` queue, how a position command is sent.
- [ ] **Data**: Station dataset export (`docs/datasets/export-parquet`) **and** LeRobot `lerobot-record` / LeRobotDataset. Know how episodes, reset time and task strings work in each.
- [ ] **Policies**: ACT (fast, recommended first policy) vs SmolVLA (language-conditioned VLA; NormaCore has a fine-tune port in `software/ai/smolvla_py`). Know rough steps/episodes needed and how to run inference on the arm.
- [ ] **AI-assisted control**: how to let an LLM/VLM agent call a small tool API (e.g. `move_to(joint_targets)`, `open_gripper()`, `get_camera_frame()`) on top of Station, with a check after each action.
- [ ] **Training infra**: how to train on HF GPUs (`lerobot-train ... --job.target=...`, `hf jobs`), how long a short ACT/SmolVLA run takes, how to pull a checkpoint back.

## D. Hands-on dry runs (if possible)
- [ ] Train ACT for a few thousand steps on any public SO-100/SO-101 dataset from the Hub, end-to-end, so the training command is debugged *before* the event
- [ ] Write a tiny Station client that subscribes to motor state and prints positions (works offline only with hardware; at least read the code path)
- [ ] Brainstorm 3–5 candidate "useful behaviours" in [03-event-playbook.md](03-event-playbook.md) so we're not starting from zero after kickoff

## Team progress

| Name | A Accounts | B Laptop | C Deep-dive topic | D Dry run |
|---|---|---|---|---|
| | | | | |
| | | | | |
| | | | | |
| | | | | |
