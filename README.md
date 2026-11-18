# Embodied with North Star — Hackathon Team Repo

Our team workspace for the **Embodied with North Star** hackathon: build a useful behaviour on a real
**ElRobot** leader/follower arm pair, using NormaCore Station and/or LeRobot, with GPU support from Hugging Face.

> The final task, rules and judging are only announced at the opening briefing.
> Until then this repo is about **preparation**; on the day it becomes our **build log**.

## Repo map

| Path | What goes there |
|---|---|
| [docs/00-briefing.md](docs/00-briefing.md) | Summary of the official participant briefing + all official links |
| [docs/01-prep-checklist.md](docs/01-prep-checklist.md) | **Start here.** What every teammate should install / read / try before the event |
| [docs/02-tech-stack.md](docs/02-tech-stack.md) | How ElRobot, Station, LeRobot and SmolVLA fit together; key commands |
| [docs/03-event-playbook.md](docs/03-event-playbook.md) | Day-of plan: timeline, decision points, demo prep |
| [docs/04-open-questions.md](docs/04-open-questions.md) | Things to ask the organisers / resolve at kickoff |
| [team/roles.md](team/roles.md) | Who owns what |
| [team/workflow.md](team/workflow.md) | How we use git, branches, and logs together |
| [logs/](logs/) | Experiment log, failure log, decisions log (fill in during the event) |
| `scripts/` | Helper scripts (e.g. `check_setup.sh` laptop sanity check) |
| `configs/` | Station `station.yaml`, LeRobot configs, camera setups we actually used |
| `src/` | Our code (controller, policy wrappers, agent glue) |
| `data/` | **Git-ignored.** Local datasets / checkpoints. Share via HF Hub, not git |

## Quick status

- [ ] Everyone finished [prep checklist](docs/01-prep-checklist.md)
- [ ] Roles assigned ([team/roles.md](team/roles.md))
- [ ] Teleop working on the day
- [ ] First dataset recorded
- [ ] First policy / controller running on the follower
- [ ] Demo video recorded
