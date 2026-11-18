# Event playbook

Adjust times once we know the schedule. Principle from the organisers: **small first version on real hardware, then change one thing at a time.**

## Timeline template
| Phase | Target | Output |
|---|---|---|
| Kickoff | Understand task, rules, **how it's evaluated** | Notes in [04-open-questions.md](04-open-questions.md), chosen task in `logs/decisions.md` |
| +0:30 | Hardware up: Station running, calibration done, cameras seen | Screenshot of web UI, `configs/station.yaml` committed |
| +1:00 | Teleop leader→follower works | Short phone video |
| +1:30 | Task broken into sub-steps; approach chosen (ACT / SmolVLA / agent) | Decision entry |
| +2:00 → | Data collection in parallel with controller/agent scaffolding | Dataset v1 on HF Hub |
| | First training job launched on HF GPU | Job id in experiment log |
| | First on-robot attempt | Success/fail counted in experiment log |
| Iterate | One change per iteration, logged | Experiment log rows |
| −2:00 | **Feature freeze.** Only reliability fixes | — |
| −1:00 | Record demo video + what still needs a human | Video + `README` "Results" section |
| End | Presentation | Slides / live demo |

## Parallel lanes (4 people example)
- **Hardware & teleop owner** — Station, calibration, cameras, safety, resets.
- **Data owner** — operates leader arm, records episodes, keeps episode quality consistent.
- **Training owner** — HF GPU jobs, checkpoints, rollout scripts.
- **Agent / integration + docs owner** — tool API / scripted primitives, experiment log, demo video, slides.

## Candidate behaviours (brainstorm before the event)
| Idea | Why useful | Approach | Risk |
|---|---|---|---|
| | | | |

## Demo checklist
- [ ] Success rate over N trials (state N honestly)
- [ ] One clean success clip + one failure clip with explanation
- [ ] Where a human is still in the loop
- [ ] Code, configs, dataset link, model link all in this repo's README
