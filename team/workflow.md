# How we work together

## Git
- `main` should always run. Work on short branches: `<name>/<topic>` (e.g. `alex/act-train-script`).
- Small commits, push often. At a hackathon, prefer **merging quickly** over long reviews: open a PR, ping in chat, merge after a quick look (or self-merge if nobody's free and it doesn't touch shared code).
- Never commit: tokens/`.env`, datasets, checkpoints, videos > a few MB. Datasets & models go to the **HF Hub**; put their links in the experiment log.
- Configs we actually ran with go in `configs/` (e.g. `configs/station.yaml`, `configs/act_v2.yaml`) so runs are reproducible.

## Logs (the most valuable thing to keep up during the event)
- [logs/experiments.md](../logs/experiments.md) — every training run / on-robot trial: what changed, result.
- [logs/failures.md](../logs/failures.md) — where the behaviour broke and the suspected cause.
- [logs/decisions.md](../logs/decisions.md) — why we chose an approach; what we dropped.
- Rule: **one change per experiment row.** If two things changed, it's two rows.

## Hardware etiquette
- Say "arm live" before enabling torque / running a policy; one person keeps a hand near the follower or power switch.
- Stopping teleop disables follower torque — the arm drops. Support it first.
- Reset the scene the same way every episode (mark object positions with tape).

## Communication
- Stand-up every ~90 min, 5 minutes: what works, what's blocked, next step.
- Blockers > 20 min → shout in chat.
