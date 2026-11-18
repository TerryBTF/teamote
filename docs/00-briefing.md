# Official briefing — summary

Source: [Participant briefing (Notion)](https://beaded-pineapple-898.notion.site/Embodied-with-North-Star-Participant-briefing-41bd61b47ae281bc9994e9a5633cc777)
(read 2026-11-18; re-check before the event — it may be updated).

## The challenge
- Goal: **build a useful behaviour on a real robot** (physical AI: demonstrations + data + software → a robot that manipulates objects).
- Each team gets **one ElRobot set = 1 leader arm + 1 follower arm**.
  - Leader: hand-moved, used to demonstrate.
  - Follower: executes motions and touches objects.
- Accepted directions (any mix):
  - collect demonstrations → train / explore a **learned policy**
  - connect an **AI-assisted control workflow** (model / agent driving the robot through the tested interface, checking each action's result)
  - improve **reliability** of a task
- **Task, rules and evaluation are revealed at the opening challenge briefing.**
- **GPU support from Hugging Face.**

## Suggested build workflow (from organisers — not a scoring checklist)
1. Understand the setup — identify arms + supported interface; follow event instructions for mounting / connections / calibration.
2. Basic control — simple movement, watch how the follower responds.
3. Break down the task — movements, observations, decisions. Keep v1 small enough to try on hardware.
4. Collect demos **or** connect your controller through the tested interface.
5. Develop the behaviour — change **one thing at a time**.
6. Test & investigate failures — note where it breaks, use that to choose the next fix.
7. Document — code + config + notes together; a **short recording** showing what works and where a human is still needed.

## Official links
**Hardware**
- NormaCore repo: https://github.com/norma-core/norma-core
- ElRobot hardware: https://github.com/norma-core/norma-core/tree/main/hardware/elrobot
- Leader manual (PDF): https://github.com/norma-core/norma-core/blob/main/hardware/elrobot/manual-leader.pdf
- Follower manual (PDF): https://github.com/norma-core/norma-core/blob/main/hardware/elrobot/manual-follower.pdf
- (No need to assemble an arm before attending.)

**Control & teleop**
- Station docs: https://github.com/norma-core/norma-core/tree/main/software/station/bin/station
- Leader→follower teleop example (Python): https://github.com/norma-core/norma-core/tree/main/software/station/examples/st3215-remote-teleop-py

**Robot learning**
- LeRobot intro: https://huggingface.co/docs/lerobot/index
- LeRobot imitation-learning tutorial: https://huggingface.co/docs/lerobot/il_robots
- LeRobot Hackathon Guide (HF Space): https://huggingface.co/spaces/nikodembartnik/LeRobot_Hackathon_Guide
  (Space was asleep on 2026-11-18 — open it in a browser to wake it.)

> Note from organisers: LeRobot event integration and the tested ElRobot software setup are **still being prepared**.
