# TeaMote — wave or say it, your robot makes the tea

Team OOD · Benelux Robotics Hackathon 2026 · *Embodied with North Star* track.

You show a hand gesture (or speak) to an iPhone. TeaMote asks which tea and how much sugar. A Gemini agent then
looks at the table, confirms the plan with you and drives an ElRobot arm (through NormaCore Station) to put the tea
bag and sugar cubes into the mug. It reports back by voice and adapts when the table isn't as expected.

```
iPhone (Safari web app) ──USB cable──► Ubuntu laptop: TeaMote app ──► agent (Gemini) ──► Station ──► ElRobot arm
   webcam gestures · voice              order dialog · guardrails         look · pick · place · say
```

## 1. Setup (once, on the Ubuntu laptop)

```bash
uv sync --extra voice
cp .env.example .env        # fill in GEMINI_API_KEY (or Vertex) and ELEVENLABS_API_KEY — never commit .env
uv run pytest -q            # all tests should pass
```

For the real arm: Station, the camera udev rule and the arm ports are in [configs/hardware.md](configs/hardware.md).
The arm poses the agent uses are recorded as described in [docs/07-kitchen-agent.md](docs/07-kitchen-agent.md).

## 2. Run the demo (iPhone on a cable)

**a. Connect the iPhone by USB.** It becomes the laptop's network and gives it internet through mobile data.

1. iPhone: **Settings → Personal Hotspot → Allow Others to Join** on.
2. Plug it into the laptop with a data cable. On the iPhone, tap **Trust** and enter the passcode.
3. Check that the laptop got an address: `ip -4 addr | grep 172.20.10` should print one line.

**b. Start TeaMote on the laptop**, *after* the cable is connected:

```bash
# simulated kitchen (no arm needed): good for rehearsing
uv run python -m kitchen_agent.app --https --host 0.0.0.0 --port 8443

# real arm, table camera, Gemini agent (Station running)
uv run python -m kitchen_agent.app --https --host 0.0.0.0 --port 8443 \
  --robot station --camera /dev/video4 --planner gemini
```

It prints every address it can be reached on. Use the `https://172.20.10.x:8443` one.
The table camera must not be held by Station (see [docs/07](docs/07-kitchen-agent.md)).

**c. Open it on the iPhone.** The first time, trust the certificate (webcam and mic need HTTPS):

1. Safari → `https://172.20.10.x:8443/teamote.crt` → **Allow**. Then **Settings → Profile Downloaded → Install**.
2. **Settings → General → About → Certificate Trust Settings** → turn on **TeaMote local**.
3. Safari → `https://172.20.10.x:8443` → **Share → Add to Home Screen**.

From then on: open **TeaMote** from the home screen and tap **Enable camera, mic & sound**.
The certificate covers every iPhone hotspot address, so you only do this once.

## 3. Using the app

| Step | Gesture (hold until the ring fills) | Voice / text |
|---|---|---|
| Order | ☝️ one finger | "a drink please" |
| Tea | ☝️ black · ✌️ green | "black", "green" |
| Sugar | ✊ none · ☝️ one · ✌️ two | "no sugar", "two" |
| Confirm: the robot has looked at the table | 👍 go · 👎 no | "yes", "no" |
| Anytime | ✋ **STOP**: the arm stops, the order is cancelled · 👎 cancel the order | "stop", "cancel" |

Tiles can also be tapped. The red **STOP** button floats bottom-right while an order is running.
Other controls:
- **EN / 中文** switches the UI language.
- On the laptop, **D** shows the debug bar, which has the sim scenario picker for rehearsing changes:
  - mug already has tea
  - black tea is out
  - mug tipped over
  - grasp slips

## Other ways to connect

| Setup | How |
|---|---|
| iPhone Wi-Fi hotspot | Same as the cable, but the laptop joins the hotspot over Wi-Fi. Same `172.20.10.x` addresses and certificate. |
| Same Wi-Fi / Tailscale | Works too. Use the LAN or `100.x` address it prints. Event Wi-Fi often blocks device-to-device traffic. If the address is new, the certificate is regenerated, so redo steps c1–c2. |
| Laptop only | `uv run python -m kitchen_agent.app` → http://localhost:8000 (the laptop's own webcam) |

## Troubleshooting

| Problem | Fix |
|---|---|
| No `172.20.10.x` address | Re-plug, tap **Trust** on the iPhone, and check that Personal Hotspot is on. Try another cable (charge-only cables don't work). |
| Safari: "This Connection Is Not Private" | The certificate isn't trusted yet. Do steps c1–c2. |
| Camera or mic blocked | The page must be opened over **https**, and the start button must be tapped. |
| No gestures / the ring never moves | The gesture model loads from the internet on first use. Check that the hotspot has data. |
| Robot speaks with the browser voice and there is no speech-to-text | `ELEVENLABS_API_KEY` is missing in `.env`. |
| "robot is busy" | Wait, or ✋ STOP. |

## Repository

| Path | Contents |
|---|---|
| [src/kitchen_agent/](src/kitchen_agent/) | **TeaMote**: agent loop, tools and guardrails, sim kitchen, app server and web page ([docs/07](docs/07-kitchen-agent.md)) |
| [tests/](tests/) | Offline tests: guardrails, every sim scenario, order dialog, Gemini plumbing |
| [voice-agent/](voice-agent/) | Alternative voice → Claude agent → camera / VLA pipeline |
| [smolvla/](smolvla/) | SmolVLA fine-tuning notebook and policy config |
| [configs/](configs/) | Hardware notes ([start here](configs/hardware.md)), Station config, camera udev rule, teleop offsets |
| [src/teleop/](src/teleop/) | Leader → follower teleop ([changes](src/teleop/CHANGES.md)) |
| [scripts/](scripts/) | Recording (`record_episodes.py`), replay, teleop diagnostics, bus probe, setup check |
| [docs/08-demo-video.md](docs/08-demo-video.md), [video/](video/) | Demo video script and renderer |
| [poster/](poster/) | Poster |

### Teleop and data recording

```bash
cd ~/tools/station && ./station --web --tcp          # Station, web UI http://localhost:8889
uv run --project ~/norma-core/software/station/examples/st3215-remote-teleop-py \
  python src/teleop/main.py --leader-server localhost --leader-bus 5B61034821 \
  --follower-server localhost --follower-bus 5B61034577
```

Ctrl+C on teleop releases follower torque, so hold the arm first. Datasets and checkpoints are git-ignored; share them via the HF Hub.
