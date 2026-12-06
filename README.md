# TeaMote — wave or say it, your robot makes the tea

Team OOD · Benelux Robotics Hackathon 2026 · *Embodied with North Star* track.

[![TeaMote demo video](https://img.youtube.com/vi/CiTRjBiUMGI/maxresdefault.jpg)](https://youtu.be/CiTRjBiUMGI)

▶ **[Watch the demo on YouTube](https://youtu.be/CiTRjBiUMGI)** (1:45). It shows two real runs: a voice order, and a
gesture order where black tea has run out.

You show a hand gesture (or speak) to an iPhone. TeaMote asks which tea and how much sugar. Then a **Claude Code
agent** ([voice-agent](voice-agent/), Claude Agent SDK) takes over:
1. It looks at the table through the camera.
2. It confirms the plan with you on the phone.
3. It calls `vla_execute`, which moves the ElRobot arm through a pluggable policy, to put the tea into the mug.

It reports back by voice and adapts when the table isn't as expected.

```
iPhone (Safari web app) ──USB──► laptop: TeaMote app ──► Claude Code agent (voice-agent) ──► policy ──────► ElRobot arm
  gestures · voice                order dialog · STOP     camera_capture · ask_confirm ·        (Station)
                                  confirm gate             vla_execute(x, y) · say      (replay / SmolVLA)
```

![TeaMote poster: how it works](poster/teamote_poster.png)

## 1. Setup (once, on the laptop: Ubuntu or macOS)

```bash
uv sync --extra voice --extra claude                   # TeaMote + voice-agent (Claude Agent SDK)
cp .env.example .env                                   # ELEVENLABS_API_KEY (robot voice, speech-to-text)
cp voice-agent/.env.example voice-agent/.env           # CAMERA_SOURCE, VLA_POLICY, CLAUDE_MODEL, (ANTHROPIC_API_KEY)
uv run python -m kitchen_agent.app.claude_login        # sign in Claude Code once (or set ANTHROPIC_API_KEY instead)
uv run pytest -q                                       # all tests should pass
```

Never commit `.env` files.
- `VLA_POLICY=module:Class` picks the policy that moves the arm. If it's empty, `DummyVLAPolicy` is used and the arm doesn't move.
- `CAMERA_SOURCE=dataset` uses frames from the team's HF dataset instead of a live camera, which is good for testing.

See [voice-agent/README.md](voice-agent/README.md).

For the real arm: Station, the camera udev rule and the arm ports are in [configs/hardware.md](configs/hardware.md).
The arm poses the agent uses are recorded as described in [docs/07-kitchen-agent.md](docs/07-kitchen-agent.md).

## 2. Run the demo (iPhone on a cable)

**a. Connect the iPhone by USB.** It becomes the laptop's network and gives it internet through mobile data.

1. iPhone: **Settings → Personal Hotspot → Allow Others to Join** on.
2. Plug it into the laptop with a data cable. On the iPhone, tap **Trust** and enter the passcode.
3. Check that the laptop got an address: `ip -4 addr | grep 172.20.10` (Ubuntu) or `ifconfig | grep 172.20.10`
   (macOS) should print one line.

**b. Start TeaMote on the laptop**, *after* the cable is connected:

```bash
# demo: Claude Code agent + live table camera + VLA policy from voice-agent/.env (Station running)
uv run python -m kitchen_agent.app --https --host 0.0.0.0 --port 8443 \
  --planner claude --claude-camera webcam --claude-camera-index 4

# Claude agent without the robot: dataset camera frames + DummyVLAPolicy
uv run python -m kitchen_agent.app --https --host 0.0.0.0 --port 8443 --planner claude

# offline rehearsal: built-in simulated kitchen and rule planner (no Claude, no arm)
uv run python -m kitchen_agent.app --https --host 0.0.0.0 --port 8443 --planner rule
```

It prints every address it can be reached on. Use the `https://172.20.10.x:8443` one.
The live camera must not be held by Station (see [configs/hardware.md](configs/hardware.md)).
Each Claude run is traced in `logs/claude/<time>/`. The trace has the camera frames, VLA requests with the grasp
point, Claude's reasoning and the cost.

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
| Confirm: Claude has looked at the table and asks | 👍 go · 👎 no | "yes", "no" |
| Anytime | ✋ **STOP**: the arm stops, the order is cancelled · 👎 cancel the order | "stop", "cancel" |

The page has a **✋ Gesture mode / 🎙 Voice mode** switch. Gesture mode is the step-by-step order above, with the
mic off. Voice mode turns gestures off: tap **🎙 Talk**, say what you want in any language, tap again to send. The
text goes straight to Claude, which answers in the same language. Every MCP call Claude makes (tool, arguments,
result) is listed in the **Conversation** panel.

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
| Laptop only | `uv run python -m kitchen_agent.app` → http://localhost:8000 (the laptop's own webcam; Claude is the default planner, add `--planner rule` for the offline sim) |

## Troubleshooting

| Problem | Fix |
|---|---|
| No `172.20.10.x` address | Re-plug, tap **Trust** on the iPhone, and check that Personal Hotspot is on. Try another cable (charge-only cables don't work). |
| Safari: "This Connection Is Not Private" | The certificate isn't trusted yet. Do steps c1–c2. |
| `ssl.SSLError: ... INVALID_CERTIFICATE` at start | A certificate made by an older version of the app (old OpenSSL 1.1, e.g. from conda, duplicated an extension). Delete `~/.cache/kitchen_agent/cert.pem` and start again; it is regenerated and checked at start. Then redo steps c1–c2 on the iPhone. |
| Camera or mic blocked | The page must be opened over **https**, and the start button must be tapped. |
| No gestures / the ring never moves | The gesture model loads from the internet on first use. Check that the hotspot has data. |
| Robot speaks with the browser voice and there is no speech-to-text | `ELEVENLABS_API_KEY` is missing in `.env`. |
| "Claude Code is not signed in" | `uv run python -m kitchen_agent.app.claude_login`, or put `ANTHROPIC_API_KEY` in `voice-agent/.env`, then restart the app. |
| "robot is busy" | Wait, or ✋ STOP. |

## Repository

| Path | Contents |
|---|---|
| [src/kitchen_agent/](src/kitchen_agent/) | **TeaMote** app: order dialog, web page, server, and [claude_backend.py](src/kitchen_agent/app/claude_backend.py) (connects voice-agent's Claude to the app: gesture/voice mode, ask_confirm, MCP calls shown in the conversation). The built-in sim kitchen and rule/Gemini planners are kept for offline rehearsal ([docs/07](docs/07-kitchen-agent.md)). |
| [tests/](tests/) | Offline tests: guardrails, every sim scenario, order dialog, Gemini plumbing |
| [voice-agent/](voice-agent/) | **The agent**: Claude Agent SDK session, `camera_capture` / `vla_execute` tools, camera sources, VLA policy interface. It also runs on its own as a terminal voice agent. |
| [smolvla/](smolvla/) | SmolVLA fine-tuned on our dataset: data, checkpoints on the HF Hub, how to run them on the arm |
| [configs/](configs/) | Hardware notes ([start here](configs/hardware.md)), Station config, camera udev rule, teleop offsets |
| [src/teleop/](src/teleop/) | Leader → follower teleop ([changes](src/teleop/CHANGES.md)) |
| [scripts/](scripts/) | Recording (`record_episodes.py`), replay, teleop diagnostics, bus probe, setup check |
| [docs/08-demo-video.md](docs/08-demo-video.md), [video/](video/) | Demo video script and renderer |
| [poster/](poster/) | Poster ([PDF](poster/teamote_poster.pdf)) |

### Teleop and data recording

```bash
cd ~/tools/station && ./station --web --tcp          # Station, web UI http://localhost:8889
scripts/station.sh restart                          # or: start | stop | status | log | cams (background, logs to run.log)
uv run --project ~/norma-core/software/station/examples/st3215-remote-teleop-py \
  python src/teleop/main.py --leader-server localhost --leader-bus 5B61034821 \
  --follower-server localhost --follower-bus 5B61034577
```

Ctrl+C on teleop releases follower torque, so hold the arm first. Datasets and checkpoints are git-ignored; share them via the HF Hub.

## License

[MIT](LICENSE). [src/teleop/](src/teleop/) is adapted from NormaCore's `st3215-remote-teleop-py` example in
[norma-core](https://github.com/norma-core/norma-core) and keeps its MIT license ([src/teleop/LICENSE](src/teleop/LICENSE)).
