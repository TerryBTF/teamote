# TeaMote app: order dialog, planners and the sim kitchen

Gesture or speak → the order dialog collects tea and sugar → a planner checks the table, confirms with you and
moves the arm → voice report. Code: [src/kitchen_agent/](../src/kitchen_agent/).

The app has three planners:
- **`claude`** (the default) hands the order to the Claude Code agent in [voice-agent/](../voice-agent/). This is
  what the demo runs; see [Claude backend](#claude-backend---planner-claude-the-default).
- **`gemini`** is the first version of the agent: Gemini function calling over the built-in tools below.
- **`rule`** is a scripted baseline that needs no API keys.

`gemini` and `rule` drive the built-in simulated kitchen, which is kept for offline rehearsal.

## The loop (`gemini` / `rule` planners)
```
request (gesture dialog ☝️ → tea → sugar, voice or text)
   └─► planner (Gemini function calling, or RulePlanner baseline)
          ├─ look()          camera → Gemini vision → JSON scene (mug, contents, supplies, loose items)
          ├─ ask_confirm()   speak the plan, wait for 👍 / ✋
          ├─ pick(item)      simulated kitchen
          ├─ place_into(cup)
          ├─ look()          verify the mug contents actually changed; retry once, then ask a human
          ├─ say()           ElevenLabs TTS
          └─ finish()
```
Guardrails are in code ([tools.py](../src/kitchen_agent/tools.py)), not only in the prompt:
- no motion before 👍
- STOP (Ctrl+C / ✋) blocks motion
- at most 3 picks per item
- `finish(success)` is refused unless `look()` ran after the last motion

Every run writes `logs/runs/<time>/trace.jsonl` + camera frames (git-ignored).

## Run (terminal)
```bash
uv sync --extra voice                     # repo root
cp .env.example .env                      # add Gemini / Vertex + ElevenLabs keys

# offline, no keys, no arm: simulated kitchen + rule planner
uv run python -m kitchen_agent --planner rule --scenario cup_has_tea --gesture two --yes --no-tts

# Gemini agent on the simulated kitchen
uv run python -m kitchen_agent --scenario no_black_tea --task "black tea with one sugar please"

# test the vision prompt on a photo of the real table
uv run python -m kitchen_agent --planner rule --image table.jpg --gesture one --yes

uv run pytest -q                          # offline tests
```
Sim scenarios (the "changes" to rehearse): `normal`, `cup_has_tea`, `no_black_tea`, `no_cup`, `cup_tipped`, `flaky_grasp`.

`--robot station` (`StationRobot` in [robot.py](../src/kitchen_agent/robot.py)) was a pose-based arm driver for the
`gemini` / `rule` planners. It needs a `tactile.py` module that is not in this repository, so it doesn't run here.
On the real arm, use the `claude` planner with a `VLA_POLICY` instead.

## App window (gestures + voice)
```bash
uv run python -m kitchen_agent.app                          # Claude agent → http://localhost:8000
uv run python -m kitchen_agent.app --planner rule           # sim kitchen + rule planner, no keys
uv run python -m kitchen_agent.app --planner gemini         # Gemini agent on the sim kitchen
uv run python -m kitchen_agent.app --https --host 0.0.0.0   # another device opens https://<this-ip>:8000
```
Click **Enable camera, mic & sound**, then order.

Ordering is a short dialog (`app/dialog.py`). The robot speaks each question, and the page shows the options for the
current step as big tiles (clicking works too). The same gesture means different things at different steps:

| Step | ☝️ Pointing_Up | ✌️ Victory | ✊ Closed_Fist | 👍 Thumb_Up | 👎 Thumb_Down | ✋ Open_Palm |
|---|---|---|---|---|---|---|
| 1 Order (idle) | start an order | – | – | – | – | – |
| 2 Tea | black tea | green tea | – | – | cancel order | stop / cancel |
| 3 Sugar | 1 cube | 2 cubes | no sugar | – | cancel order | stop / cancel |
| 4 Confirm (agent looked at the table) | – | – | – | yes, go | no | stop |
| 5 Making | – | – | – | – | – | **STOP the arm** |

- Hold a gesture for 0.7 s to pick (0.6 s for yes/no, 0.3 s for stop).
- After a gesture fires, it must be released (show something else for 0.3 s) before it counts again. So ☝️ "order"
  doesn't also pick ☝️ "black tea".
- A step with no answer for 45 s cancels the order.
- Voice and typing work at every step: "a drink please" starts the dialog, then "green" / "the black one" / "two" /
  "no sugar" / "cancel". A full sentence ("green tea with two sugars") skips the dialog and goes straight to the agent.
- The confirm step is the agent's own `ask_confirm()` after it looked at the table, so it reflects what the camera sees.

The page (TeaMote branding, dark) has:
- a robot avatar with live subtitles
- a big webcam view with the hand skeleton and a hold-to-select ring
- an order card with big tiles
- a mug illustration that fills as items land
- ⚡ "change detected" in the agent timeline (mug not empty, item out, mug missing or tipped, failed grasp)
- a receipt card when the run ends
- an EN / 中文 toggle (UI only)
- sound effects
- **D** for the debug bar: planner and robot mode, sim scenario dropdown, warnings

With `--camera` (Gemini planner), the Kitchen card also shows the live table camera (`/api/kitchen.jpg`, shared with
`look()` through a lock).

### iPhone app (installable web app)
TeaMote installs on an iPhone from Safari, with no App Store or Mac needed. Webcam and mic need HTTPS, so run:
```bash
uv run python -m kitchen_agent.app --https --host 0.0.0.0 --port 8443   # prints every address it can be reached on
```
The phone must reach this machine: over the iPhone's hotspot (USB or Wi-Fi), on the same Wi-Fi (LAN address), or
through **Tailscale** (`100.x` / `*.ts.net` address, which also works on event Wi-Fi that blocks device-to-device
traffic). One-time setup on the iPhone:
1. Safari → `https://<address>:8443/teamote.crt` → Allow → Settings → *Profile Downloaded* → Install.
2. Settings → General → About → Certificate Trust Settings → turn on **TeaMote local**.
3. Safari → `https://<address>:8443` → Share → **Add to Home Screen**. Open TeaMote from the home screen and tap
   *Enable camera, mic & sound* (front camera; audio is unlocked by that tap).

The certificate covers all iPhone hotspot addresses (172.20.10.1–14, USB or Wi-Fi) plus this machine's LAN and
Tailscale addresses. It is only regenerated (redo steps 1–2) when the machine gets an address it doesn't cover.
For a quick test without installing anything, open the address in Safari and accept the warning. That works in the
browser, but the home-screen app needs the trusted certificate. On the phone, a floating ✋ STOP shows while an order
is running.

Voice: click **🎙 Talk** (or hold Space), speak, and release. ElevenLabs speech-to-text turns it into a request, or
into "yes" / "no" when the robot is asking, or "stop". Typing works the same way. The robot speaks with the ElevenLabs
voice if `ELEVENLABS_API_KEY` is set, otherwise with the browser's built-in voice. The page shows the conversation,
what the robot sees (latest scene and camera frame) and every tool call.

Notes: the gesture model runs in the browser and needs internet once to load MediaPipe from jsDelivr. Webcam and mic
only work on `localhost` or over HTTPS, hence `--https` (self-signed).

## Claude backend (`--planner claude`, the default)
Both input paths drive the Claude Code agent from [voice-agent/](../voice-agent/):
```bash
uv sync --extra voice --extra claude
uv run python -m kitchen_agent.app.claude_login                          # once: sign in to Claude Code
uv run python -m kitchen_agent.app                                       # → http://localhost:8000
uv run python -m kitchen_agent.app --claude-camera webcam --claude-camera-index 4   # override CAMERA_SOURCE
```
- The page has a **✋ Gesture mode / 🎙 Voice mode** switch (remembered in the browser).
  - Gesture mode: the step-by-step gesture order, mic off.
  - Voice mode: gestures off. Click **🎙 Talk**, speak, click again. ElevenLabs STT turns it into text, which goes
    straight to Claude (any language; Claude answers in the same language).
- Code: [claude_backend.py](../src/kitchen_agent/app/claude_backend.py). Every MCP call (tool, arguments and result)
  is listed in the page's Conversation panel.
- Claude's tools:
  - `camera_capture`: a frame from the camera set by `CAMERA_SOURCE` in `voice-agent/.env`. `station` reads the
    robot cameras through Station, `dataset` takes a random frame from the HF dataset (the default), and `webcam`
    uses a local camera.
  - `ask_confirm`: the 👍/👎 step. `vla_execute` is refused in code until the user said yes.
  - `vla_execute`: runs the policy set by `VLA_POLICY=module:Class` (`DummyVLAPolicy` if empty).
- The timeline shows the frame Claude looked at and the grasp point it chose. Everything Claude says is spoken
  (ElevenLabs) and shown as subtitles. Settings missing from the root `.env` are read from `voice-agent/.env`.
- Traces: `logs/claude/<time>/` (frames, VLA requests, Claude's reasoning); see
  [voice-agent/README.md](../voice-agent/README.md).
- Claude login: the `claude` CLI login (subscription) or `ANTHROPIC_API_KEY`.
- Stop teleop before the agent moves the arm: two writers fight over the goal positions.
