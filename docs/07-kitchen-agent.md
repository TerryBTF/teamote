# Kitchen agent (remote embodied helper)

Gesture at your laptop → Gemini agent plans → ElRobot follower makes the drink in the "kitchen" → voice report.
Code: [src/kitchen_agent/](../src/kitchen_agent/).

## The loop
```
request (gesture dialog ☝️ → tea → sugar, voice or text)
   └─► planner (Gemini function calling, or RulePlanner baseline)
          ├─ look()          overhead camera → Gemini vision → JSON scene (mug, contents, supplies, loose items)
          ├─ ask_confirm()   speak the plan, wait for 👍 / ✋
          ├─ pick(item)      recorded poses + gripper touch check (src/tactile.py)
          ├─ place_into(cup)
          ├─ look()          verify the mug contents actually changed; retry once, then ask a human
          ├─ say()           ElevenLabs TTS
          └─ finish()
```
Guardrails are in code ([tools.py](../src/kitchen_agent/tools.py)), not only in the prompt:
no motion before 👍 · STOP (Ctrl+C / ✋) blocks motion · max 3 picks per item · `finish(success)` refused unless
`look()` ran after the last motion. Every run writes `logs/runs/<time>/trace.jsonl` + camera frames (git-ignored).

## Run
```bash
uv sync --extra voice                     # repo root
cp .env.example .env                      # add GEMINI / Vertex + ElevenLabs keys

# offline, no keys, no arm: simulated kitchen + rule planner
uv run python -m kitchen_agent --planner rule --scenario cup_has_tea --gesture two --yes --no-tts

# Gemini agent on the simulated kitchen
uv run python -m kitchen_agent --scenario no_black_tea --task "black tea with one sugar please"

# test the vision prompt on a photo of the real table
uv run python -m kitchen_agent --planner rule --image table.jpg --gesture one --yes

# real arm + table camera
uv run python -m kitchen_agent --robot station --camera /dev/video4 --gesture two
uv run --group dev pytest -q              # 18 offline tests
```
Sim scenarios (the "changes" to show judges): `normal`, `cup_has_tea`, `no_black_tea`, `no_cup`, `cup_tipped`, `flaky_grasp`.

## App window (gestures + voice)
```bash
uv run python -m kitchen_agent.app                       # sim + rule planner → http://localhost:8000
uv run python -m kitchen_agent.app --planner gemini      # Gemini agent
uv run python -m kitchen_agent.app --robot station --camera /dev/video4 --planner gemini
uv run python -m kitchen_agent.app --https --host 0.0.0.0   # 2nd laptop opens https://<robot-pc-ip>:8000
```
Click **Enable camera, mic & sound**, then:

Ordering is a short dialog (`app/dialog.py`); the robot speaks each question and the page shows the
options for the current step as big tiles (click works too). Same gesture, different meaning per step:

| Step | ☝️ Pointing_Up | ✌️ Victory | ✊ Closed_Fist | 👍 Thumb_Up | 👎 Thumb_Down | ✋ Open_Palm |
|---|---|---|---|---|---|---|
| 1 Order (idle) | start an order | – | – | – | – | – |
| 2 Tea | black tea | green tea | – | – | cancel order | stop / cancel |
| 3 Sugar | 1 cube | 2 cubes | no sugar | – | cancel order | stop / cancel |
| 4 Confirm (agent looked at the table) | – | – | – | yes, go | no | stop |
| 5 Making | – | – | – | – | – | **STOP the arm** |

Hold 0.7 s to pick (0.6 s yes/no, 0.3 s stop). After a gesture fires it must be released (show
something else for 0.3 s) before it counts again, so ☝️ "order" doesn't also pick ☝️ "black tea".
A step with no answer for 45 s cancels the order. Voice/typing works at every step: "a drink please"
starts the dialog, then "green" / "the black one" / "two" / "no sugar" / "cancel"; a full sentence
("green tea with two sugars") skips the dialog and goes straight to the agent. The confirm step is the
agent's own `ask_confirm()` after `look()`, so it reflects what the camera sees.

Page (TeaMote branding, dark): robot avatar with live subtitles; big webcam with hand skeleton and a hold-to-select
ring; order card with big tiles; a mug illustration that fills as items land (from look() and place_into results);
⚡ "change detected" (mug not empty, item out, mug missing/tipped, failed grasp) in the agent timeline; a receipt
card when the run ends; EN/中文 toggle (UI only — robot speech is still English); sound effects; **D** shows the
debug bar (planner/robot mode, sim scenario dropdown, warnings). With `--camera`, the Kitchen card also shows the
live table camera (`/api/kitchen.jpg`, shared with look() through a lock).

### iPhone app (installable web app)
TeaMote installs on an iPhone from Safari (no App Store or Mac needed). Webcam and mic need HTTPS, so run:
```bash
uv run python -m kitchen_agent.app --https --host 0.0.0.0 --port 8443   # prints every address it can be reached on
```
The phone must reach this machine: same Wi-Fi (LAN address), or install the **Tailscale** app on the iPhone and
sign in to the same account (`100.x` / `*.ts.net` address — works from anywhere, survives event Wi-Fi that blocks
device-to-device traffic). One-time setup on the iPhone:
1. Safari → `https://<address>:8443/teamote.crt` → Allow → Settings → *Profile Downloaded* → Install.
2. Settings → General → About → Certificate Trust Settings → turn on **TeaMote local**.
3. Safari → `https://<address>:8443` → Share → **Add to Home Screen**. Open TeaMote from the home screen,
   tap *Enable camera, mic & sound* (front camera; audio is unlocked by that tap).
The certificate covers all iPhone hotspot addresses (172.20.10.1–14, USB or Wi-Fi) plus this machine's LAN/Tailscale addresses; it is only regenerated (redo steps 1–2) when the machine gets an address it does not cover.
Quick test without installing anything: open the address in Safari and accept the warning (works in the browser,
but the home-screen app needs the trusted certificate). Phone layout: floating ✋ STOP while an order/run is active.

Voice: click **🎙 Talk** (or hold Space), speak, release → ElevenLabs speech-to-text → it becomes a request,
or "yes"/"no" when the robot is asking, or "stop". Typing works the same way.
Robot speech: ElevenLabs voice if `ELEVENLABS_API_KEY` is set, otherwise the browser's built-in voice.
The page shows the conversation, what the robot sees (latest scene + camera frame) and every tool call.
The sim scenario dropdown (press D) switches the simulated kitchen between "changes" for rehearsing.

Notes: the gesture model runs in the browser (needs internet once to load MediaPipe from jsDelivr).
Webcam/mic only work on `localhost` or HTTPS, hence `--https` (self-signed: click through the browser warning once).

## Claude backend (`--planner claude`, the default)
Both input paths drive the Claude Code agent from [voice-agent/](../voice-agent/) instead of Gemini/rules:
```bash
uv sync --extra voice --extra claude
uv run python -m kitchen_agent.app.claude_login                          # once: sign in Claude Code
uv run --extra voice --extra claude python -m kitchen_agent.app          # → http://localhost:8000
uv run python -m kitchen_agent.app --claude-camera webcam --claude-camera-index 4   # real camera
```
- The page has a **✋ Gesture mode / 🎙 Voice mode** switch (remembered in the browser). Gesture mode: the
  step-by-step gesture order, mic off. Voice mode: gestures off; click **🎙 Talk**, speak, click again →
  ElevenLabs STT → the text goes straight to Claude (any language; Claude answers in the same language).
- Code: [claude_backend.py](../src/kitchen_agent/app/claude_backend.py). Every MCP call (tool + arguments +
  result) is listed in the page's Conversation panel.
- Claude's tools: `camera_capture` (random frame from the HF dataset by default, or the webcam:
  `CAMERA_SOURCE` in `voice-agent/.env`), `ask_confirm` (the 👍/👎 step; `vla_execute` is refused in code
  until the user said yes), `vla_execute(instruction, x, y)` (`VLA_POLICY=module:Class`, dummy by default).
- Timeline shows the frame Claude looked at and the grasp point it chose; everything Claude says is spoken
  (ElevenLabs) and shown as subtitles. Settings missing from the root `.env` are read from `voice-agent/.env`.
- Traces: `logs/claude/<time>/` (frames, VLA requests, Claude's reasoning), see voice-agent/README.md.
- Claude login: the `claude` CLI login (subscription) or `ANTHROPIC_API_KEY`.

## Real-arm setup (on site)
1. Calibrate the tactile module first ([06-tactile.md](06-tactile.md)): gripper open/closed, thresholds.
2. Record poses with the leader during teleop (`pose save` is read-only, safe alongside teleop):
   ```bash
   python3 src/tactile.py pose save home
   for it in black_tea green_tea sugar; do
     python3 src/tactile.py pose save above_$it   # move follower above the item, then run
     python3 src/tactile.py pose save at_$it      # gripper around the item
   done
   python3 src/tactile.py pose save above_cup
   python3 src/tactile.py pose save at_cup        # just above the rim, where we release
   ```
3. Camera: Station's `usb-video` grabs the cameras. For agent runs set `usb-video.enabled: false` in
   `station.yaml` and restart Station, so OpenCV can open the table camera (`/dev/video4`, check it's not black).
4. Stop teleop before running the agent (two writers fight over goal positions).

## Still to do
- [x] App window: webcam gestures (MediaPipe), push-to-talk speech-to-text, robot voice, confirm card, STOP
- [x] Step-by-step order dialog (order → tea → sugar → confirm → making), context-dependent gestures
- [ ] Get the ElevenLabs key (Discord coupon) and try speech-to-text + voice for real
- [ ] Try the 2-laptop setup with `--https` on the venue Wi-Fi
- [ ] First live Gemini run (not yet tested against the real API; offline tests use a fake client)
- [ ] Tune the vision prompt on real table photos; fix item names in `config.py` to match the real props
