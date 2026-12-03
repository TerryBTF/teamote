# Kitchen agent (remote embodied helper)

Gesture at your laptop → Gemini agent plans → ElRobot follower makes the drink in the "kitchen" → voice report.
Code: [src/kitchen_agent/](../src/kitchen_agent/).

## The loop
```
request (gesture ☝️/✌️/🤟 or text)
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

| Gesture (MediaPipe built-in) | Meaning | Hold |
|---|---|---|
| ☝️ Pointing_Up / ✌️ Victory / 🤟 ILoveYou | request 1 / 2 / 3 (see `GESTURE_TASKS` in config.py) | 0.8 s |
| 👍 Thumb_Up / 👎 Thumb_Down | answer the robot's question | 0.6 s |
| ✋ Open_Palm | STOP (any time) | 0.35 s |

Voice: click **🎙 Talk** (or hold Space), speak, release → ElevenLabs speech-to-text → it becomes a request,
or "yes"/"no" when the robot is asking, or "stop". Typing works the same way.
Robot speech: ElevenLabs voice if `ELEVENLABS_API_KEY` is set, otherwise the browser's built-in voice.
The page shows the conversation, what the robot sees (latest scene + camera frame) and every tool call.
The sim scenario dropdown switches the simulated kitchen between "changes" for rehearsing.

Notes: the gesture model runs in the browser (needs internet once to load MediaPipe from jsDelivr).
Webcam/mic only work on `localhost` or HTTPS, hence `--https` (self-signed: click through the browser warning once).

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
- [ ] Get the ElevenLabs key (Discord coupon) and try speech-to-text + voice for real
- [ ] Try the 2-laptop setup with `--https` on the venue Wi-Fi
- [ ] First live Gemini run (not yet tested against the real API; offline tests use a fake client)
- [ ] Tune the vision prompt on real table photos; fix item names in `config.py` to match the real props
