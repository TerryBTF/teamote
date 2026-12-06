# voice_agent: voice → Claude → camera / VLA policy

```
 voice in  ──► ElevenLabs STT ──text──► Claude (Agent SDK = Claude Code used as a library)
 voice out ◄── ElevenLabs TTS ◄─text──┘     │  in-process MCP tools
                                           ├─ camera_capture(view)                      → image + frame_id + size
                                           ├─ vla_execute(instruction, x, y | side, frame_id) → {success, message}
                                           └─ ask_confirm(question)  (only when run from the TeaMote app)
```

One Python process runs everything. The tools are registered with `create_sdk_mcp_server`, so they are in-process
MCP tools: no separate MCP server process and no stdio. To Claude they are MCP tools; to you they are ordinary async
functions.

## Run

```bash
cd voice-agent
cp .env.example .env          # set ELEVENLABS_API_KEY; Claude uses the logged-in claude CLI or ANTHROPIC_API_KEY
uv sync --python 3.12
uv run voice-agent --text     # keyboard first: Claude + camera + DummyVLAPolicy
uv run voice-agent            # voice mode: Enter starts speaking, Enter ends
```

On macOS the first run asks for camera and microphone access; grant it to the terminal.

From the repository root, `uv sync --extra claude` installs this package into the TeaMote app's environment.

## Camera sources

`CAMERA_SOURCE` in `.env` (or `--camera-source`) picks where `camera_capture` gets its frames.

**`dataset` (the default)** works without a robot. `camera_capture` takes a random frame from
`observation.images.third_person` in the HF dataset `FN8211/Hackthon-OOD`. An episode is downloaded the first time
it is used and cached after that.
- The frames are 224×224 and are upscaled to 672×672 for Claude. Claude points in the 672 image, and `vla_execute`
  maps the point back to the 224 frame for the policy (`req.target_xy`). The log has both.
- The scene stays the same within one turn; each new user message gets a new scene.
- `DATASET_FRAME_MODE=start` only picks from the first frames of each episode (before the arm hides the tea bags);
  `random` picks any frame.

**`station`** reads the robot's cameras on the real robot. Station holds those USB cameras, so they are not
`/dev/video*` devices; the frames come from Station's usbvideo queues.
- `STATION_CAMERAS=table=Trust,wrist=USB Camera` matches cameras by product name. The first view (table) is the one
  Claude points in for `vla_execute`; `camera_capture` can take `view=wrist` for the gripper view.
- Check with `uv run python -m voice_agent.camera --save /tmp/cams`.
- Restart Station after replugging a camera.

**`webcam`** uses a local camera through OpenCV (`CAMERA_INDEX`).

The scene description is `SCENE_PROMPT` in `agent.py`: a paper box on the right holds a green tea and a black tea
packet, and the grasp point is the centre of the "ah" logo at the top of the label.

## Policies

`VLA_POLICY=module:Class` in `.env` picks the `VLAPolicy` that `vla_execute` runs. Empty means `DummyVLAPolicy`,
which doesn't move the arm.

**`voice_agent.replay_policy:ReplayVLAPolicy`** replays recorded teleop episodes on the real arm.
- With this policy, `vla_execute` takes `side=left|right` instead of a point: Claude finds the requested tea in the
  table camera image and says which slot of the box it is in.
- Each side replays one recorded episode (`VLA_REPLAY_SIDES=left=29,right=1`). In the dataset, task "1" always picks
  from the right slot and task "2" from the left.
- It runs through `scripts/replay_episode.py`: a slow move to the first pose, then the recorded actions at 10 Hz.
  ✋ / "stop" halts it at once and the arm holds its pose.
- The box must stand where it stood during recording. It refuses to run while teleop is running.
- `VLA_REPLAY_DRY_RUN=1` computes the replay without moving the arm.

For a learned policy, see [Writing a VLA policy](#writing-a-vla-policy) below, and
[scripts/run_remote_policy.py](../scripts/run_remote_policy.py) for a runner tested on the arm.

## TeaMote front end (gestures / voice)

The web app in the repository root can use this agent as its backend: `uv run python -m kitchen_agent.app`
(`--planner claude` is the default), then open http://localhost:8000. The page switches between gesture mode and
voice mode; both end up in this package's `RobotAgent`. See the "Claude backend" section of
[docs/07-kitchen-agent.md](../docs/07-kitchen-agent.md); the bridge is
[src/kitchen_agent/app/claude_backend.py](../src/kitchen_agent/app/claude_backend.py).

## Trace logs

Every start creates a `logs/<YYYYmmdd-HHMMSS>/` folder (git-ignored; change it with `--log-dir` or `TRACE_DIR`):

```
logs/20261203-142526/
├── trace.md          # readable timeline with the images inline (open the Markdown preview in VS Code)
├── events.jsonl      # one JSON event per line, for scripts
├── camera/           # every camera_capture image: t001_<frame_id>.jpg
├── audio/            # t001_user.wav (microphone), t001_reply.wav (TTS output)
└── vla/t001_ab12cd/  # every vla_execute: request.jpg (grasp point marked), request.json, result.json
                      # your VLAPolicy can also write per-step images and actions into req.log_dir
```

The events are:
- the user's speech and its transcript (with STT latency)
- Claude's thinking summary and replies
- every tool call with its arguments and result
- token usage and cost per turn
- TTS text and latency
- VLA requests and results
- errors

`claude_result` has the `session_id`; Claude Code's own full transcript is the matching `<session_id>.jsonl` under
`~/.claude/projects/`.

## Writing a VLA policy

See `voice_agent/vla_policy.py`. Subclass `VLAPolicy` and implement `execute()`:

```python
# my_policy.py
from voice_agent.vla_policy import VLAPolicy, VLARequest, VLAResult

class SmolVLAPolicy(VLAPolicy):
    def load(self):
        ...  # load weights, connect to Station

    def execute(self, req: VLARequest, get_frame, should_stop) -> VLAResult:
        # req.instruction            the instruction Claude wrote, e.g. "pick up the red cup"
        # req.target_xy              grasp point in pixels (x, y), in the coordinates of req.frame
        # req.target_xy_normalized   the same, normalised to 0..1
        # req.image_size / req.frame the frame Claude pointed in (BGR)
        # get_frame()                a new frame (same camera, same scaling)
        # should_stop()              becomes True on Ctrl+C or exit; must be checked
        # req.log_dir                log folder for this call; store per-step frames and actions here
        ...
        return VLAResult(True, "grasped the red cup")

    def shutdown(self):
        ...  # hold the pose or go home; don't just drop torque and let the arm fall
```

Then set `VLA_POLICY=my_policy:SmolVLAPolicy` in `.env`. The module must be importable: put it in this folder, or
set `PYTHONPATH`.

Rules:
- `execute` runs in a worker thread and may block. Only one `execute` runs at a time (the base class serialises them).
- Exceptions are caught and returned to Claude as a `success=False` result; the program doesn't crash.
- Claude reads `message` as is. Say clearly why something failed (e.g. "gripper closed on nothing"), so Claude can
  decide whether to retry.
- Keep the safety limits (`--max-delta-ticks`, current thresholds) where you send Station commands.

## Files

| File | Contents |
|---|---|
| `main.py` | Main loop: listen → agent.ask → speak |
| `agent.py` | `ClaudeSDKClient` session, system prompt and scene description (`SCENE_PROMPT`); built-in tools such as Bash and Read are disabled |
| `tools.py` | MCP tools `camera_capture`, `vla_execute` and (from the app) `ask_confirm` |
| `camera.py` | `Camera` (local webcam), `DatasetCamera` (random frames from the HF dataset) and `StationCamera` (robot cameras through Station); the last 20 frames are kept by frame_id |
| `voice.py` | ElevenLabs Scribe STT + TTS (PCM played directly, no ffmpeg needed) |
| `vla_policy.py` | `VLAPolicy` interface and `DummyVLAPolicy` |
| `replay_policy.py` | `ReplayVLAPolicy`: replays recorded episodes on the real arm |
| `trace.py` | `RunLog`: per-run log folder, events.jsonl, trace.md |

## Why in-process MCP (not a separate MCP server, and not a hand-written function-calling loop)

- The Agent SDK's MCP tools are Claude Code's own tool-calling mechanism, which is stable. Image results, multi-turn
  context and the tool loop are handled by the SDK.
- In-process means no subprocess or stdio to manage. The camera handle and the policy object are shared directly,
  and Ctrl+C can stop the policy directly.
- To switch to the Messages API later (lower latency, one layer less than the CLI), the function bodies in
  `tools.py` can move over unchanged.
- The model is set with `CLAUDE_MODEL`, default `claude-opus-5-5`. If it's too slow for voice, try
  `claude-sonnet-5-5`.
