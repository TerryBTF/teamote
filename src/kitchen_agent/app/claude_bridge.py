"""TeaMote ↔ voice-agent: run the team's Claude Code agent (voice-agent/) behind the TeaMote app.

What comes from voice-agent, unchanged: the Claude Agent SDK session (RobotAgent, its system + scene prompt),
the camera_capture / vla_execute MCP tools, the camera sources (HF dataset frames or a webcam), the VLA
policy (VLA_POLICY=module:Class, default DummyVLAPolicy) and the per-run trace (logs/claude/<ts>/).

What TeaMote adds:
- the order text from the phone ("Make me black tea with one sugar cube.") as the user turn;
- two more in-process tools: ask_confirm (👍/👎 card on the phone) and say (robot voice + subtitles);
- guardrails: vla_execute is refused until the user said yes, and STOP blocks/aborts the policy;
- every trace event is mirrored to the page (camera frames, VLA requests with the grasp point, results).
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from claude_agent_sdk import ClaudeSDKClient, create_sdk_mcp_server, tool
from voice_agent.agent import RobotAgent
from voice_agent.camera import Camera as VACamera, DatasetCamera
from voice_agent.tools import build_robot_server
from voice_agent.trace import RunLog
from voice_agent.vla_policy import VLAResult, load_policy

TEAMOTE_PROMPT = """

You are TeaMote's brain. Requests come from the TeaMote phone app: the user ordered remotely with hand
gestures, e.g. "Make me black tea with one sugar cube." Your text is shown as subtitles and read aloud.

Extra tools from the app:
- mcp__teamote__ask_confirm(question): yes/no question on the user's phone (thumbs up / down). Returns yes or no.
- mcp__teamote__say(text): one short spoken progress update.

How to handle an order:
1. camera_capture first. Check: is the requested tea there, is there a mug, is anything already in it?
2. Before the first vla_execute, call ask_confirm with the plan in one short sentence, mentioning anything
   unexpected you saw. If the answer is no, stop. vla_execute is refused until the user said yes.
3. Trained skills: taking a tea packet out of the box and putting it into the mug. If the order needs something
   there is no skill for (e.g. sugar cubes), say so in the confirm question and skip that part.
4. If something isn't as expected (requested tea missing, no mug, ...), explain it and offer an alternative with
   ask_confirm instead of guessing.
5. Keep it short: at most one say() between actions. Reply in English. Your final reply is one sentence saying
   what was done (or why not).
"""


class GatedPolicy:
    """Wraps the VLA policy: refuses until the user confirmed, and while STOP is active."""

    def __init__(self, policy):
        self.inner = policy
        self.confirmed = False
        self.stopped = threading.Event()

    def run(self, req, get_frame):
        if self.stopped.is_set():
            return VLAResult(False, "STOPPED by the user; no more motion allowed")
        if not self.confirmed:
            return VLAResult(False, "refused: confirm the plan with mcp__teamote__ask_confirm before moving the arm")
        return self.inner.run(req, get_frame)

    def stop(self):
        self.stopped.set()
        self.inner.stop()

    def __getattr__(self, name):
        return getattr(self.inner, name)


class MirrorLog(RunLog):
    """voice-agent's RunLog that also forwards each event to TeaMote (on_event(kind, data))."""

    on_event: Callable[[str, dict], None] | None = None

    def event(self, kind: str, **data: Any) -> None:
        super().event(kind, **data)
        if self.on_event:
            try:
                self.on_event(kind, data)
            except Exception:  # the page must never break the agent
                pass


class ClaudeBridge:
    """One long-lived Claude session (its own asyncio loop thread); run() handles one order, blocking."""

    def __init__(self, camera_source: str | None = None, camera_index: int | None = None, log_root: Path | None = None):
        source = camera_source or os.getenv("CAMERA_SOURCE", "dataset")
        if source == "dataset":
            self.camera = DatasetCamera(
                repo_id=os.getenv("DATASET_REPO", "FN8211/Hackthon-OOD"),
                image_key=os.getenv("DATASET_IMAGE_KEY", "observation.images.third_person"),
                display_size=int(os.getenv("DATASET_DISPLAY_SIZE", "672")),
                frame_mode=os.getenv("DATASET_FRAME_MODE", "start"),
            )
        else:
            idx = camera_index if camera_index is not None else int(os.getenv("CAMERA_INDEX", "0"))
            self.camera = VACamera(index=idx, max_width=int(os.getenv("CAMERA_MAX_WIDTH", "1024")))
        self.camera_desc = f"{source}" + (f" ({os.getenv('DATASET_REPO', 'FN8211/Hackthon-OOD')})" if source == "dataset" else "")
        self.policy = GatedPolicy(load_policy(os.getenv("VLA_POLICY")))
        self.policy.load()
        self.model = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
        self.log = MirrorLog(log_root or "logs/claude")
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="claude-loop").start()
        self.agent: RobotAgent | None = None
        # per-order hooks, set by run()
        self.confirm: Callable[[str], bool] = lambda q: False
        self.say: Callable[[str], Any] = lambda t: None
        self.on_tool: Callable[[str, dict, dict], None] = lambda n, a, r: None

    # ------------------------------------------------------------------ tools TeaMote adds
    def _teamote_server(self):
        @tool("ask_confirm", "Ask the remote user a yes/no question on their phone (thumbs up / down). "
              "Returns 'yes' or 'no'. Required before the first vla_execute.",
              {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]})
        async def ask_confirm(args):
            q = str(args.get("question", ""))
            yes = await asyncio.to_thread(self.confirm, q)
            if yes:
                self.policy.confirmed = True
            self.on_tool("ask_confirm", {"question": q}, {"ok": True, "answer": "yes" if yes else "no"})
            return {"content": [{"type": "text", "text": "yes" if yes else "no"}]}

        @tool("say", "Speak one short sentence to the user (subtitles + voice) as a progress update.",
              {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
        async def say(args):
            await asyncio.to_thread(self.say, str(args.get("text", "")))
            return {"content": [{"type": "text", "text": "said"}]}

        server = create_sdk_mcp_server(name="teamote", version="0.1.0", tools=[ask_confirm, say])
        return server, ["mcp__teamote__ask_confirm", "mcp__teamote__say"]

    async def _ensure_agent(self) -> RobotAgent:
        if self.agent is None:
            robot, robot_tools = build_robot_server(self.camera, self.policy, self.log,
                                                    float(os.getenv("VLA_MAX_DURATION_S", "60")))
            app_server, app_tools = self._teamote_server()
            agent = RobotAgent(robot, robot_tools, model=self.model, log=self.log)
            agent.options.mcp_servers["teamote"] = app_server
            agent.options.allowed_tools = [*robot_tools, *app_tools]
            agent.options.system_prompt += TEAMOTE_PROMPT
            agent.client = ClaudeSDKClient(options=agent.options)     # rebuild with TeaMote's tools added
            await agent.__aenter__()
            self.agent = agent
        return self.agent

    async def _ask(self, text: str) -> str:
        agent = await self._ensure_agent()
        return await agent.ask(text)

    # ------------------------------------------------------------------ public
    def run(self, text: str, *, confirm, say, on_event, on_tool) -> dict:
        """Handle one order. Returns {success, summary, tool_calls, seconds}."""
        self.confirm, self.say, self.on_tool = confirm, say, on_tool
        self.policy.confirmed = False
        self.policy.stopped.clear()
        stats = {"tool_calls": 0, "vla_ok": None}

        def mirror(kind, data):
            if kind in ("tool_call",):
                stats["tool_calls"] += 1
            if kind == "vla_result":
                stats["vla_ok"] = bool(data.get("success"))
            on_event(kind, data)

        self.log.on_event = mirror
        self.log.new_turn()
        if hasattr(self.camera, "new_scene"):
            self.camera.new_scene()          # dataset mode: a fresh table scene per order
        self.log.event("user_text", text=text, source="teamote")
        t0 = time.time()
        try:
            reply = asyncio.run_coroutine_threadsafe(self._ask(text), self.loop).result()
        except Exception as e:
            self.agent = None                # reconnect next time
            raise RuntimeError(f"Claude agent failed: {type(e).__name__}: {e}") from e
        finally:
            self.log.on_event = None
        if reply.startswith(("Not logged in", "Invalid API key")):
            self.agent = None
            raise RuntimeError("Claude Code is not signed in on this machine. Run `uv run python -m kitchen_agent.app.claude_login` "
                               "(or set ANTHROPIC_API_KEY in voice-agent/.env) and restart the app.")
        if reply:
            say(reply)
        ok = bool(self.policy.confirmed and stats["vla_ok"] and not self.policy.stopped.is_set())
        return {"success": ok, "summary": reply, "tool_calls": stats["tool_calls"], "seconds": round(time.time() - t0, 1)}

    def stop(self):
        self.policy.stop()
        if self.agent is not None:
            asyncio.run_coroutine_threadsafe(self.agent.interrupt(), self.loop)

    def file(self, rel: str) -> Path | None:
        """A file from this session's trace folder (camera frames, annotated VLA requests)."""
        p = (self.log.dir / rel).resolve()
        return p if p.is_file() and str(p).startswith(str(self.log.dir.resolve())) else None
