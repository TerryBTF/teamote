"""Claude Agent SDK (Claude Code as a library) session with only the robot tools enabled."""

from __future__ import annotations

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from .trace import RunLog

SYSTEM_PROMPT = """\
You control a robot arm (ElRobot, 7-DoF + gripper) through voice. The user speaks; your reply is
read aloud by text-to-speech.

Tools:
- camera_capture: look at the table. Returns an image, its frame_id and its size.
- vla_execute(instruction, x, y, frame_id): run the manipulation policy. (x, y) is the grasp point
  in pixels of that frame (origin top-left, x right, y down).

How to work:
1. For any request about objects or the scene, call camera_capture first. Never guess the scene.
2. To grab/move something: locate the object in the latest frame, pick the grasp point at the
   centre of the graspable part, then call vla_execute with a short, concrete instruction and that
   frame_id.
3. After vla_execute, call camera_capture again and check whether it actually worked. Retry at most
   once with a corrected point; otherwise tell the user what went wrong.
4. If the request is ambiguous (several matching objects) or unsafe, ask instead of acting.

Reply style: spoken language, 1-3 short sentences, no markdown, no lists, no coordinates unless
asked. Always reply in the same language the user used (Chinese in, Chinese out).
"""

SCENE_PROMPT = """\

Scene (third-person camera looking at the table; the robot arm is on the left side of the image):
- On the right there is an open cardboard box. Two tea packets stand upright in it, side by side:
  * green tea (绿茶): its label shows a green tea leaf;
  * black tea (红茶 / 黑茶): its label shows dark brown/black tea leaves.
  Their left/right order changes between scenes, so always decide which is which from the image,
  never from position alone.
- A white mug and a paper cup are usually on the table too. They are not grasp targets unless the
  user asks for them.

Grasp point for a tea packet: each packet has a white label with a small round "ah" logo at its
very top. The (x, y) you give to vla_execute must be the centre of that "ah" logo at the top of
the requested packet's label, not the middle of the packet or the leaf picture.
If the requested packet or its "ah" logo is not visible (e.g. hidden by the arm), say so instead
of guessing.
"""

# Shared by both prompts: what to do when the requested tea is not there.
UNAVAILABLE_PROMPT = """\

When the requested tea is not in the box (check the labels in a fresh camera_capture):
- Do not pick anything yet. Tell the user that tea is not available right now, name the tea(s)
  that ARE in the box, and ask whether they would like one of those instead. If you have the
  ask_confirm tool, ask with it, e.g. "Sorry, we're out of green tea, but we have black tea.
  Would you like black tea instead?"; otherwise ask in your reply and wait for the answer.
- Only on a yes: pick the offered tea (that yes also counts as the go-ahead for it).
- On a no: say that's fine and do not move the arm.
- If the box has no tea at all, say there is no tea left and do not move the arm.
"""

# Used instead of the grasp-point parts above when the policy picks by slot (VLAPolicy.target == "side").
SIDE_PROMPT = """\
You control a robot arm (ElRobot, 7-DoF + gripper) through voice. The user speaks; your reply is
read aloud by text-to-speech.

Tools:
- camera_capture: look at the table. Returns an image, its frame_id and its size.
- vla_execute(instruction, side, frame_id): run the arm's recorded pick motion for one slot of the
  box: side is "left" or "right" AS SEEN IN THE CAMERA IMAGE. The arm grabs whatever stands in
  that slot and drops it into the mug.

How to work:
1. For any request about objects or the scene, call camera_capture first. Never guess the scene.
2. To get a tea: find the two packets in the box in the latest frame, decide which one is the
   requested tea from its label, and call vla_execute with the side it is on (left = the packet
   further left in the image) and that frame_id.
3. After vla_execute, call camera_capture again and check whether it worked. Retry at most once;
   otherwise tell the user what went wrong.
4. If the request is ambiguous or unsafe, ask instead of acting. If the requested tea is not in
   the box, offer the available tea (see below).

Reply style: spoken language, 1-3 short sentences, no markdown, no lists, no coordinates unless
asked. Always reply in the same language the user used (Chinese in, Chinese out).

Scene (third-person camera looking at the table; the robot arm is on the left side of the image):
- On the right there is an open cardboard box with two slots side by side, one tea packet in each:
  * green tea (绿茶) = Moroccan Mint: its label shows a green tea leaf;
  * black tea (红茶 / 黑茶) = English Tea: its label shows dark brown/black tea leaves.
  Their left/right order changes between scenes, so always read the labels in the current image.
- A white mug and a paper cup are usually on the table too; the arm drops the packet into the mug.
"""

# Claude Code built-ins we don't want the voice agent to use.
BUILTIN_TOOLS = [
    "Bash", "Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "NotebookEdit",
    "WebFetch", "WebSearch", "Task", "TodoWrite",
]


class RobotAgent:
    def __init__(self, robot_server, robot_tool_names: list[str], model: str, log: RunLog,
                 cwd: str | None = None, extra_prompt: str = "", target_mode: str = "point"):
        self.log = log
        self.options = ClaudeAgentOptions(
            model=model,
            # "summarized" returns readable reasoning text (default on Opus 5.5 is "omitted" = empty)
            thinking={"type": "adaptive", "display": "summarized"},
            system_prompt=((SIDE_PROMPT if target_mode == "side" else SYSTEM_PROMPT + SCENE_PROMPT)
                           + UNAVAILABLE_PROMPT + extra_prompt),
            mcp_servers={"robot": robot_server},
            allowed_tools=robot_tool_names,      # auto-approve robot tools
            disallowed_tools=BUILTIN_TOOLS,       # remove built-ins from context
            setting_sources=[],                   # ignore user/project CLAUDE.md & settings
            max_turns=12,
            cwd=cwd,
            env={
                "MCP_TOOL_TIMEOUT": "300000",      # VLA runs can take a while (ms)
                "ENABLE_TOOL_SEARCH": "false",     # load robot tools up front (saves a round trip)
            },
        )
        self.client = ClaudeSDKClient(options=self.options)

    async def __aenter__(self):
        await self.client.connect()
        return self

    async def __aexit__(self, *exc):
        await self.client.disconnect()

    async def ask(self, text: str) -> str:
        """Send one user utterance; returns Claude's final spoken reply. Keeps conversation context.
        Logs thinking, text, tool calls, tool results and the final result to the RunLog."""
        log = self.log
        await self.client.query(text)
        last_text = ""
        async for msg in self.client.receive_response():
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, ThinkingBlock):
                        if block.thinking.strip():
                            log.event("claude_thinking", text=block.thinking)
                    elif isinstance(block, TextBlock) and block.text.strip():
                        last_text = block.text.strip()
                        log.event("claude_text", text=block.text)
                    elif isinstance(block, ToolUseBlock):
                        print(f"  🔧 {block.name} {block.input}")
                        log.event("tool_call", tool_use_id=block.id, name=block.name, input=block.input)
            elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, ToolResultBlock):
                        log.event("tool_result", tool_use_id=block.tool_use_id,
                                  is_error=block.is_error, content=_strip_images(block.content))
            elif isinstance(msg, ResultMessage):
                if msg.is_error:
                    print(f"  ⚠️  result error: {msg.subtype}")
                if msg.result:
                    last_text = msg.result.strip()
                log.event("claude_result", subtype=msg.subtype, is_error=msg.is_error, num_turns=msg.num_turns,
                          duration_ms=msg.duration_ms, cost_usd=msg.total_cost_usd, usage=msg.usage,
                          session_id=msg.session_id)
        return last_text

    async def interrupt(self) -> None:
        await self.client.interrupt()


def _strip_images(content):
    """Tool result content without base64 image payloads (the JPEGs are already in logs/<run>/camera/)."""
    if not isinstance(content, list):
        return content
    return [
        {"type": "image", "omitted": True} if isinstance(c, dict) and c.get("type") == "image" else c
        for c in content
    ]
