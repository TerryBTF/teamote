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

# Claude Code built-ins we don't want the voice agent to use.
BUILTIN_TOOLS = [
    "Bash", "Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "NotebookEdit",
    "WebFetch", "WebSearch", "Task", "TodoWrite",
]


class RobotAgent:
    def __init__(self, robot_server, robot_tool_names: list[str], model: str, log: RunLog,
                 cwd: str | None = None, extra_prompt: str = ""):
        self.log = log
        self.options = ClaudeAgentOptions(
            model=model,
            # "summarized" returns readable reasoning text (default on Opus 5.5 is "omitted" = empty)
            thinking={"type": "adaptive", "display": "summarized"},
            system_prompt=SYSTEM_PROMPT + SCENE_PROMPT + extra_prompt,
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
