"""Entry point: voice in -> Claude (camera + VLA tools) -> voice out.

    uv run voice-agent            # voice mode (ElevenLabs)
    uv run voice-agent --text     # type instead of speak, print instead of TTS
"""

from __future__ import annotations

import argparse
import asyncio
import os

from dotenv import load_dotenv

from .agent import RobotAgent
from .camera import Camera
from .tools import build_robot_server
from .vla_policy import load_policy

EXIT_WORDS = {"exit", "quit", "退出", "结束", "再见"}


async def run(args: argparse.Namespace) -> None:
    camera = Camera(index=args.camera, max_width=int(os.getenv("CAMERA_MAX_WIDTH", "1024")))
    policy = load_policy(os.getenv("VLA_POLICY"))
    policy.load()
    print(f"VLA policy: {type(policy).__name__}")

    voice = None
    if not args.text:
        from .voice import Voice

        voice = Voice(
            api_key=os.environ["ELEVENLABS_API_KEY"],
            voice_id=os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb"),
            stt_model=os.getenv("ELEVENLABS_STT_MODEL", "scribe_v1"),
            tts_model=os.getenv("ELEVENLABS_TTS_MODEL", "eleven_flash_v2_5"),
            language=os.getenv("ELEVENLABS_LANGUAGE"),
        )

    server, tool_names = build_robot_server(camera, policy, float(os.getenv("VLA_MAX_DURATION_S", "60")))
    model = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")

    try:
        async with RobotAgent(server, tool_names, model=model) as agent:
            print(f"Ready (model={model}). Say/type 'exit' to quit. Ctrl+C stops the robot.")
            while True:
                if voice:
                    user = await asyncio.to_thread(voice.listen)
                else:
                    user = (await asyncio.to_thread(input, "\nyou> ")).strip()
                if not user:
                    continue
                print(f"👤 {user}")
                if user.lower().strip(" .!。！") in EXIT_WORDS:
                    break
                reply = await agent.ask(user)
                print(f"🤖 {reply}")
                if voice:
                    await asyncio.to_thread(voice.speak, reply)
    finally:  # also runs on Ctrl+C (asyncio cancels this task): stop the policy loop first
        policy.stop()
        policy.shutdown()
        camera.close()


def cli() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--text", action="store_true", help="keyboard in / print out, no ElevenLabs")
    p.add_argument("--camera", type=int, default=int(os.getenv("CAMERA_INDEX", "0")))
    try:
        asyncio.run(run(p.parse_args()))
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    cli()
