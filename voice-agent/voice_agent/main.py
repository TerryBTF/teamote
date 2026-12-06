"""Entry point: voice in -> Claude (camera + VLA tools) -> voice out.

    uv run voice-agent            # voice mode (ElevenLabs)
    uv run voice-agent --text     # type instead of speak, print instead of TTS

Every run writes a trace to logs/<timestamp>/ (see trace.py).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time

from dotenv import load_dotenv

from .agent import RobotAgent
from .camera import Camera, DatasetCamera, StationCamera
from .tools import build_robot_server
from .trace import RunLog
from .vla_policy import load_policy

EXIT_WORDS = {"exit", "quit", "退出", "结束", "再见"}


def listen_logged(voice, log: RunLog) -> str:
    wav = voice.record()
    audio = log.save_bytes(wav, "audio", f"t{log.turn:03d}_user.wav")
    log.event("user_audio", audio=audio, bytes=len(wav))
    t0 = time.time()
    text = voice.transcribe(wav)
    log.event("stt", text=text, model=voice.stt_model, latency_s=round(time.time() - t0, 2), audio=audio)
    return text


def speak_logged(voice, log: RunLog, text: str) -> None:
    from .voice import pcm_to_wav

    if not text.strip():
        return
    t0 = time.time()
    pcm = voice.synthesize(text)
    audio = log.save_bytes(pcm_to_wav(pcm), "audio", f"t{log.turn:03d}_reply.wav")
    log.event("tts", text=text, model=voice.tts_model, voice_id=voice.voice_id,
              latency_s=round(time.time() - t0, 2), audio=audio)
    voice.play(pcm)


async def run(args: argparse.Namespace) -> None:
    log = RunLog(args.log_dir)
    print(f"📁 trace: {log.dir}")

    if args.camera_source == "station":
        camera = StationCamera.from_env()
        print(f"Camera: Station {camera.server}, views {camera.views}")
    elif args.camera_source == "dataset":
        camera = DatasetCamera(
            repo_id=os.getenv("DATASET_REPO", "FN8211/Hackthon-OOD"),
            image_key=os.getenv("DATASET_IMAGE_KEY", "observation.images.third_person"),
            display_size=int(os.getenv("DATASET_DISPLAY_SIZE", "672")),
            frame_mode=os.getenv("DATASET_FRAME_MODE", "random"),
        )
        print(f"Camera: {camera.frame_mode} frames from {camera.repo_id} [{camera.image_key}]")
    else:
        camera = Camera(index=args.camera, max_width=int(os.getenv("CAMERA_MAX_WIDTH", "1024")))
        print(f"Camera: webcam {args.camera}")
    policy = load_policy(os.getenv("VLA_POLICY"))
    policy.load()
    model = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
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

    log.event("run_start", model=model, policy=type(policy).__name__, camera_source=args.camera_source,
              camera_index=args.camera,
              mode="text" if args.text else "voice")

    server, tool_names = build_robot_server(camera, policy, log, float(os.getenv("VLA_MAX_DURATION_S", "60")))

    try:
        async with RobotAgent(server, tool_names, model=model, log=log,
                              target_mode=getattr(policy, "target", "point")) as agent:
            print(f"Ready (model={model}). Say/type 'exit' to quit. Ctrl+C stops the robot.")
            while True:
                log.new_turn()
                if hasattr(camera, "new_scene"):
                    camera.new_scene()  # dataset mode: one random scene per user turn
                if voice:
                    user = await asyncio.to_thread(listen_logged, voice, log)
                else:
                    user = (await asyncio.to_thread(input, "\nyou> ")).strip()
                if not user:
                    continue
                print(f"👤 {user}")
                log.event("user_text", text=user, source="voice" if voice else "keyboard")
                if user.lower().strip(" .!。！") in EXIT_WORDS:
                    break
                reply = await agent.ask(user)
                print(f"🤖 {reply}")
                if voice:
                    await asyncio.to_thread(speak_logged, voice, log, reply)
    except Exception as e:
        log.event("error", source="main", error=f"{type(e).__name__}: {e}")
        raise
    finally:  # also runs on Ctrl+C (asyncio cancels this task): stop the policy loop first
        policy.stop()
        policy.shutdown()
        camera.close()
        log.close()
        print(f"📁 trace saved: {log.dir}")


def cli() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--text", action="store_true", help="keyboard in / print out, no ElevenLabs")
    p.add_argument("--camera-source", choices=["station", "dataset", "webcam"],
                   default=os.getenv("CAMERA_SOURCE", "dataset"),
                   help="station = robot cameras via NormaCore Station; dataset = random frame from DATASET_REPO; "
                        "webcam = local camera")
    p.add_argument("--camera", type=int, default=int(os.getenv("CAMERA_INDEX", "0")))
    p.add_argument("--log-dir", default=os.getenv("TRACE_DIR", "logs"), help="root folder for run traces")
    try:
        asyncio.run(run(p.parse_args()))
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    cli()
