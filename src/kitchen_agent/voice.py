"""Speech out (say) and yes/no confirmation in.

say(): prints, and if ELEVENLABS_API_KEY is set, speaks through ElevenLabs (played with ffplay).
Confirmers: keyboard now; a gesture confirmer (thumbs up / open palm) plugs in with the same interface.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile

log = logging.getLogger("kitchen_agent.voice")


class Speaker:
    def __init__(self, tts: bool = True):
        self.client = None
        if tts and os.environ.get("ELEVENLABS_API_KEY"):
            try:
                from elevenlabs.client import ElevenLabs
                self.client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])
            except ImportError:
                log.warning("elevenlabs not installed; text only (uv sync --extra voice)")
        self.voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
        self.model_id = os.environ.get("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")
        self.player = shutil.which("ffplay")

    def say(self, text: str) -> dict:
        print(f"\n  🔊 ROBOT: {text}\n", flush=True)
        if not self.client:
            return {"ok": True, "spoken": False}
        try:
            audio = self.client.text_to_speech.convert(
                voice_id=self.voice_id, model_id=self.model_id, text=text, output_format="mp3_44100_128")
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                for chunk in audio:
                    f.write(chunk)
            if self.player:
                subprocess.run([self.player, "-nodisp", "-autoexit", "-loglevel", "quiet", f.name], check=False)
            return {"ok": True, "spoken": True}
        except Exception as e:  # never let TTS problems stop the robot loop
            log.warning("TTS failed: %s", e)
            return {"ok": True, "spoken": False, "tts_error": str(e)[:200]}


class KeyboardConfirmer:
    def confirm(self, question: str) -> bool:
        while True:
            ans = input("  👤 confirm? [y = 👍 / n = ✋] > ").strip().lower()
            if ans in ("y", "yes"):
                return True
            if ans in ("n", "no"):
                return False


class AutoConfirmer:
    def __init__(self, answer: bool = True):
        self.answer = answer
        self.asked: list[str] = []

    def confirm(self, question: str) -> bool:
        self.asked.append(question)
        print(f"  👤 (auto-{'yes' if self.answer else 'no'})")
        return self.answer
