"""ElevenLabs speech-to-text and text-to-speech for the web app. Both are optional:
without ELEVENLABS_API_KEY the page falls back to typed input and the browser's own voice."""

from __future__ import annotations

import io
import logging
import os

log = logging.getLogger("kitchen_agent.speech")


class ElevenSpeech:
    def __init__(self):
        self.client = None
        key = os.environ.get("ELEVENLABS_API_KEY")
        if key:
            try:
                from elevenlabs.client import ElevenLabs
                self.client = ElevenLabs(api_key=key)
            except ImportError:
                log.warning("elevenlabs not installed (uv sync --extra voice)")
        self.voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
        self.tts_model = os.environ.get("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")
        self.stt_model = os.environ.get("ELEVENLABS_STT_MODEL", "scribe_v1")
        self.stt_language = os.environ.get("STT_LANGUAGE") or None   # e.g. "en"; None = auto-detect

    @property
    def available(self) -> bool:
        return self.client is not None

    def tts(self, text: str) -> bytes | None:
        if not self.client:
            return None
        try:
            audio = self.client.text_to_speech.convert(
                voice_id=self.voice_id, model_id=self.tts_model, text=text, output_format="mp3_44100_128")
            return b"".join(audio)
        except Exception as e:
            log.warning("TTS failed: %s", e)
            return None

    def stt(self, data: bytes, filename: str = "speech.webm") -> str:
        if not self.client:
            raise RuntimeError("speech-to-text needs ELEVENLABS_API_KEY in .env")
        f = io.BytesIO(data)
        f.name = filename
        kwargs = {"model_id": self.stt_model, "file": f, "tag_audio_events": False}
        if self.stt_language:
            kwargs["language_code"] = self.stt_language
        res = self.client.speech_to_text.convert(**kwargs)
        return (getattr(res, "text", "") or "").strip()
