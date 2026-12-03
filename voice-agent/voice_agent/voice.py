"""ElevenLabs speech-to-text (Scribe) and text-to-speech, with push-to-talk recording."""

from __future__ import annotations

import io
import wave

import numpy as np
import sounddevice as sd
from elevenlabs.client import ElevenLabs

MIC_RATE = 16_000
TTS_RATE = 22_050  # must match output_format below


class Voice:
    def __init__(
        self,
        api_key: str,
        voice_id: str,
        stt_model: str = "scribe_v1",
        tts_model: str = "eleven_flash_v2_5",
        language: str | None = None,
    ) -> None:
        self.client = ElevenLabs(api_key=api_key)
        self.voice_id = voice_id
        self.stt_model = stt_model
        self.tts_model = tts_model
        self.language = language or None

    # ---- input -----------------------------------------------------------
    def record(self) -> bytes:
        """Push-to-talk: Enter to start, Enter to stop. Returns WAV bytes."""
        input("\n🎤 按 Enter 开始说话…")
        chunks: list[np.ndarray] = []
        with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                            callback=lambda d, *_: chunks.append(d.copy())):
            input("   录音中… 再按 Enter 结束")
        audio = np.concatenate(chunks) if chunks else np.zeros((0, 1), dtype=np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(MIC_RATE)
            w.writeframes(audio.tobytes())
        return buf.getvalue()

    def transcribe(self, wav: bytes) -> str:
        kwargs = {"language_code": self.language} if self.language else {}
        res = self.client.speech_to_text.convert(
            file=("speech.wav", wav, "audio/wav"), model_id=self.stt_model, **kwargs
        )
        return (res.text or "").strip()

    # ---- output ----------------------------------------------------------
    def synthesize(self, text: str) -> bytes:
        """Text -> raw 16-bit mono PCM at TTS_RATE."""
        stream = self.client.text_to_speech.convert(
            text=text, voice_id=self.voice_id, model_id=self.tts_model, output_format=f"pcm_{TTS_RATE}"
        )
        return b"".join(stream)

    @staticmethod
    def play(pcm: bytes) -> None:
        sd.play(np.frombuffer(pcm, dtype=np.int16), TTS_RATE)
        sd.wait()


def pcm_to_wav(pcm: bytes, rate: int = TTS_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()
