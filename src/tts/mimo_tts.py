from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from loguru import logger

from src.core.config import TTSConfig

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


@dataclass
class MimoTTS:
    config: TTSConfig
    _client: OpenAI = field(init=False)
    _voice_base64: str = field(default="", init=False)
    _cache_dir: Path = field(default_factory=lambda: Path("./data/audio_cache"))

    def __post_init__(self) -> None:
        if OpenAI is None:
            raise ImportError("openai package required: pip install openai")

        api_key = self.config.mimo_api_key
        base_url = self.config.mimo_base_url

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        if self.config.voice_ref_audio and Path(self.config.voice_ref_audio).exists():
            self._load_voice_ref(self.config.voice_ref_audio)

    def _load_voice_ref(self, audio_path: str) -> None:
        path = Path(audio_path)
        with open(path, "rb") as f:
            audio_bytes = f.read()
        self._voice_base64 = base64.b64encode(audio_bytes).decode("utf-8")
        mime = "audio/wav" if path.suffix.lower() == ".wav" else "audio/mpeg"
        self._voice_base64 = f"data:{mime};base64,{self._voice_base64}"
        logger.info(f"Voice reference loaded: {audio_path} ({len(audio_bytes)} bytes)")

    def set_voice_ref(self, audio_path: str) -> None:
        self._load_voice_ref(audio_path)

    def _get_model(self) -> str:
        return self.config.mimo_model

    def _get_voice(self) -> str | dict:
        if self._voice_base64:
            return self._voice_base64
        return self.config.mimo_voice

    def _build_style_instruction(self, emotion: str = "") -> str:
        style_map = {
            "happy": "用开心活泼的语气，语调上扬，充满活力",
            "sad": "用略带忧伤的语气，语调低沉，声音轻柔",
            "shy": "用害羞撒娇的语气，声音轻柔，有点结巴",
            "surprised": "用惊讶的语气，语调突然上扬",
            "angry": "用略带生气的语气，但不要太凶",
            "thinking": "用思考的语气，语速稍慢，有停顿",
        }
        return style_map.get(emotion, "用温柔亲切的语气，像女朋友在聊天")

    def synthesize(self, text: str, emotion: str = "", output_path: str | None = None) -> str:
        if not output_path:
            output_path = str(self._cache_dir / f"mimo_{hash(text) & 0xFFFFFFFF:08x}.wav")

        model = self._get_model()
        voice = self._get_voice()
        style = self._build_style_instruction(emotion)

        messages = []
        if model == "mimo-v2.5-tts-voiceclone":
            messages.append({"role": "user", "content": style})
        elif model == "mimo-v2.5-tts-voicedesign":
            messages.append({"role": "user", "content": self.config.mimo_voice_design})
        else:
            messages.append({"role": "user", "content": style})

        messages.append({"role": "assistant", "content": text})

        try:
            completion = self._client.chat.completions.create(
                model=model,
                messages=messages,
                audio={"format": "wav", "voice": voice},
                stream=False,
            )
            message = completion.choices[0].message
            audio_bytes = base64.b64decode(message.audio.data)
            with open(output_path, "wb") as f:
                f.write(audio_bytes)
            logger.info(f"MiMo TTS saved: {output_path} ({len(audio_bytes)} bytes)")
            return output_path
        except Exception as e:
            logger.error(f"MiMo TTS error: {e}")
            raise

    async def async_synthesize(self, text: str, emotion: str = "", output_path: str | None = None) -> str:
        import asyncio
        return await asyncio.to_thread(self.synthesize, text, emotion, output_path)

    def stream_synthesize(self, text: str, emotion: str = ""):
        model = self._get_model()
        voice = self._get_voice()
        style = self._build_style_instruction(emotion)

        messages = []
        if model == "mimo-v2.5-tts-voiceclone":
            messages.append({"role": "user", "content": style})
        elif model == "mimo-v2.5-tts-voicedesign":
            messages.append({"role": "user", "content": self.config.mimo_voice_design})
        else:
            messages.append({"role": "user", "content": style})

        messages.append({"role": "assistant", "content": text})

        completion = self._client.chat.completions.create(
            model=model,
            messages=messages,
            audio={"format": "pcm16", "voice": voice},
            stream=True,
        )

        collected = np.array([], dtype=np.float32)
        for chunk in completion:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            audio = getattr(delta, "audio", None)
            if audio is not None and isinstance(audio, dict):
                pcm_bytes = base64.b64decode(audio["data"])
                np_pcm = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                collected = np.concatenate((collected, np_pcm))
                yield pcm_bytes

    def save_stream_to_file(self, text: str, emotion: str = "", output_path: str | None = None) -> str:
        if not output_path:
            output_path = str(self._cache_dir / f"mimo_{hash(text) & 0xFFFFFFFF:08x}.wav")

        collected = np.array([], dtype=np.float32)
        for pcm_bytes in self.stream_synthesize(text, emotion):
            np_pcm = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            collected = np.concatenate((collected, np_pcm))

        try:
            import soundfile as sf
            sf.write(output_path, collected, samplerate=24000)
        except ImportError:
            import wave
            with wave.open(output_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                int16_data = (collected * 32768).astype(np.int16)
                wf.writeframes(int16_data.tobytes())

        logger.info(f"MiMo TTS stream saved: {output_path}")
        return output_path
