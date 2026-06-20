from __future__ import annotations

import asyncio
import io
from pathlib import Path

import edge_tts
from loguru import logger

from src.core.config import TTSConfig


class EdgeTTS:
    def __init__(self, config: TTSConfig):
        self.config = config
        self.cache_dir = Path("./data/audio_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    async def synthesize(self, text: str, output_path: str | None = None) -> str:
        if not output_path:
            output_path = str(self.cache_dir / f"tts_{hash(text) & 0xFFFFFFFF:08x}.mp3")

        communicate = edge_tts.Communicate(
            text=text,
            voice=self.config.voice,
            rate=self.config.rate,
            volume=self.config.volume,
        )
        await communicate.save(output_path)
        logger.debug(f"TTS saved: {output_path}")
        return output_path

    async def synthesize_to_bytes(self, text: str) -> bytes:
        communicate = edge_tts.Communicate(
            text=text,
            voice=self.config.voice,
            rate=self.config.rate,
            volume=self.config.volume,
        )
        buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buffer.write(chunk["data"])
        return buffer.getvalue()

    async def stream_synthesize(self, text: str):
        communicate = edge_tts.Communicate(
            text=text,
            voice=self.config.voice,
            rate=self.config.rate,
            volume=self.config.volume,
        )
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                yield chunk["data"]
