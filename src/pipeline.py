from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.core.config import AppConfig, PersonalityConfig
from src.core.event_bus import EventBus
from src.llm.client import LLMClient, EmotionResult
from src.tts.edge_tts import EdgeTTS


def _create_llm(config: AppConfig, personality: PersonalityConfig):
    if config.llm.provider == "mimo":
        from src.llm.mimo_client import MimoLLMClient
        return MimoLLMClient(config=config.llm, personality=personality)
    return LLMClient(config=config.llm, personality=personality)


def _create_tts(config: AppConfig):
    provider = config.tts.provider
    if provider.startswith("mimo_"):
        from src.tts.mimo_tts import MimoTTS
        return MimoTTS(config=config.tts)
    return EdgeTTS(config=config.tts)


@dataclass
class Pipeline:
    app_config: AppConfig
    personality: PersonalityConfig
    event_bus: EventBus
    llm: Any = field(init=False)
    tts: Any = field(init=False)
    _user_cooldowns: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _processing_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self) -> None:
        self.llm = _create_llm(self.app_config, self.personality)
        self.tts = _create_tts(self.app_config)

    async def start(self) -> None:
        self.event_bus.on("danmaku", self._handle_danmaku)
        self.event_bus.on("gift", self._handle_gift)
        self.event_bus.on("enter_room", self._handle_enter_room)
        logger.info("Pipeline started")

    def _is_filtered(self, text: str, username: str) -> bool:
        mf = self.app_config.chat.message_filter
        if len(text) > mf.max_length:
            return True
        if any(word in text for word in mf.banned_words):
            return True
        return False

    async def _handle_danmaku(self, data: dict) -> None:
        username = data.get("user", "anonymous")
        text = data.get("text", "")

        if self._is_filtered(text, username):
            return

        logger.info(f"[弹幕] {username}: {text}")

        async with self._processing_lock:
            emotion_result = await self.llm.chat(text, username)
            await self._speak(emotion_result)

            self.event_bus._queue.put_nowait(("emotion", {
                "emotion": emotion_result.emotion,
                "text": emotion_result.text,
            }))

    async def _handle_gift(self, data: dict) -> None:
        username = data.get("user", "")
        gift_name = data.get("gift_name", "")
        count = data.get("gift_count", 1)
        logger.info(f"[礼物] {username} 送出 {gift_name} x{count}")

        thank_text = f"谢谢{username}送的{gift_name}！好开心~"
        result = EmotionResult(text=thank_text, emotion="happy")
        async with self._processing_lock:
            await self._speak(result)

    async def _handle_enter_room(self, data: dict) -> None:
        username = data.get("user", "")
        logger.info(f"[进入] {username} 进入直播间")

        welcome_text = f"欢迎{username}来到直播间~"
        result = EmotionResult(text=welcome_text, emotion="happy")
        async with self._processing_lock:
            await self._speak(result)

    async def _speak(self, result: EmotionResult) -> None:
        try:
            provider = self.app_config.tts.provider
            if provider.startswith("mimo_"):
                audio_path = await self.tts.async_synthesize(result.text, emotion=result.emotion)
            else:
                audio_path = await self.tts.synthesize(result.text)
            logger.info(f"[TTS] {audio_path}")
            await self.event_bus.emit("audio_ready", {
                "path": audio_path,
                "text": result.text,
                "emotion": result.emotion,
            })
        except Exception as e:
            logger.error(f"TTS error: {e}")

    async def stop(self) -> None:
        logger.info("Pipeline stopped")
