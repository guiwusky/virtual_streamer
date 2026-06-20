from __future__ import annotations

import re
from dataclasses import dataclass, field

import anthropic
from loguru import logger

from src.core.config import LLMConfig, PersonalityConfig


@dataclass
class EmotionResult:
    text: str
    emotion: str = "happy"


@dataclass
class LLMClient:
    config: LLMConfig
    personality: PersonalityConfig
    _client: anthropic.AsyncAnthropic = field(init=False)
    _history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._client = anthropic.AsyncAnthropic()
        self._system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        p = self.personality
        traits = "、".join(p.personality.get("traits", []))
        style = "、".join(p.personality.get("speaking_style", []))
        background = p.personality.get("background", "")
        return p.system_prompt.format(
            name=p.name,
            age=p.age,
            traits=traits,
            speaking_style=style,
            background=background,
        )

    def _parse_emotion(self, text: str) -> EmotionResult:
        match = re.match(r"\[emotion:(\w+)\]\s*", text)
        if match:
            emotion = match.group(1)
            clean_text = text[match.end():]
            return EmotionResult(text=clean_text, emotion=emotion)
        return EmotionResult(text=text)

    async def chat(self, user_message: str, username: str = "观众") -> EmotionResult:
        self._history.append({"role": "user", "content": f"{username}: {user_message}"})

        max_turns = self.personality.personality.get("max_history_turns", 15)
        if len(self._history) > max_turns * 2:
            self._history = self._history[-max_turns * 2:]

        try:
            response = await self._client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                system=self._system_prompt,
                messages=self._history,
            )
            reply = response.content[0].text
        except Exception as e:
            logger.error(f"LLM error: {e}")
            return EmotionResult(text="呜呜，小夜脑子短路了...", emotion="sad")

        self._history.append({"role": "assistant", "content": reply})
        result = self._parse_emotion(reply)
        logger.info(f"[{result.emotion}] {result.text}")
        return result

    async def stream_chat(self, user_message: str, username: str = "观众"):
        self._history.append({"role": "user", "content": f"{username}: {user_message}"})

        max_turns = self.personality.personality.get("max_history_turns", 15)
        if len(self._history) > max_turns * 2:
            self._history = self._history[-max_turns * 2:]

        full_text = ""
        try:
            async with self._client.messages.stream(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                system=self._system_prompt,
                messages=self._history,
            ) as stream:
                async for text in stream.text_stream:
                    full_text += text
                    yield text
        except Exception as e:
            logger.error(f"LLM stream error: {e}")
            yield "呜呜，小夜脑子短路了..."
            return

        self._history.append({"role": "assistant", "content": full_text})

    def clear_history(self) -> None:
        self._history.clear()
        logger.info("Chat history cleared")
