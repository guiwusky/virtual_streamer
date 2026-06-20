from __future__ import annotations

import re
from dataclasses import dataclass, field

from loguru import logger

from src.core.config import LLMConfig, PersonalityConfig
from src.llm.client import EmotionResult

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


@dataclass
class MimoLLMClient:
    config: LLMConfig
    personality: PersonalityConfig
    _client: OpenAI = field(init=False)
    _history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if OpenAI is None:
            raise ImportError("openai package required: pip install openai")
        api_key = self.config.mimo_api_key or __import__("os").environ.get("MIMO_API_KEY", "")
        self._client = OpenAI(api_key=api_key, base_url=self.config.mimo_base_url)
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
        import asyncio
        return await asyncio.to_thread(self._sync_chat, user_message, username)

    def _sync_chat(self, user_message: str, username: str) -> EmotionResult:
        self._history.append({"role": "user", "content": f"{username}: {user_message}"})

        max_turns = self.personality.personality.get("max_history_turns", 15)
        if len(self._history) > max_turns * 2:
            self._history = self._history[-max_turns * 2:]

        messages = [{"role": "system", "content": self._system_prompt}] + self._history

        try:
            response = self._client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                max_completion_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                stream=False,
            )
            reply = response.choices[0].message.content
        except Exception as e:
            logger.error(f"MiMo LLM error: {e}")
            return EmotionResult(text="呜呜，小夜脑子短路了...", emotion="sad")

        self._history.append({"role": "assistant", "content": reply})
        result = self._parse_emotion(reply)
        logger.info(f"[{result.emotion}] {result.text}")
        return result

    def clear_history(self) -> None:
        self._history.clear()
        logger.info("Chat history cleared")
