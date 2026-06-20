from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path

from src.core.event_bus import EventBus
from src.core.config import AppConfig, PersonalityConfig, TTSConfig
from src.llm.client import LLMClient, EmotionResult
from src.pipeline import Pipeline


def make_personality() -> PersonalityConfig:
    return PersonalityConfig(
        name="小夜",
        age=18,
        persona_type="ai_girlfriend",
        personality={
            "traits": ["温柔体贴", "活泼可爱"],
            "speaking_style": ["口语化"],
            "background": "虚拟世界的可爱女孩子",
        },
        emotion_expression_map={
            "happy": {"tags": ["开心"], "expression": "happy"},
            "shy": {"tags": ["害羞"], "expression": "shy"},
        },
        system_prompt="你是{name}，一个{age}岁的虚拟主播。",
    )


class TestEventBus:
    @pytest.mark.asyncio
    async def test_emit_and_handler(self):
        bus = EventBus()
        received = []

        async def handler(data):
            received.append(data)

        bus.on("test", handler)
        task = asyncio.create_task(bus.start())

        await bus.emit("test", {"msg": "hello"})
        await asyncio.sleep(0.1)
        await bus.stop()
        await asyncio.sleep(0.1)

        assert len(received) == 1
        assert received[0]["msg"] == "hello"
        task.cancel()

    @pytest.mark.asyncio
    async def test_multiple_handlers(self):
        bus = EventBus()
        results = []

        async def handler_a(data):
            results.append(f"a:{data}")

        async def handler_b(data):
            results.append(f"b:{data}")

        bus.on("test", handler_a)
        bus.on("test", handler_b)
        task = asyncio.create_task(bus.start())

        await bus.emit("test", "msg")
        await asyncio.sleep(0.1)
        await bus.stop()
        await asyncio.sleep(0.1)

        assert "a:msg" in results
        assert "b:msg" in results
        task.cancel()

    @pytest.mark.asyncio
    async def test_no_handler(self):
        bus = EventBus()
        task = asyncio.create_task(bus.start())

        await bus.emit("unknown_event", "data")
        await asyncio.sleep(0.1)
        await bus.stop()
        task.cancel()


class TestLLMClient:
    def test_parse_emotion_with_tag(self):
        config = AppConfig().llm
        client = LLMClient(config=config, personality=make_personality())
        result = client._parse_emotion("[emotion:happy] 哈哈，太有意思了！")
        assert result.emotion == "happy"
        assert result.text == "哈哈，太有意思了！"

    def test_parse_emotion_without_tag(self):
        config = AppConfig().llm
        client = LLMClient(config=config, personality=make_personality())
        result = client._parse_emotion("普通回复没有情感标签")
        assert result.emotion == "happy"
        assert result.text == "普通回复没有情感标签"

    def test_parse_emotion_shy(self):
        config = AppConfig().llm
        client = LLMClient(config=config, personality=make_personality())
        result = client._parse_emotion("[emotion:shy] 才、才没有呢！")
        assert result.emotion == "shy"
        assert result.text == "才、才没有呢！"

    @pytest.mark.asyncio
    async def test_chat_mock(self):
        config = AppConfig().llm
        client = LLMClient(config=config, personality=make_personality())

        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="[emotion:happy] 你好呀~")]

        with patch.object(client._client.messages, "create", new_callable=AsyncMock, return_value=mock_response):
            result = await client.chat("你好", "测试用户")
            assert result.emotion == "happy"
            assert "你好呀" in result.text

    @pytest.mark.asyncio
    async def test_chat_error_handling(self):
        config = AppConfig().llm
        client = LLMClient(config=config, personality=make_personality())

        with patch.object(client._client.messages, "create", new_callable=AsyncMock, side_effect=Exception("API Error")):
            result = await client.chat("你好", "测试用户")
            assert result.emotion == "sad"
            assert "短路" in result.text


class TestPipeline:
    @pytest.mark.asyncio
    async def test_handle_danmaku(self):
        app_config = AppConfig()
        personality = make_personality()
        bus = EventBus()
        pipeline = Pipeline(app_config=app_config, personality=personality, event_bus=bus)

        mock_result = EmotionResult(text="你好呀~", emotion="happy")
        pipeline.llm.chat = AsyncMock(return_value=mock_result)
        pipeline.tts.synthesize = AsyncMock(return_value="/tmp/test.mp3")

        await pipeline.start()

        await pipeline._handle_danmaku({
            "user": "测试用户",
            "text": "小夜你好可爱",
        })

        pipeline.llm.chat.assert_called_once_with("小夜你好可爱", "测试用户")
        pipeline.tts.synthesize.assert_called_once()
        await pipeline.stop()

    @pytest.mark.asyncio
    async def test_handle_gift(self):
        app_config = AppConfig()
        personality = make_personality()
        bus = EventBus()
        pipeline = Pipeline(app_config=app_config, personality=personality, event_bus=bus)

        pipeline.tts.synthesize = AsyncMock(return_value="/tmp/thanks.mp3")
        await pipeline.start()

        await pipeline._handle_gift({
            "user": "大佬",
            "gift_name": "小电视",
            "gift_count": 1,
        })

        call_args = pipeline.tts.synthesize.call_args[0][0]
        assert "大佬" in call_args
        assert "小电视" in call_args
        await pipeline.stop()

    @pytest.mark.asyncio
    async def test_handle_enter_room(self):
        app_config = AppConfig()
        personality = make_personality()
        bus = EventBus()
        pipeline = Pipeline(app_config=app_config, personality=personality, event_bus=bus)

        pipeline.tts.synthesize = AsyncMock(return_value="/tmp/welcome.mp3")
        await pipeline.start()

        await pipeline._handle_enter_room({"user": "新观众"})

        call_args = pipeline.tts.synthesize.call_args[0][0]
        assert "新观众" in call_args
        await pipeline.stop()

    def test_filter_long_message(self):
        app_config = AppConfig()
        personality = make_personality()
        bus = EventBus()
        pipeline = Pipeline(app_config=app_config, personality=personality, event_bus=bus)

        long_text = "a" * 300
        assert pipeline._is_filtered(long_text, "user") is True

    def test_filter_banned_words(self):
        app_config = AppConfig()
        app_config.chat.message_filter.banned_words = ["广告", "代练"]
        personality = make_personality()
        bus = EventBus()
        pipeline = Pipeline(app_config=app_config, personality=personality, event_bus=bus)

        assert pipeline._is_filtered("这是广告内容", "user") is True
        assert pipeline._is_filtered("正常弹幕", "user") is False


class TestConfig:
    def test_load_default_config(self):
        from src.core.config import load_yaml
        config_path = Path("config/default.yaml")
        if config_path.exists():
            data = load_yaml(config_path)
            assert "llm" in data
            assert "tts" in data
            assert "chat" in data

    def test_load_personality(self):
        from src.core.config import load_yaml
        config_path = Path("config/personality.yaml")
        if config_path.exists():
            data = load_yaml(config_path)
            assert data["name"] == "小夜"
            assert "system_prompt" in data
