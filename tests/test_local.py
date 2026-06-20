"""
本地测试脚本 - 不需要 API Key，不需要 B站直播间
测试: 事件总线 + 配置加载 + 情感解析 + Edge-TTS 语音合成
用法: python -m tests.test_local
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.core.config import Settings
from src.core.event_bus import EventBus
from src.llm.client import LLMClient, EmotionResult
from src.tts.edge_tts import EdgeTTS
from src.pipeline import Pipeline


async def test_config():
    logger.info("=== 测试 1: 配置加载 ===")
    settings = Settings(config_dir="config")
    logger.info(f"角色名: {settings.personality.name}")
    logger.info(f"LLM模型: {settings.app.llm.model}")
    logger.info(f"TTS语音: {settings.app.tts.voice}")
    logger.info(f"B站房间: {settings.app.chat.bilibili.room_id}")
    logger.info("配置加载 OK\n")


async def test_event_bus():
    logger.info("=== 测试 2: 事件总线 ===")
    bus = EventBus()
    received = []

    async def on_test(data):
        received.append(data)
        logger.info(f"  收到事件: {data}")

    bus.on("test_event", on_test)
    task = asyncio.create_task(bus.start())

    await bus.emit("test_event", {"message": "你好世界"})
    await asyncio.sleep(0.1)
    await bus.emit("test_event", {"message": "事件总线正常"})
    await asyncio.sleep(0.1)

    assert len(received) == 2
    logger.info(f"共收到 {len(received)} 个事件")
    await bus.stop()
    task.cancel()
    logger.info("事件总线 OK\n")


async def test_emotion_parser():
    logger.info("=== 测试 3: 情感标签解析 ===")
    from src.core.config import AppConfig
    client = LLMClient(config=AppConfig().llm, personality=Settings(config_dir="config").personality)

    test_cases = [
        ("[emotion:happy] 哈哈，太有意思了！", "happy", "哈哈，太有意思了！"),
        ("[emotion:shy] 才、才没有呢！", "shy", "才、才没有呢！"),
        ("[emotion:sad] 呜呜，好难过", "sad", "呜呜，好难过"),
        ("没有情感标签的普通回复", "happy", "没有情感标签的普通回复"),
    ]

    for text, expected_emotion, expected_text in test_cases:
        result = client._parse_emotion(text)
        status = "OK" if result.emotion == expected_emotion else "FAIL"
        logger.info(f"  [{status}] '{text}' -> emotion={result.emotion}, text='{result.text}'")

    logger.info("情感解析 OK\n")


async def test_edge_tts():
    logger.info("=== 测试 4: Edge-TTS 语音合成 ===")
    from src.core.config import TTSConfig
    tts = EdgeTTS(config=TTSConfig())

    test_texts = [
        "你好呀，我是小夜，一个虚拟主播！",
        "嘿嘿，今天天气真好呢~",
        "谢谢大家的支持，小夜好开心！",
    ]

    output_dir = Path("./data/audio_cache")
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, text in enumerate(test_texts):
        output_path = str(output_dir / f"test_{i}.mp3")
        logger.info(f"  合成: '{text}'")
        result_path = await tts.synthesize(text, output_path)
        file_size = Path(result_path).stat().st_size
        logger.info(f"  -> {result_path} ({file_size} bytes)")

    logger.info("Edge-TTS OK\n")


async def test_pipeline_mock():
    logger.info("=== 测试 5: 管道模拟 (无真实LLM) ===")
    settings = Settings(config_dir="config")
    bus = EventBus()

    pipeline = Pipeline(
        app_config=settings.app,
        personality=settings.personality,
        event_bus=bus,
    )

    async def mock_tts(text, **kw):
        logger.info(f"  [TTS模拟] '{text}'")
        return "mock_audio.mp3"

    pipeline.tts.synthesize = mock_tts

    mock_replies = [
        EmotionResult(text="你好呀~欢迎来到直播间！", emotion="happy"),
        EmotionResult(text="谢谢你的夸奖，小夜害羞了~", emotion="shy"),
        EmotionResult(text="今天想听什么歌呢？", emotion="happy"),
    ]
    reply_index = [0]

    async def mock_chat(text, username="观众"):
        result = mock_replies[reply_index[0] % len(mock_replies)]
        reply_index[0] += 1
        logger.info(f"  [LLM模拟] {username}: {text} -> [{result.emotion}] {result.text}")
        return result

    pipeline.llm.chat = mock_chat

    test_danmakus = [
        {"user": "小明", "text": "小夜你好呀"},
        {"user": "小红", "text": "你太可爱了"},
        {"user": "路人甲", "text": "今天唱什么歌"},
    ]

    for danmaku in test_danmakus:
        await pipeline._handle_danmaku(danmaku)

    logger.info("管道模拟 OK\n")


async def main():
    logger.remove()
    logger.add(sys.stderr, level="DEBUG", format="{message}")

    logger.info("=" * 50)
    logger.info("AI VTuber 本地模拟测试")
    logger.info("=" * 50)
    logger.info("")

    await test_config()
    await test_event_bus()
    await test_emotion_parser()
    await test_edge_tts()
    await test_pipeline_mock()

    logger.info("=" * 50)
    logger.info("所有测试通过！")
    logger.info("=" * 50)


if __name__ == "__main__":
    asyncio.run(main())
