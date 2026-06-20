"""
MiMo TTS 测试脚本
测试 MiMo-V2.5-TTS 系列三种模型:
  - mimo-v2.5-tts (预置音色)
  - mimo-v2.5-tts-voicedesign (音色设计)
  - mimo-v2.5-tts-voiceclone (音色克隆)

用法:
  export MIMO_API_KEY=sk-xxxxx
  python -m tests.test_mimo_tts --mode preset
  python -m tests.test_mimo_tts --mode design
  python -m tests.test_mimo_tts --mode clone --ref-audio path/to/voice.mp3
"""
from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from openai import OpenAI


def test_preset_voice(api_key: str, base_url: str) -> None:
    logger.info("=== 测试: 预置音色 (mimo-v2.5-tts) ===")
    client = OpenAI(api_key=api_key, base_url=base_url)

    texts = [
        ("你好呀，我是你的AI女朋友小夜~", "用温柔甜美的语气"),
        ("嘿嘿，今天天气真好呢，想出去玩！", "用活泼开心的语气"),
        ("哼，你是不是不理我了？", "用撒娇的语气"),
    ]

    out_dir = Path("./data/audio_cache/mimo_preset")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, (text, style) in enumerate(texts):
        logger.info(f"  合成 [{i}]: '{text}' (风格: {style})")
        completion = client.chat.completions.create(
            model="mimo-v2.5-tts",
            messages=[
                {"role": "user", "content": style},
                {"role": "assistant", "content": text},
            ],
            audio={"format": "wav", "voice": "冰糖"},
            stream=False,
        )
        audio_bytes = base64.b64decode(completion.choices[0].message.audio.data)
        out_path = str(out_dir / f"preset_{i}.wav")
        with open(out_path, "wb") as f:
            f.write(audio_bytes)
        logger.info(f"  -> {out_path} ({len(audio_bytes)} bytes)")

    logger.info("预置音色测试完成\n")


def test_voice_design(api_key: str, base_url: str) -> None:
    logger.info("=== 测试: 音色设计 (mimo-v2.5-tts-voicedesign) ===")
    client = OpenAI(api_key=api_key, base_url=base_url)

    designs = [
        ("年轻温柔的女声，甜美活泼，像女朋友在聊天", "你好呀，今天想我了吗？"),
        ("低沉磁性的男声，像深夜电台DJ", "夜深了，城市还在呼吸，我是今晚陪你的人。"),
    ]

    out_dir = Path("./data/audio_cache/mimo_design")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, (design, text) in enumerate(designs):
        logger.info(f"  合成 [{i}]: 音色='{design}'")
        completion = client.chat.completions.create(
            model="mimo-v2.5-tts-voicedesign",
            messages=[
                {"role": "user", "content": design},
                {"role": "assistant", "content": text},
            ],
            audio={"format": "wav", "optimize_text_preview": True},
            stream=False,
        )
        audio_bytes = base64.b64decode(completion.choices[0].message.audio.data)
        out_path = str(out_dir / f"design_{i}.wav")
        with open(out_path, "wb") as f:
            f.write(audio_bytes)
        logger.info(f"  -> {out_path} ({len(audio_bytes)} bytes)")

    logger.info("音色设计测试完成\n")


def test_voice_clone(api_key: str, base_url: str, ref_audio: str) -> None:
    logger.info("=== 测试: 音色克隆 (mimo-v2.5-tts-voiceclone) ===")

    ref_path = Path(ref_audio)
    if not ref_path.exists():
        logger.error(f"参考音频不存在: {ref_audio}")
        return

    with open(ref_path, "rb") as f:
        audio_bytes = f.read()
    voice_b64 = base64.b64encode(audio_bytes).decode("utf-8")
    mime = "audio/wav" if ref_path.suffix.lower() == ".wav" else "audio/mpeg"
    voice_data = f"data:{mime};base64,{voice_b64}"

    client = OpenAI(api_key=api_key, base_url=base_url)

    texts = [
        ("用温柔亲切的语气", "你好呀，欢迎来到我的直播间！"),
        ("用开心活泼的语气", "嘿嘿，今天好开心呀~"),
        ("用害羞撒娇的语气", "才、才没有想你呢！哼~"),
    ]

    out_dir = Path("./data/audio_cache/mimo_clone")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, (style, text) in enumerate(texts):
        logger.info(f"  合成 [{i}]: '{text}' (风格: {style})")
        completion = client.chat.completions.create(
            model="mimo-v2.5-tts-voiceclone",
            messages=[
                {"role": "user", "content": style},
                {"role": "assistant", "content": text},
            ],
            audio={"format": "wav", "voice": voice_data},
            stream=False,
        )
        audio_bytes = base64.b64decode(completion.choices[0].message.audio.data)
        out_path = str(out_dir / f"clone_{i}.wav")
        with open(out_path, "wb") as f:
            f.write(audio_bytes)
        logger.info(f"  -> {out_path} ({len(audio_bytes)} bytes)")

    logger.info("音色克隆测试完成\n")


def main():
    parser = argparse.ArgumentParser(description="MiMo TTS 测试")
    parser.add_argument("--mode", choices=["preset", "design", "clone", "all"], default="all")
    parser.add_argument("--ref-audio", default="", help="音色克隆参考音频路径")
    parser.add_argument("--api-key", default="", help="MiMo API Key (或设置 MIMO_API_KEY 环境变量)")
    parser.add_argument("--base-url", default="https://api.xiaomimimo.com/v1")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("MIMO_API_KEY", "")
    if not api_key:
        logger.error("请提供 API Key: --api-key 或 MIMO_API_KEY 环境变量")
        sys.exit(1)

    logger.remove()
    logger.add(sys.stderr, level="DEBUG", format="{message}")

    if args.mode in ("preset", "all"):
        test_preset_voice(api_key, args.base_url)
    if args.mode in ("design", "all"):
        test_voice_design(api_key, args.base_url)
    if args.mode in ("clone", "all"):
        if not args.ref_audio:
            logger.warning("跳过音色克隆测试 (需要 --ref-audio 参数)")
        else:
            test_voice_clone(api_key, args.base_url, args.ref_audio)


if __name__ == "__main__":
    main()
