from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from loguru import logger


class ServerConfig(BaseModel):
    ws_port: int = 8765
    api_port: int = 8080


class LLMConfig(BaseModel):
    provider: str = "claude"
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 300
    temperature: float = 0.85
    stream: bool = True
    mimo_api_key: str = ""
    mimo_base_url: str = "https://api.xiaomimimo.com/v1"


class TTSConfig(BaseModel):
    provider: str = "edge"
    voice: str = "zh-CN-XiaoyiNeural"
    rate: str = "+5%"
    volume: str = "+0%"
    mimo_model: str = "mimo-v2.5-tts-voiceclone"
    mimo_voice: str = "冰糖"
    mimo_voice_design: str = "年轻温柔的女声，甜美活泼，像女朋友在聊天"
    mimo_api_key: str = ""
    mimo_base_url: str = "https://api.xiaomimimo.com/v1"
    voice_ref_audio: str = ""


class MemoryConfig(BaseModel):
    short_term_turns: int = 15
    summary_interval: int = 10
    db_path: str = "./data/memory"


class MessageFilterConfig(BaseModel):
    max_length: int = 200
    cooldown_seconds: int = 1
    banned_words: list[str] = Field(default_factory=list)


class BilibiliConfig(BaseModel):
    room_id: int = 0
    credential: dict[str, str] = Field(default_factory=dict)


class ChatConfig(BaseModel):
    bilibili: BilibiliConfig = Field(default_factory=BilibiliConfig)
    message_filter: MessageFilterConfig = Field(default_factory=MessageFilterConfig)


class LoggingConfig(BaseModel):
    level: str = "INFO"
    file: str = "./data/logs/vtuber.log"


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    chat: ChatConfig = Field(default_factory=ChatConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


class PersonalityConfig(BaseModel):
    name: str = "小夜"
    age: int = 18
    persona_type: str = "ai_girlfriend"
    personality: dict[str, Any] = Field(default_factory=dict)
    emotion_expression_map: dict[str, Any] = Field(default_factory=dict)
    system_prompt: str = ""


def _merge_dict(base: dict, override: dict) -> dict:
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings:
    def __init__(self, config_dir: str | Path = "config"):
        self.config_dir = Path(config_dir)
        self.app = self._load_app_config()
        self.personality = self._load_personality()
        self._setup_logging()

    def _load_app_config(self) -> AppConfig:
        default = load_yaml(self.config_dir / "default.yaml")
        local_path = self.config_dir / "default.local.yaml"
        if local_path.exists():
            local = load_yaml(local_path)
            default = _merge_dict(default, local)
        return AppConfig(**default)

    def _load_personality(self) -> PersonalityConfig:
        data = load_yaml(self.config_dir / "personality.yaml")
        return PersonalityConfig(**data)

    def _setup_logging(self) -> None:
        log_path = Path(self.app.logging.file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_path),
            level=self.app.logging.level,
            rotation="10 MB",
            encoding="utf-8",
        )
