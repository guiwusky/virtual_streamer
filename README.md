# AI Virtual Streamer

AI 虚拟主播 — Bilibili 中文 VTuber 系统

基于 LLM + TTS 的 AI 虚拟主播，支持 B站弹幕实时互动、语音合成、情感表达。

## 功能

- B站弹幕实时读取（WebSocket 原生协议）
- Claude API 流式对话 + AI 女友人格
- Edge-TTS 中文语音合成（可替换为 GPT-SoVITS 等）
- 情感标签解析（驱动未来表情系统）
- 弹幕礼物/进入直播间事件捕获
- 消息过滤（长度/敏感词）
- 异步事件总线架构（模块解耦）

## 快速开始

### 安装依赖

```bash
pip install -e .
```

### 配置

编辑 `config/default.yaml`，填入 B站直播间房间号：

```yaml
chat:
  bilibili:
    room_id: 你的直播间ID
```

设置 Claude API Key：

```bash
export ANTHROPIC_API_KEY=your_key_here
```

### 运行

```bash
python -m src.main
```

### 本地测试（不需要 API Key）

```bash
python -m tests.test_local
```

## 项目结构

```
vtuber/
├── pyproject.toml                 # 依赖配置
├── config/
│   ├── default.yaml               # 主配置
│   └── personality.yaml           # AI 人格设定
├── src/
│   ├── main.py                    # 入口
│   ├── pipeline.py                # 主处理管道
│   ├── core/
│   │   ├── event_bus.py           # 异步事件总线
│   │   └── config.py              # 配置管理
│   ├── chat/
│   │   └── bilibili.py            # B站弹幕客户端
│   ├── llm/
│   │   └── client.py              # Claude API 对话引擎
│   └── tts/
│       └── edge_tts.py            # Edge-TTS 语音合成
└── tests/
    ├── test_pipeline.py           # 单元测试
    └── test_local.py              # 本地模拟测试
```

## 架构

```
弹幕/语音输入 → 事件总线 → LLM 对话 → TTS 合成 → 音频输出
```

## License

MIT
