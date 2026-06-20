from __future__ import annotations

import asyncio
import json
import struct
import zlib
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import aiohttp
from loguru import logger

from src.core.event_bus import EventBus


class BilibiliOperation(IntEnum):
    HEARTBEAT = 2
    HEARTBEAT_REPLY = 3
    NOTIFICATION = 5
    AUTH = 7
    AUTH_REPLY = 8


@dataclass
class BilibiliClient:
    room_id: int
    event_bus: EventBus
    uid: int = 0
    sessdata: str = ""
    _ws: aiohttp.ClientWebSocketResponse | None = field(default=None, repr=False)
    _session: aiohttp.ClientSession | None = field(default=None, repr=False)
    _running: bool = False

    HEADER_SIZE = 16
    PROTOCOL_VERSION = 1
    JSON_VERSION = 2

    async def _get_ws_url(self) -> str:
        url = f"https://api.live.bilibili.com/room/v1/Danmu/getConf?room_id={self.room_id}"
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as resp:
                data = await resp.json()
                host = data["data"]["host_server_list"][0]
                return f"wss://{host['host']}:{host['wss_port']}/sub"

    def _make_packet(self, operation: int, payload: dict | str) -> bytes:
        if isinstance(payload, dict):
            body = json.dumps(payload).encode("utf-8")
        else:
            body = payload.encode("utf-8")
        header = struct.pack(
            ">IHHII",
            self.HEADER_SIZE + len(body),
            self.HEADER_SIZE,
            self.PROTOCOL_VERSION,
            operation,
            self.JSON_VERSION,
        )
        return header + body

    async def _send_auth(self) -> None:
        auth_payload = {
            "uid": self.uid,
            "roomid": self.room_id,
            "protover": self.PROTOCOL_VERSION,
            "platform": "web",
            "type": 2,
        }
        if self.sessdata:
            auth_payload["key"] = self.sessdata
        packet = self._make_packet(BilibiliOperation.AUTH, auth_payload)
        await self._ws.send_bytes(packet)
        logger.info(f"Auth sent for room {self.room_id}")

    async def _send_heartbeat(self) -> None:
        while self._running:
            try:
                packet = self._make_packet(BilibiliOperation.HEARTBEAT, "")
                await self._ws.send_bytes(packet)
                await asyncio.sleep(30)
            except Exception:
                break

    def _parse_packet(self, data: bytes) -> list[dict]:
        packets = []
        offset = 0
        while offset < len(data):
            if len(data) - offset < self.HEADER_SIZE:
                break
            packet_len, header_len, protocol, operation, _ = struct.unpack(
                ">IHHII", data[offset:offset + self.HEADER_SIZE]
            )
            body = data[offset + self.HEADER_SIZE:offset + packet_len]
            if protocol == 2:
                try:
                    body = zlib.decompress(body)
                    packets.extend(self._parse_packet(body))
                except Exception:
                    pass
            elif protocol == 0 or protocol == 1:
                if operation == BilibiliOperation.NOTIFICATION:
                    try:
                        packets.append(json.loads(body.decode("utf-8")))
                    except Exception:
                        pass
            offset += packet_len
        return packets

    async def _handle_notification(self, data: dict) -> None:
        cmd = data.get("cmd", "")
        info = data.get("info", [])

        if cmd == "DANMU_MSG" and len(info) >= 2:
            user_info = info[2] if len(info) > 2 else {}
            message = info[1] if len(info) > 1 else ""
            username = user_info.get(1, "anonymous") if isinstance(user_info, dict) else "anonymous"
            await self.event_bus.emit("danmaku", {
                "platform": "bilibili",
                "user": str(username),
                "text": str(message),
                "room_id": self.room_id,
            })

        elif cmd == "SEND_GIFT" and len(info) >= 1:
            data_inner = info[0] if isinstance(info, list) else info.get("data", {})
            if isinstance(data_inner, dict):
                await self.event_bus.emit("gift", {
                    "platform": "bilibili",
                    "user": data_inner.get("uname", ""),
                    "gift_name": data_inner.get("giftName", ""),
                    "gift_count": data_inner.get("num", 1),
                    "room_id": self.room_id,
                })

        elif cmd == "INTERACT_WORD":
            data_inner = data.get("data", {})
            if isinstance(data_inner, dict):
                msg_type = data_inner.get("msg_type", 0)
                if msg_type == 1:
                    await self.event_bus.emit("enter_room", {
                        "platform": "bilibili",
                        "user": data_inner.get("uname", ""),
                        "room_id": self.room_id,
                    })

    async def _receive_loop(self) -> None:
        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    packets = self._parse_packet(msg.data)
                    for packet in packets:
                        await self._handle_notification(packet)
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    logger.warning(f"WebSocket closed: {msg.type}")
                    break
        except Exception as e:
            logger.error(f"Receive error: {e}")

    async def connect(self) -> None:
        self._session = aiohttp.ClientSession()
        ws_url = await self._get_ws_url()
        self._ws = await self._session.ws_connect(ws_url)
        self._running = True
        await self._send_auth()
        logger.info(f"Connected to Bilibili room {self.room_id}")

    async def run(self) -> None:
        await self.connect()
        heartbeat_task = asyncio.create_task(self._send_heartbeat())
        try:
            await self._receive_loop()
        finally:
            self._running = False
            heartbeat_task.cancel()
            await self.close()

    async def close(self) -> None:
        self._running = False
        if self._ws and not self._ws.closed:
            await self._ws.close()
        if self._session and not self._session.closed:
            await self._session.close()
        logger.info(f"Disconnected from room {self.room_id}")
