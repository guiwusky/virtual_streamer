from __future__ import annotations

import asyncio
import signal
import sys

from loguru import logger

from src.core.config import Settings
from src.core.event_bus import EventBus
from src.chat.bilibili import BilibiliClient
from src.pipeline import Pipeline


async def run() -> None:
    settings = Settings(config_dir="config")
    event_bus = EventBus()

    pipeline = Pipeline(
        app_config=settings.app,
        personality=settings.personality,
        event_bus=event_bus,
    )

    room_id = settings.app.chat.bilibili.room_id
    if room_id == 0:
        logger.error("Bilibili room_id not configured! Set it in config/default.yaml")
        sys.exit(1)

    bilibili = BilibiliClient(
        room_id=room_id,
        event_bus=event_bus,
        sessdata=settings.app.chat.bilibili.credential.get("sessdata", ""),
    )

    await pipeline.start()

    loop = asyncio.get_event_loop()
    stop_event = asyncio.Event()

    def _signal_handler():
        logger.info("Shutdown signal received")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            pass

    async def run_event_bus():
        try:
            await event_bus.start()
        except asyncio.CancelledError:
            pass

    async def run_bilibili():
        try:
            await bilibili.run()
        except asyncio.CancelledError:
            pass

    tasks = [
        asyncio.create_task(run_event_bus(), name="event_bus"),
        asyncio.create_task(run_bilibili(), name="bilibili"),
    ]

    logger.info(f"AI VTuber '{settings.personality.name}' starting...")
    logger.info(f"Bilibili room: {room_id}")
    logger.info("Press Ctrl+C to stop")

    done, pending = await asyncio.wait(
        tasks + [asyncio.create_task(stop_event.wait())],
        return_when=asyncio.FIRST_COMPLETED,
    )

    for task in pending:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    await bilibili.close()
    await event_bus.stop()
    await pipeline.stop()
    logger.info("Shutdown complete")


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
