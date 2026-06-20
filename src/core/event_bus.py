from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

from loguru import logger

EventHandler = Callable[..., Coroutine[Any, Any, None]]


@dataclass
class EventBus:
    _handlers: dict[str, list[EventHandler]] = field(default_factory=lambda: defaultdict(list))
    _queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    _running: bool = False

    def on(self, event: str, handler: EventHandler) -> None:
        self._handlers[event].append(handler)
        logger.debug(f"Event '{event}' <- {handler.__qualname__}")

    def off(self, event: str, handler: EventHandler) -> None:
        self._handlers[event].remove(handler)

    async def emit(self, event: str, data: Any = None) -> None:
        await self._queue.put((event, data))

    async def _dispatch(self, event: str, data: Any) -> None:
        handlers = self._handlers.get(event, [])
        if not handlers:
            logger.warning(f"No handler for event '{event}'")
            return
        tasks = [asyncio.create_task(h(data)) for h in handlers]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Handler '{handlers[i].__qualname__}' error: {result}")

    async def start(self) -> None:
        self._running = True
        logger.info("EventBus started")
        while self._running:
            event, data = await self._queue.get()
            await self._dispatch(event, data)

    async def stop(self) -> None:
        self._running = False
        await self._queue.put(("_stop", None))
        logger.info("EventBus stopped")
