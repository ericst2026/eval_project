"""Spread requests over several vLLM replicas with a per-replica limit.

Each request waits until some replica has a free slot, then goes to the
least-busy one. This keeps every replica at most ``per_replica`` requests in
flight (the profile's ``max_concurrent_per_replica``).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


class ReplicaPool:
    """Least-busy selection among replica URLs, with a concurrency cap each."""

    def __init__(self, urls: list[str], per_replica: int) -> None:
        """Create the pool.

        Args:
            urls: Full endpoint URLs, one per replica.
            per_replica: Maximum requests in flight per replica.
        """
        if not urls:
            raise ValueError("ReplicaPool needs at least one URL")
        self.urls = list(urls)
        self.per_replica = per_replica
        self._in_flight = [0] * len(self.urls)
        self._condition: asyncio.Condition | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[str]:
        """Reserve a slot on the least-busy replica; yields its URL."""
        condition = self._condition_for_current_loop()
        async with condition:
            await condition.wait_for(lambda: min(self._in_flight) < self.per_replica)
            index = min(range(len(self.urls)), key=self._in_flight.__getitem__)
            self._in_flight[index] += 1
        try:
            yield self.urls[index]
        finally:
            async with condition:
                self._in_flight[index] -= 1
                condition.notify()

    def _condition_for_current_loop(self) -> asyncio.Condition:
        # lm-eval runs each batch of requests in a fresh event loop
        # (asyncio.run), and asyncio primitives belong to one loop, so we
        # create a new Condition whenever the loop changes.
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop = loop
            self._condition = asyncio.Condition()
            self._in_flight = [0] * len(self.urls)
        assert self._condition is not None
        return self._condition
