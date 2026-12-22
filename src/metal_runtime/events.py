"""Nonblocking submission and asyncio waits on the runtime's single queue."""

from __future__ import annotations

from metal_runtime._core import Batch as _Batch


class Batch(_Batch):
    def submit(self) -> Event:
        """Submit once. Later submissions on the same queue follow this one."""
        self.commit()
        return Event(self)


class Event:
    def __init__(self, batch: _Batch):
        self._batch = batch

    def done(self) -> bool:
        """Check GPU completion, raising DispatchError for execution failures."""
        return self._batch.done()

    def wait(self) -> None:
        self._batch.wait()

    @property
    def gpu_time(self) -> float | None:
        """Device seconds after wait or await."""
        return self._batch.gpu_time

    async def _wait(self) -> None:
        import asyncio

        if self.done():
            self.wait()
        else:
            await asyncio.to_thread(self.wait)

    def __await__(self):
        return self._wait().__await__()
