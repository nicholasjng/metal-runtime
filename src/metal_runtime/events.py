"""Nonblocking submission and asyncio waits on the runtime's single queue."""

from __future__ import annotations

from typing import TYPE_CHECKING

from metal_runtime._core import Batch as _Batch

if TYPE_CHECKING:
    from metal_runtime.profiling import Record


class Batch(_Batch):
    def submit(self) -> Event:
        """Submit once. Later submissions on the same queue follow this one."""
        from metal_runtime.profiling import active

        monitor = active.get()
        if monitor is not None:
            return monitor.submit(self)
        self.commit()
        return Event(self)


class Event:
    """A submitted batch. Await it or call wait() before reading its outputs."""

    def __init__(self, batch: _Batch):
        self._batch = batch
        self._record: Record | None = None

    def done(self) -> bool:
        """Check GPU completion, raising DispatchError for execution failures."""
        return self._batch.done()

    def wait(self) -> None:
        """Block until completion and propagate any GPU error."""
        if self._record is None:
            self._batch.wait()
        else:
            self._record.wait()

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
