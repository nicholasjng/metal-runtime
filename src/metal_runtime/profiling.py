"""Measure explicit submissions without breaking them into single-kernel batches."""

from __future__ import annotations

import contextlib
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from metal_runtime.events import Event

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from metal_runtime._core import Batch, Plan

active: ContextVar[Profile | None] = ContextVar("metal_runtime_profile", default=None)


@dataclass
class Record:
    batch: Batch
    start: float
    commit: float
    submitted: float
    waited: float = 0.0

    def wait(self):
        if self.batch.gpu_time is None:
            before = time.perf_counter()
            self.batch.wait()
            self.waited += time.perf_counter() - before


class Profile:
    def __init__(self):
        self.records: list[Record] = []

    def replay(self, batch: Batch, plan: Plan) -> Event:
        start = time.perf_counter()
        batch.add_plan(plan)
        return self.submit(batch, start)

    def submit(self, batch: Batch, start: float | None = None) -> Event:
        commit = time.perf_counter()
        batch.commit()
        record = Record(
            batch, commit if start is None else start, commit, time.perf_counter()
        )
        self.records.append(record)
        event = Event(batch)
        event._record = record
        return event

    def summary(self) -> dict[str, float]:
        """Aggregate seconds and counts. GPU duration is summed across submissions."""
        totals = {
            "batches": len(self.records),
            "launches": 0,
            "blit_bytes": 0,
            "encode": 0.0,
            "commit": 0.0,
            "wait": 0.0,
            "gpu": 0.0,
        }
        for record in self.records:
            record.wait()
            metrics = record.batch.metrics
            totals["launches"] += metrics["launches"]
            totals["blit_bytes"] += metrics["blit_bytes"]
            totals["encode"] += record.commit - record.start
            totals["commit"] += record.submitted - record.commit
            totals["wait"] += record.waited
            totals["gpu"] += record.batch.gpu_time or 0
        return totals

    def export_chrome_trace(self, path: str | Path) -> None:
        import json
        from pathlib import Path

        events = []
        for i, r in enumerate(self.records):
            r.wait()
            m = r.batch.metrics
            for name, lane, start, end in [
                ("encode", "CPU", r.start, r.commit),
                ("commit", "CPU", r.commit, r.submitted),
                ("batch", "GPU", m["gpu_start"], m["gpu_end"]),
            ]:
                if end > start:
                    events.append(
                        {
                            "name": name,
                            "pid": 1,
                            "tid": lane,
                            "ph": "X",
                            "ts": start * 1e6,
                            "dur": (end - start) * 1e6,
                            "args": {
                                "index": i,
                                "launches": m["launches"],
                                "blit_bytes": m["blit_bytes"],
                            },
                        }
                    )
        Path(path).write_text(json.dumps({"traceEvents": events}))


@contextlib.contextmanager
def profile() -> Generator[Profile, None, None]:
    """Collect Batch.submit and bound program submissions. Wait at normal exit."""
    monitor = Profile()
    token = active.set(monitor)
    try:
        yield monitor
        monitor.summary()
    finally:
        active.reset(token)
