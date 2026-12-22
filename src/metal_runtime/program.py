"""Named argument slots for repeated kernel sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from metal_runtime._core import Buffer, Kernel, Plan
from metal_runtime.events import Batch, Event

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np


@dataclass(frozen=True, eq=False)
class Slot:
    name: str
    kind: str
    shape: tuple[int, ...] | None
    dtype: str | None


@dataclass(frozen=True)
class _Step:
    kernel: Kernel
    grid: int | tuple[int, ...]
    buffers: tuple[Slot, ...]
    threadgroup: int | tuple[int, ...] | None
    scalars: tuple[np.ndarray | np.generic, ...]


def _shape(shape: int | Sequence[int]) -> tuple[int, ...]:
    return (shape,) if isinstance(shape, int) else tuple(shape)


class Program:
    """Declare a serial kernel sequence with named inputs and outputs."""

    def __init__(self) -> None:
        self._slots: dict[str, Slot] = {}
        self._steps: list[_Step] = []

    def _slot(self, name, kind, shape, dtype) -> Slot:
        if not name or name in self._slots:
            raise ValueError(f"duplicate or empty slot name {name!r}")
        slot = Slot(name, kind, None if shape is None else _shape(shape), dtype)
        self._slots[name] = slot
        return slot

    def input(
        self,
        name: str,
        shape: int | Sequence[int] | None = None,
        dtype: str | None = None,
    ) -> Slot:
        return self._slot(name, "input", shape, dtype)

    def output(self, name: str, shape: int | Sequence[int], dtype: str = "float32") -> Slot:
        return self._slot(name, "output", shape, dtype)

    def scratch(self, shape: int | Sequence[int], dtype: str = "float32") -> Slot:
        return self._slot(f"$scratch{len(self._slots)}", "scratch", shape, dtype)

    def add(
        self,
        kernel: Kernel,
        grid: int | Sequence[int],
        buffers: Sequence[Slot],
        threadgroup: int | Sequence[int] | None = None,
        scalars: Sequence[np.ndarray | np.generic] = (),
    ) -> None:
        for slot in buffers:
            if self._slots.get(slot.name) is not slot:
                raise ValueError("foreign slot")
        self._steps.append(
            _Step(
                kernel,
                _shape(grid),
                tuple(buffers),
                None if threadgroup is None else _shape(threadgroup),
                tuple(scalars),
            )
        )

    def compile(self) -> Executable:
        """Check slot usage and plan scratch reuse for disjoint lifetimes."""
        if not self._steps:
            raise ValueError("empty program")
        used = {slot for step in self._steps for slot in step.buffers}
        if used != set(self._slots.values()):
            raise ValueError("unused slot")
        return Executable(tuple(self._slots.values()), tuple(self._steps))


class Executable:
    """Allocate scratch by lifetime. Bind once per set of buffer handles."""

    def __init__(self, slots: tuple[Slot, ...], steps: tuple[_Step, ...]):
        self._slots, self._steps = slots, steps
        self._inputs = {s.name for s in slots if s.kind == "input"}
        self._reuse: dict[Slot, Slot] = {}
        # A slot is live through the last launch that mentions it. Reuse
        # only identical layouts after that launch, never within a launch.
        last = {s: i for i, step in enumerate(steps) for s in step.buffers}
        active: dict[Slot, int] = {}
        for i, step in enumerate(steps):
            for slot in step.buffers:
                if slot.kind != "scratch" or slot in self._reuse:
                    continue
                owner = next(
                    (
                        s
                        for s, end in active.items()
                        if end < i and (s.shape, s.dtype) == (slot.shape, slot.dtype)
                    ),
                    slot,
                )
                self._reuse[slot] = owner
                active[owner] = last[slot]

    def bind(self, **inputs: Buffer) -> BoundProgram:
        """Bind named inputs, allocate scratch and outputs, and validate each launch."""
        if inputs.keys() != self._inputs:
            raise ValueError(f"expected input slots {sorted(self._inputs)}")
        storage: dict[Slot, Buffer] = {}
        outputs = {}
        for slot in self._slots:
            if slot.kind == "input":
                buf = inputs[slot.name]
                if (slot.shape is not None and buf.shape != slot.shape) or (
                    slot.dtype is not None and buf.dtype != slot.dtype
                ):
                    raise ValueError(f"incompatible input {slot.name}")
                storage[slot] = buf
            elif self._reuse.get(slot, slot) is slot:
                assert slot.shape is not None and slot.dtype is not None
                storage[slot] = Buffer.empty(slot.shape, slot.dtype)
                if slot.kind == "output":
                    outputs[slot.name] = storage[slot]
        plan = Plan()
        for step in self._steps:
            plan.add(
                step.kernel,
                step.grid,
                step.threadgroup,
                [storage[self._reuse.get(s, s)] for s in step.buffers],
                step.scalars,
            )
        return BoundProgram(plan, outputs)

    def __call__(self, **inputs: Buffer) -> dict[str, Buffer]:
        return self.bind(**inputs).run()


@dataclass(frozen=True)
class BoundProgram:
    """A reusable plan whose outputs are overwritten on each run."""

    plan: Plan
    outputs: dict[str, Buffer]

    def submit(self) -> Event:
        batch = Batch()
        from metal_runtime.profiling import active

        monitor = active.get()
        if monitor is None:
            batch.add_plan(self.plan)
        else:
            return monitor.replay(batch, self.plan)
        return batch.submit()

    def run(self) -> dict[str, Buffer]:
        """Wait for completion and return the output buffers by name."""
        self.submit().wait()
        return dict(self.outputs)
