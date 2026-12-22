import enum
import types
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Self

import numpy
import numpy.typing
from numpy.typing import NDArray

class MetalError(Exception):
    """Base class for Metal runtime failures."""

class DeviceError(MetalError): ...
class CompileError(MetalError): ...
class FunctionNotFoundError(CompileError): ...
class PipelineBuildError(CompileError): ...
class DispatchError(MetalError): ...
class CaptureError(MetalError): ...

def start_capture(path: str) -> None:
    """
    Capture Metal commands to a .gputrace file. Only one capture can run at a time.
    """

def stop_capture() -> None:
    """Finish the trace started by start_capture()."""

def is_capturing() -> bool:
    """Return whether this process is capturing a Metal trace."""

def device_info() -> dict:
    """Return the device name, memory limits and threadgroup capabilities."""

def library_cache_size() -> int:
    """Return the number of cached Metal libraries."""

def set_library_cache_limit(limit: int) -> None:
    """
    Evict least recently used libraries above this limit. Zero disables eviction.
    """

def clear_library_cache() -> None:
    """Drop every cached library."""

class Buffer:
    def __init__(
        self,
        array: Annotated[NDArray, dict(order="C", device="cpu", writable=False)],
        dtype: str | None = None,
    ) -> None:
        """
        Copy a C-contiguous array into shared Metal storage.

        An explicit dtype reinterprets the bytes and must have the same element
        width as the array. Metal does not support float64.
        """

    @staticmethod
    def zeros(shape: Sequence[int], dtype: str = "float32") -> Buffer:
        """Allocate a buffer and set every byte to zero."""

    @staticmethod
    def empty(shape: Sequence[int], dtype: str = "float32") -> Buffer:
        """Allocate uninitialized storage. Write every element before reading it."""

    def copy_from(
        self,
        array: Annotated[NDArray, dict(order="C", device="cpu", writable=False)],
        dtype: str | None = None,
    ) -> None:
        """
        Overwrite the buffer from a contiguous array of the same byte count.

        The shape may differ. The array dtype, after any reinterpretation,
        must match the buffer dtype.
        """

    def view(self, shape: Sequence[int], offset: int = 0, dtype: str | None = None) -> Buffer:
        """Contiguous zero-copy view. Byte offsets are relative to this buffer."""

    def to_numpy(self, dtype: str | None = None) -> NDArray:
        """
        Return a writable NumPy view of the shared storage.

        Wait for GPU writes before reading the view. An explicit dtype must
        preserve element width. For bfloat16, request uint16 and reinterpret
        the result with ml_dtypes.bfloat16.
        """

    def __array__(
        self, dtype: numpy.typing.DTypeLike | None = None, copy: bool | None = None
    ) -> numpy.ndarray:
        """
        Return a writable view by default. Wait for GPU writes before reading.

        A different dtype converts values. Set copy=False to reject conversions
        that require a copy or copy=True for an independent snapshot.
        """

    def __dlpack__(
        self,
        *,
        stream: None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        """Export shared storage as an unversioned, zero-copy CPU DLPack capsule."""

    def __dlpack_device__(self) -> tuple:
        """Return (kDLCPU, 0) for CPU-accessible shared storage."""

    @property
    def shape(self) -> tuple:
        """Array shape."""

    @property
    def dtype(self) -> str:
        """dtype name, e.g. 'float32'."""

    @property
    def size(self) -> int:
        """Element count."""

    @property
    def nbytes(self) -> int:
        """Byte count."""

class MathMode(enum.StrEnum):
    """
    How much freedom the Metal compiler has to rewrite floating-point arithmetic.
    """

    SAFE = "safe"
    """
    Preserve rounding errors needed by compensated and double-single arithmetic.
    """

    RELAXED = "relaxed"
    """Allow reassociation while preserving infinities and NaNs on macOS 15+."""

    FAST = "fast"
    """Metal's default: permits reassociation and flushes denormals."""

class BufferPool:
    def __init__(self, limit: int) -> None: ...
    def empty(self, shape: Sequence[int], dtype: str = "float32") -> Buffer:
        """Acquire uninitialized shared storage. All aliases keep it checked out."""

    def stats(self) -> dict:
        """Return allocation counts and active, peak and idle bytes."""

class Argument:
    def __init__(self, kind: str, dtype: str) -> None: ...
    @property
    def kind(self) -> str: ...
    @property
    def dtype(self) -> str: ...

class Kernel:
    def __init__(
        self,
        msl_source: str,
        function_name: str,
        math_mode: MathMode = MathMode.FAST,
        defines: Mapping[str, str] = {},
        constants: dict = {},
        signature: Sequence[Argument] | None = None,
    ) -> None:
        """
        Compile the named entry point from Metal Shading Language source.

        The library cache key includes the source, math mode and preprocessor
        defines. Function constants specialize a pipeline within that library.
        An optional signature checks buffers in binding order followed by scalars.
        Use MathMode.SAFE when the algorithm relies on rounding error terms.
        """

    @property
    def signature(self) -> list[Argument] | None: ...
    @property
    def function_name(self) -> str:
        """Entry point name."""

    @property
    def math_mode(self) -> MathMode:
        """Compiled math mode."""

    @property
    def max_threads_per_threadgroup(self) -> int:
        """This kernel's own ceiling, which can be below the device maximum."""

    @property
    def thread_execution_width(self) -> int:
        """SIMD width for this kernel."""

    @property
    def static_threadgroup_memory_length(self) -> int:
        """Static threadgroup storage in bytes, excluding dynamic allocations."""

def tune_threadgroup(
    kernel: Kernel,
    grid: int,
    buffers: Sequence[Buffer | tuple[Buffer, int]] = [],
    scalars: Sequence[numpy.ndarray | numpy.generic] = [],
) -> int:
    """Time several 1D group widths. Each trial runs on the supplied buffers."""

def tune_shape(
    kernel: Kernel,
    grid: Sequence[int],
    buffers: Sequence[Buffer | tuple[Buffer, int]] = [],
    scalars: Sequence[numpy.ndarray | numpy.generic] = [],
) -> list[int]:
    """
    Time group shapes on the supplied buffers and return the chosen XYZ dimensions.
    """

def run(
    kernel: Kernel,
    grid: int | Sequence[int] | Buffer,
    threadgroup: int | Sequence[int] | None = None,
    buffers: Sequence[Buffer | tuple[Buffer, int]] = [],
    scalars: Sequence[numpy.ndarray | numpy.generic] = [],
    threadgroup_memory: Sequence[int] = [],
    indirect_offset: int = 0,
) -> None:
    """
    Run one kernel and wait for completion.

    For a direct launch, grid gives the number of threads per dimension.
    Omit threadgroup to let the runtime choose its dimensions. For an
    indirect launch, pass a buffer containing three uint32 group counts,
    a byte offset in indirect_offset and an explicit threadgroup.

    Pass buffers in binding order. A (buffer, offset) pair starts at the
    given byte offset within that view. Inline scalars follow the buffers.
    Each threadgroup_memory entry gives the byte count for one scratch slot.

    Invalid bindings raise ValueError. GPU execution failures raise DispatchError.
    """

class Plan:
    def __init__(self) -> None: ...
    def add(
        self,
        kernel: Kernel,
        grid: int | Sequence[int] | Buffer,
        threadgroup: int | Sequence[int] | None = None,
        buffers: Sequence[Buffer | tuple[Buffer, int]] = [],
        scalars: Sequence[numpy.ndarray | numpy.generic] = [],
        threadgroup_memory: Sequence[int] = [],
        indirect_offset: int = 0,
    ) -> None:
        """
        Record a launch. Plan pins buffers and reads scalar array contents at replay.
        """

class Batch:
    def __init__(self, concurrent: bool = False) -> None:
        """
        Encode commands into one Metal command buffer.

        Commands execute in order by default. With concurrent=True, separate
        dependent launches with barrier(). A successful context manager exit
        waits for completion. An exception discards unsubmitted work.
        """

    def add(
        self,
        kernel: Kernel,
        grid: int | Sequence[int] | Buffer,
        threadgroup: int | Sequence[int] | None = None,
        buffers: Sequence[Buffer | tuple[Buffer, int]] = [],
        scalars: Sequence[numpy.ndarray | numpy.generic] = [],
        threadgroup_memory: Sequence[int] = [],
        indirect_offset: int = 0,
    ) -> None:
        """
        Encode a launch with the same arguments as run(). Submit the batch separately.
        """

    def copy(
        self,
        src: Buffer,
        dst: Buffer,
        size: int | None = None,
        src_offset: int = 0,
        dst_offset: int = 0,
    ) -> None:
        """Copy bytes, defaulting to the remainder of src. Overlap is invalid."""

    def fill(self, dst: Buffer, value: int = 0, size: int | None = None, offset: int = 0) -> None:
        """Repeat a byte value over a range, defaulting to the remainder of dst."""

    def add_plan(self, plan: Plan) -> None:
        """Encode the plan in order. The first replay seals the plan."""

    def barrier(self) -> None:
        """Make earlier writes visible to later launches in a concurrent batch."""

    def done(self) -> bool:
        """Poll for GPU completion without submitting."""

    def commit(self) -> None:
        """Close encoding and submit without blocking."""

    def wait(self) -> None:
        """
        Submit any pending commands and wait. GPU failures raise DispatchError.
        """

    @property
    def metrics(self) -> dict:
        """
        Dispatch counts, blit bytes and GPU timestamps in seconds after waiting.
        """

    @property
    def gpu_time(self) -> float | None:
        """Device-side execution seconds for the whole batch, set by wait()."""

    def __enter__(self) -> Self:
        """Returns self."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        """Wait on success or discard uncommitted commands on error."""
