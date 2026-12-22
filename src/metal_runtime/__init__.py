import contextlib
from collections.abc import Generator

from metal_runtime._core import (
    Argument,
    Buffer,
    BufferPool,
    CaptureError,
    CompileError,
    DeviceError,
    DispatchError,
    FunctionNotFoundError,
    Kernel,
    MathMode,
    MetalError,
    PipelineBuildError,
    Plan,
    clear_library_cache,
    device_info,
    is_capturing,
    library_cache_size,
    run,
    set_library_cache_limit,
    start_capture,
    stop_capture,
    tune_shape,
    tune_threadgroup,
)
from metal_runtime.events import Batch, Event
from metal_runtime.profiling import Profile, profile
from metal_runtime.program import BoundProgram, Executable, Program, Slot
from metal_runtime.source import (
    DEFAULT_INCLUDES,
    Fragment,
    assemble,
)
from metal_runtime.tuning import tune_cached

__all__ = [
    "DEFAULT_INCLUDES",
    "Argument",
    "Batch",
    "BoundProgram",
    "Buffer",
    "BufferPool",
    "Capture",
    "CaptureError",
    "CompileError",
    "DeviceError",
    "DispatchError",
    "Event",
    "Executable",
    "Fragment",
    "FunctionNotFoundError",
    "Kernel",
    "MathMode",
    "MetalError",
    "PipelineBuildError",
    "Plan",
    "Profile",
    "Program",
    "Read",
    "ReadWrite",
    "Scalar",
    "Slot",
    "Write",
    "__version__",
    "assemble",
    "clear_library_cache",
    "device_info",
    "is_capturing",
    "library_cache_size",
    "profile",
    "run",
    "set_library_cache_limit",
    "start_capture",
    "stop_capture",
    "tune_cached",
    "tune_shape",
    "tune_threadgroup",
]

__version__ = "0.1.0"


@contextlib.contextmanager
def Capture(path: str) -> Generator[None, None, None]:
    """Capture dispatches on the runtime's Metal device to a GPU trace
    document at `path`. The capture stops even if the body raises."""
    start_capture(path)
    try:
        yield
    finally:
        stop_capture()


def Read(dtype: str) -> Argument:
    return Argument("read", dtype)


def Write(dtype: str) -> Argument:
    return Argument("write", dtype)


def ReadWrite(dtype: str) -> Argument:
    return Argument("readwrite", dtype)


def Scalar(dtype: str) -> Argument:
    return Argument("scalar", dtype)
