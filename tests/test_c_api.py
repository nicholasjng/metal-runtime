"""Exercises libmetal_runtime_c through ctypes, the same way an XLA FFI
handler would: only the C ABI in c_api.h, no Python/GIL in the calls.
"""

import ctypes
import mmap
import os
import threading

import numpy as np
import pytest

import metal_runtime as mr
from metal_runtime import c_api

_ADD_ONE_SOURCE = b"""
#include <metal_stdlib>
using namespace metal;

kernel void add_one(device float* buf [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    buf[tid] = buf[tid] + 1.0f;
}
"""


class MRLaunchDesc(ctypes.Structure):
    _fields_ = [
        ("pipeline", ctypes.c_void_p),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("buffer_offsets", ctypes.POINTER(ctypes.c_size_t)),
        ("buffer_count", ctypes.c_size_t),
        ("scalars", ctypes.POINTER(ctypes.c_void_p)),
        ("scalar_sizes", ctypes.POINTER(ctypes.c_size_t)),
        ("scalar_count", ctypes.c_size_t),
        ("threadgroup_memory", ctypes.POINTER(ctypes.c_size_t)),
        ("threadgroup_memory_count", ctypes.c_size_t),
        ("grid_x", ctypes.c_size_t),
        ("grid_y", ctypes.c_size_t),
        ("grid_z", ctypes.c_size_t),
        ("threadgroup_x", ctypes.c_size_t),
        ("threadgroup_y", ctypes.c_size_t),
        ("threadgroup_z", ctypes.c_size_t),
    ]


class MRDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("max_threads_per_threadgroup", ctypes.c_size_t),
        ("max_threadgroup_memory_length", ctypes.c_size_t),
        ("max_buffer_length", ctypes.c_size_t),
        ("recommended_max_working_set_size", ctypes.c_size_t),
        ("has_unified_memory", ctypes.c_int),
        ("supports_non_uniform_threadgroups", ctypes.c_int),
    ]


class MRPipelineInfo(ctypes.Structure):
    _fields_ = [
        ("thread_execution_width", ctypes.c_size_t),
        ("max_threads_per_threadgroup", ctypes.c_size_t),
        ("static_threadgroup_memory_length", ctypes.c_size_t),
    ]


@pytest.fixture(scope="module")
def lib():
    path = os.path.join(c_api.library_dir(), "libmetal_runtime.dylib")
    handle = ctypes.CDLL(path)

    handle.mr_free_error_message.argtypes = [ctypes.c_char_p]

    handle.mr_compile_library.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_compile_library.restype = ctypes.c_int

    handle.mr_get_pipeline.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_get_pipeline.restype = ctypes.c_int

    handle.mr_device_info.argtypes = [
        ctypes.POINTER(MRDeviceInfo),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_device_info.restype = ctypes.c_int

    handle.mr_pipeline_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(MRPipelineInfo),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_pipeline_info.restype = ctypes.c_int

    handle.mr_buffer_alloc.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_buffer_alloc.restype = ctypes.c_int
    handle.mr_buffer_contents.argtypes = [ctypes.c_void_p]
    handle.mr_buffer_contents.restype = ctypes.c_void_p
    handle.mr_buffer_size.argtypes = [ctypes.c_void_p]
    handle.mr_buffer_size.restype = ctypes.c_size_t

    handle.mr_wrap_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_wrap_buffer.restype = ctypes.c_int

    handle.mr_buffer_flush_to.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_buffer_flush_to.restype = ctypes.c_int

    handle.mr_dispatch.argtypes = [
        ctypes.POINTER(MRLaunchDesc),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_dispatch.restype = ctypes.c_int

    handle.mr_batch_wait.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_batch_wait.restype = ctypes.c_int

    handle.mr_release_batch.argtypes = [ctypes.c_void_p]

    handle.mr_batch_create.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_batch_create.restype = ctypes.c_int
    handle.mr_batch_add.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(MRLaunchDesc),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    handle.mr_batch_add.restype = ctypes.c_int
    handle.mr_batch_commit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
    handle.mr_batch_commit.restype = ctypes.c_int

    handle.mr_release_buffer.argtypes = [ctypes.c_void_p]
    handle.mr_release_pipeline.argtypes = [ctypes.c_void_p]
    handle.mr_release_library.argtypes = [ctypes.c_void_p]

    return handle


# MRStatus values from c_api.h.
MR_OK = 0
MR_ERROR_COMPILE = 2
MR_ERROR_FUNCTION_NOT_FOUND = 3
MR_ERROR_INVALID_ARGUMENT = 5

# MRMathMode values from c_api.h.
MR_MATH_MODE_FAST = 2


def _compile(lib, source: bytes, math_mode: int = MR_MATH_MODE_FAST):
    err = ctypes.c_char_p()
    library = ctypes.c_void_p()
    status = lib.mr_compile_library(
        source, len(source), math_mode, ctypes.byref(library), ctypes.byref(err)
    )
    return status, library, err


def _get_pipeline(lib, library, function_name: bytes):
    err = ctypes.c_char_p()
    pipeline = ctypes.c_void_p()
    status = lib.mr_get_pipeline(
        library, function_name, ctypes.byref(pipeline), ctypes.byref(err)
    )
    return status, pipeline, err


def _dispatch_add_one(lib, pipeline, buffer, n: int):
    buffers_arr = (ctypes.c_void_p * 1)(buffer)
    offsets_arr = (ctypes.c_size_t * 1)(0)
    desc = MRLaunchDesc()
    desc.pipeline = pipeline
    desc.buffers = buffers_arr
    desc.buffer_offsets = offsets_arr
    desc.buffer_count = 1
    desc.scalar_count = 0
    desc.threadgroup_memory_count = 0
    desc.grid_x, desc.grid_y, desc.grid_z = n, 1, 1
    desc.threadgroup_x, desc.threadgroup_y, desc.threadgroup_z = n, 1, 1
    err = ctypes.c_char_p()
    status = lib.mr_dispatch(ctypes.byref(desc), ctypes.byref(err))
    return status, err


def _dispatch_async(lib, desc):
    """One launch in flight: mr_batch_create, mr_batch_add, mr_batch_commit.
    On failure the batch is released and the returned handle is null."""
    batch = ctypes.c_void_p()
    err = ctypes.c_char_p()
    status = lib.mr_batch_create(ctypes.byref(batch), ctypes.byref(err))
    if status == MR_OK:
        status = lib.mr_batch_add(batch, ctypes.byref(desc), ctypes.byref(err))
    if status == MR_OK:
        status = lib.mr_batch_commit(batch, ctypes.byref(err))
    if status != MR_OK and batch.value:
        lib.mr_release_batch(batch)
        batch = ctypes.c_void_p()
    return status, batch, err


def test_device_info_matches_the_python_binding(lib):
    info = MRDeviceInfo()
    err = ctypes.c_char_p()
    assert lib.mr_device_info(ctypes.byref(info), ctypes.byref(err)) == MR_OK, err.value

    expected = mr.device_info()
    for name, *_ in MRDeviceInfo._fields_:
        key = "unified_memory" if name == "has_unified_memory" else name
        assert getattr(info, name) == expected[key], name

    assert lib.mr_device_info(None, ctypes.byref(err)) == MR_ERROR_INVALID_ARGUMENT
    assert err.value is not None
    assert b"out_info is null" in err.value
    lib.mr_free_error_message(err)


def test_pipeline_info_reports_the_simdgroup_width_and_kernel_limits(lib):
    source = b"""
    #include <metal_stdlib>
    using namespace metal;

    kernel void staged(device float* buf [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
        threadgroup float scratch[64];
        scratch[tid % 64] = buf[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = scratch[(tid + 1) % 64];
    }
    """
    status, library, err = _compile(lib, source)
    assert status == MR_OK, err.value
    status, pipeline, err = _get_pipeline(lib, library, b"staged")
    assert status == MR_OK, err.value

    info = MRPipelineInfo()
    err = ctypes.c_char_p()
    status = lib.mr_pipeline_info(pipeline, ctypes.byref(info), ctypes.byref(err))
    assert status == MR_OK, err.value

    kernel = mr.Kernel(source.decode(), "staged")
    assert info.thread_execution_width == kernel.thread_execution_width
    assert info.max_threads_per_threadgroup == kernel.max_threads_per_threadgroup
    assert (
        info.static_threadgroup_memory_length == kernel.static_threadgroup_memory_length
    )
    assert info.static_threadgroup_memory_length >= 64 * 4

    status = lib.mr_pipeline_info(None, ctypes.byref(info), ctypes.byref(err))
    assert status == MR_ERROR_INVALID_ARGUMENT
    assert err.value is not None
    assert b"pipeline is null" in err.value
    lib.mr_free_error_message(err)

    lib.mr_release_pipeline(pipeline)
    lib.mr_release_library(library)


def test_compile_and_dispatch_round_trip_with_a_misaligned_buffer(lib):
    """A plain numpy allocation isn't page-aligned: exercises whichever
    wrap path mr_wrap_buffer picks for it (page-rounded zero-copy or, if
    that range isn't safely mappable, the owned-copy fallback); either
    way mr_buffer_flush_to must leave `array` correct."""
    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value

    status, pipeline, err = _get_pipeline(lib, library, b"add_one")
    assert status == MR_OK, err.value

    array = np.arange(16, dtype=np.float32)
    ptr = array.ctypes.data_as(ctypes.c_void_p)

    err = ctypes.c_char_p()
    buffer = ctypes.c_void_p()
    status = lib.mr_wrap_buffer(
        ptr, array.nbytes, ctypes.byref(buffer), ctypes.byref(err)
    )
    assert status == MR_OK, err.value

    status, err = _dispatch_add_one(lib, pipeline, buffer, 16)
    assert status == MR_OK, err.value

    err = ctypes.c_char_p()
    status = lib.mr_buffer_flush_to(buffer, ctypes.byref(err))
    assert status == MR_OK, err.value

    assert np.array_equal(array, np.arange(16, dtype=np.float32) + 1.0)

    lib.mr_release_buffer(buffer)
    lib.mr_release_pipeline(pipeline)
    lib.mr_release_library(library)


def test_dispatch_writes_are_visible_without_flush_for_a_page_rounded_buffer(lib):
    """Proves the page-rounded wrap is actually zero-copy, not merely
    error-free: dispatches into a buffer with a realistic (64-byte,
    XLA-style) but non-page-aligned offset inside a page-aligned mmap
    region, then reads the array back *without* calling
    mr_buffer_flush_to. Only true memory aliasing makes that visible."""
    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value

    status, pipeline, err = _get_pipeline(lib, library, b"add_one")
    assert status == MR_OK, err.value

    region = mmap.mmap(-1, mmap.PAGESIZE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(region))
    assert base % mmap.PAGESIZE == 0
    offset = 64  # SIMD-width aligned, deliberately not page-aligned
    n = 16
    array = np.frombuffer(region, dtype=np.float32, count=n, offset=offset)
    array[:] = np.arange(n, dtype=np.float32)
    ptr = ctypes.c_void_p(base + offset)

    err = ctypes.c_char_p()
    buffer = ctypes.c_void_p()
    status = lib.mr_wrap_buffer(
        ptr, array.nbytes, ctypes.byref(buffer), ctypes.byref(err)
    )
    assert status == MR_OK, err.value

    status, err = _dispatch_add_one(lib, pipeline, buffer, n)
    assert status == MR_OK, err.value

    # Deliberately no mr_buffer_flush_to call here.
    assert np.array_equal(array, np.arange(n, dtype=np.float32) + 1.0)

    lib.mr_release_buffer(buffer)
    lib.mr_release_pipeline(pipeline)
    lib.mr_release_library(library)


def test_compile_and_dispatch_round_trip_with_a_page_aligned_buffer(lib):
    """An anonymous mmap is page-aligned by construction: exercises the
    zero-copy wrap path."""
    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value

    status, pipeline, err = _get_pipeline(lib, library, b"add_one")
    assert status == MR_OK, err.value

    size = mmap.PAGESIZE
    region = mmap.mmap(-1, size)
    array = np.frombuffer(region, dtype=np.float32, count=16)
    array[:] = np.arange(16, dtype=np.float32)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(region))
    assert addr % mmap.PAGESIZE == 0

    err = ctypes.c_char_p()
    buffer = ctypes.c_void_p()
    status = lib.mr_wrap_buffer(
        ctypes.c_void_p(addr), size, ctypes.byref(buffer), ctypes.byref(err)
    )
    assert status == MR_OK, err.value

    status, err = _dispatch_add_one(lib, pipeline, buffer, 16)
    assert status == MR_OK, err.value

    err = ctypes.c_char_p()
    status = lib.mr_buffer_flush_to(buffer, ctypes.byref(err))
    assert status == MR_OK, err.value

    assert np.array_equal(array, np.arange(16, dtype=np.float32) + 1.0)

    lib.mr_release_buffer(buffer)
    lib.mr_release_pipeline(pipeline)
    lib.mr_release_library(library)


def test_invalid_msl_returns_compile_error_status(lib):
    bad_source = b"this is not valid msl {{{"
    status, _, err = _compile(lib, bad_source)
    assert status == MR_ERROR_COMPILE
    assert err.value
    lib.mr_free_error_message(err)


def test_missing_function_returns_function_not_found_status(lib):
    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value

    status, _, err = _get_pipeline(lib, library, b"no_such_kernel")
    assert status == MR_ERROR_FUNCTION_NOT_FOUND
    assert err.value
    lib.mr_free_error_message(err)
    lib.mr_release_library(library)


def test_non_utf8_strings_return_invalid_argument_instead_of_aborting(lib):
    """Metal asserts on the nil NSString that invalid UTF-8 converts to,
    which would abort the host process."""
    status, _, err = _compile(lib, b"#include <metal_stdlib>\n// \xff\n")
    assert status == MR_ERROR_INVALID_ARGUMENT
    assert b"MSL source is not valid UTF-8" in err.value
    lib.mr_free_error_message(err)

    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value
    status, _, err = _get_pipeline(lib, library, b"add_one\xff")
    assert status == MR_ERROR_INVALID_ARGUMENT
    assert b"function name is not valid UTF-8" in err.value
    lib.mr_free_error_message(err)
    lib.mr_release_library(library)


def test_embedded_nul_in_source_is_rejected_rather_than_truncated(lib):
    """mr_compile_library takes a length, so a NUL is part of the source."""
    status, _, err = _compile(lib, _ADD_ONE_SOURCE + b"\0trailing")
    assert status == MR_ERROR_INVALID_ARGUMENT
    assert b"NUL" in err.value
    lib.mr_free_error_message(err)


def test_repeated_compile_and_release_does_not_crash(lib):
    for _ in range(50):
        status, library, err = _compile(lib, _ADD_ONE_SOURCE)
        assert status == MR_OK, err.value
        status, pipeline, err = _get_pipeline(lib, library, b"add_one")
        assert status == MR_OK, err.value
        lib.mr_release_pipeline(pipeline)
        lib.mr_release_library(library)


def test_concurrent_dispatch_against_one_shared_pipeline_does_not_corrupt(lib):
    """XLA's CPU backend runs FFI handlers on its own compute thread pool
    (xla/ffi/api/c_api.h), with no trait to opt out of concurrent calls, so
    a real handler backing mr_dispatch has to survive many threads racing
    mr_get_pipeline on one shared MRLibrary and dispatching through the
    resulting MRPipeline at once. Each thread wraps and dispatches into its
    own buffer; correctness of the readback is what actually proves no
    shared cache/state got corrupted, not just the absence of a crash."""
    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value

    n_threads = 24
    n_iters = 20
    barrier = threading.Barrier(n_threads)
    errors: list[tuple[int, str]] = []
    errors_lock = threading.Lock()

    def worker(tid: int) -> None:
        try:
            barrier.wait()
            for it in range(n_iters):
                status, pipeline, err = _get_pipeline(lib, library, b"add_one")
                assert status == MR_OK, err.value

                n = 11 + tid
                array = np.arange(n, dtype=np.float32)
                ptr = array.ctypes.data_as(ctypes.c_void_p)

                err = ctypes.c_char_p()
                buffer = ctypes.c_void_p()
                status = lib.mr_wrap_buffer(
                    ptr, array.nbytes, ctypes.byref(buffer), ctypes.byref(err)
                )
                assert status == MR_OK, err.value

                status, err = _dispatch_add_one(lib, pipeline, buffer, n)
                assert status == MR_OK, err.value

                err = ctypes.c_char_p()
                status = lib.mr_buffer_flush_to(buffer, ctypes.byref(err))
                assert status == MR_OK, err.value

                expect = np.arange(n, dtype=np.float32) + 1.0
                if not np.array_equal(array, expect):
                    raise AssertionError(
                        f"tid={tid} it={it}: got {array[:5]}, want {expect[:5]}"
                    )

                lib.mr_release_buffer(buffer)
                lib.mr_release_pipeline(pipeline)
        except Exception as e:  # noqa: BLE001 - collected and re-raised on the main thread
            with errors_lock:
                errors.append((tid, repr(e)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lib.mr_release_library(library)

    assert not errors, errors


def test_async_dispatch_overlaps_and_offsets_partition_one_buffer(lib):
    """Several in-flight batches, each aimed at a different offset of the
    same wrapped buffer, must all land."""
    n_per_launch, n_launches = 256, 8
    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value
    status, pipeline, err = _get_pipeline(lib, library, b"add_one")
    assert status == MR_OK, err.value

    data = np.arange(n_per_launch * n_launches, dtype=np.float32)
    buffer = ctypes.c_void_p()
    err = ctypes.c_char_p()
    status = lib.mr_wrap_buffer(
        data.ctypes.data_as(ctypes.c_void_p),
        data.nbytes,
        ctypes.byref(buffer),
        ctypes.byref(err),
    )
    assert status == MR_OK, err.value

    batches = []
    for launch_index in range(n_launches):
        buffers_arr = (ctypes.c_void_p * 1)(buffer)
        offsets_arr = (ctypes.c_size_t * 1)(launch_index * n_per_launch * 4)
        desc = MRLaunchDesc()
        desc.pipeline = pipeline
        desc.buffers = buffers_arr
        desc.buffer_offsets = offsets_arr
        desc.buffer_count = 1
        desc.scalar_count = 0
        desc.threadgroup_memory_count = 0
        desc.grid_x, desc.grid_y, desc.grid_z = n_per_launch, 1, 1
        desc.threadgroup_x, desc.threadgroup_y, desc.threadgroup_z = 0, 0, 0
        status, batch, err = _dispatch_async(lib, desc)
        assert status == MR_OK, err.value
        batches.append(batch)

    for batch in batches:
        err = ctypes.c_char_p()
        assert lib.mr_batch_wait(batch, ctypes.byref(err)) == MR_OK, err.value
        lib.mr_release_batch(batch)

    err = ctypes.c_char_p()
    assert lib.mr_buffer_flush_to(buffer, ctypes.byref(err)) == MR_OK, err.value
    np.testing.assert_array_equal(
        data, np.arange(n_per_launch * n_launches, dtype=np.float32) + 1.0
    )

    lib.mr_release_buffer(buffer)
    lib.mr_release_pipeline(pipeline)
    lib.mr_release_library(library)


@pytest.mark.parametrize("async_dispatch", [False, True])
@pytest.mark.parametrize("offset", [4, 64, 2**64 - 64])
def test_dispatch_rejects_offsets_outside_logical_wrapping(lib, async_dispatch, offset):
    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value
    status, pipeline, err = _get_pipeline(lib, library, b"add_one")
    assert status == MR_OK, err.value
    buffer = ctypes.c_void_p()
    batch = ctypes.c_void_p()
    with mmap.mmap(-1, mmap.PAGESIZE) as region:
        data = np.frombuffer(region, dtype=np.float32)
        data[:] = 10
        try:
            # The logical allocation starts inside the page. The huge offset
            # used to wrap back to the page's beginning when 64 was added.
            status = lib.mr_wrap_buffer(
                data.ctypes.data + 64, 4, ctypes.byref(buffer), ctypes.byref(err)
            )
            assert status == MR_OK, err.value
            desc = MRLaunchDesc()
            desc.pipeline = pipeline
            desc.buffers = (ctypes.c_void_p * 1)(buffer)
            desc.buffer_offsets = (ctypes.c_size_t * 1)(offset)
            desc.buffer_count = 1
            desc.grid_x = desc.grid_y = desc.grid_z = 1
            desc.threadgroup_x = desc.threadgroup_y = desc.threadgroup_z = 1
            if async_dispatch:
                status, batch, err = _dispatch_async(lib, desc)
            else:
                status = lib.mr_dispatch(ctypes.byref(desc), ctypes.byref(err))
            assert status == 5, err.value
            assert b"logical buffer of 4 bytes" in err.value
            assert not batch.value
            np.testing.assert_array_equal(
                data, np.full(data.shape, 10, dtype=np.float32)
            )
            lib.mr_free_error_message(err)
            err = ctypes.c_char_p()
            # Offset zero remains valid after the rejected launch.
            status, err = _dispatch_add_one(lib, pipeline, buffer, 1)
            assert status == MR_OK, err.value
            assert data[16] == 11
        finally:
            if batch.value:
                lib.mr_batch_wait(batch, ctypes.byref(err))
                lib.mr_release_batch(batch)
            lib.mr_release_buffer(buffer)
            lib.mr_release_pipeline(pipeline)
            lib.mr_release_library(library)
            del data


@pytest.mark.parametrize(
    "ptr, size", [(1, 2**64 - 1), (2**64 - 16, 32), (2**64 - mmap.PAGESIZE, 1)]
)
def test_wrap_rejects_unrepresentable_memory_ranges(lib, ptr, size):
    buffer = ctypes.c_void_p()
    err = ctypes.c_char_p()
    status = lib.mr_wrap_buffer(ptr, size, ctypes.byref(buffer), ctypes.byref(err))
    assert status == 5, err.value
    assert not buffer.value
    assert err.value and b"overflows" in err.value
    lib.mr_free_error_message(err)


def test_zero_length_wrap_still_accepts_zero_offset(lib):
    source = b"kernel void noop() {}"
    status, library, err = _compile(lib, source)
    assert status == MR_OK, err.value
    status, pipeline, err = _get_pipeline(lib, library, b"noop")
    assert status == MR_OK, err.value
    buffer = ctypes.c_void_p()
    assert lib.mr_wrap_buffer(None, 0, ctypes.byref(buffer), ctypes.byref(err)) == MR_OK
    try:
        status, err = _dispatch_add_one(lib, pipeline, buffer, 1)
        assert status == MR_OK, err.value
    finally:
        lib.mr_release_buffer(buffer)
        lib.mr_release_pipeline(pipeline)
        lib.mr_release_library(library)


def test_batch_add_encodes_many_launches_into_one_command_buffer(lib):
    """mr_batch_create/add/commit/wait: the descriptor is copied on add, so
    one descriptor whose offsets are rewritten between adds partitions a
    buffer exactly like separate in-flight batches would."""
    n_per_launch, n_launches = 256, 16
    status, library, err = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK, err.value
    status, pipeline, err = _get_pipeline(lib, library, b"add_one")
    assert status == MR_OK, err.value

    data = np.arange(n_per_launch * n_launches, dtype=np.float32)
    buffer = ctypes.c_void_p()
    err = ctypes.c_char_p()
    status = lib.mr_wrap_buffer(
        data.ctypes.data_as(ctypes.c_void_p),
        data.nbytes,
        ctypes.byref(buffer),
        ctypes.byref(err),
    )
    assert status == MR_OK, err.value

    buffers_arr = (ctypes.c_void_p * 1)(buffer)
    offsets_arr = (ctypes.c_size_t * 1)(0)
    desc = MRLaunchDesc()
    desc.pipeline = pipeline
    desc.buffers = buffers_arr
    desc.buffer_offsets = offsets_arr
    desc.buffer_count = 1
    desc.scalar_count = 0
    desc.threadgroup_memory_count = 0
    desc.grid_x, desc.grid_y, desc.grid_z = n_per_launch, 1, 1
    desc.threadgroup_x, desc.threadgroup_y, desc.threadgroup_z = 0, 0, 0

    batch = ctypes.c_void_p()
    err = ctypes.c_char_p()
    assert lib.mr_batch_create(ctypes.byref(batch), ctypes.byref(err)) == MR_OK, (
        err.value
    )
    for launch_index in range(n_launches):
        offsets_arr[0] = launch_index * n_per_launch * 4
        err = ctypes.c_char_p()
        assert (
            lib.mr_batch_add(batch, ctypes.byref(desc), ctypes.byref(err)) == MR_OK
        ), err.value
    err = ctypes.c_char_p()
    assert lib.mr_batch_commit(batch, ctypes.byref(err)) == MR_OK, err.value
    err = ctypes.c_char_p()
    assert lib.mr_batch_wait(batch, ctypes.byref(err)) == MR_OK, err.value
    lib.mr_release_batch(batch)

    err = ctypes.c_char_p()
    assert lib.mr_buffer_flush_to(buffer, ctypes.byref(err)) == MR_OK, err.value
    np.testing.assert_array_equal(
        data, np.arange(n_per_launch * n_launches, dtype=np.float32) + 1.0
    )
    lib.mr_release_buffer(buffer)

    err = ctypes.c_char_p()
    assert lib.mr_batch_add(None, ctypes.byref(desc), ctypes.byref(err)) != MR_OK
    assert err.value is not None
    assert b"batch is null" in err.value
    lib.mr_free_error_message(err)


def test_owned_buffer_reuse(lib):
    status, library, _ = _compile(lib, _ADD_ONE_SOURCE)
    assert status == MR_OK
    buffer = ctypes.c_void_p()
    pipeline = ctypes.c_void_p()
    try:
        status, pipeline, _ = _get_pipeline(lib, library, b"add_one")
        assert status == MR_OK
        assert lib.mr_buffer_alloc(64, ctypes.byref(buffer), None) == MR_OK
        assert lib.mr_buffer_size(buffer) == 64
        data = (ctypes.c_float * 16).from_address(lib.mr_buffer_contents(buffer))
        data[:] = range(16)
        for _ in range(2):
            assert _dispatch_add_one(lib, pipeline, buffer, 16)[0] == MR_OK
        assert data[:] == list(range(2, 18))
    finally:
        lib.mr_release_buffer(buffer)
        lib.mr_release_pipeline(pipeline)
        lib.mr_release_library(library)


def test_owned_buffer_empty_and_null(lib):
    assert lib.mr_buffer_alloc(1, None, None) == MR_ERROR_INVALID_ARGUMENT
    assert lib.mr_buffer_contents(None) is None
    assert lib.mr_buffer_size(None) == 0
    buffer = ctypes.c_void_p()
    assert lib.mr_buffer_alloc(0, ctypes.byref(buffer), None) == MR_OK
    try:
        assert lib.mr_buffer_size(buffer) == 0
    finally:
        lib.mr_release_buffer(buffer)


class MRBindings(ctypes.Structure):
    _fields_ = [*MRLaunchDesc._fields_[1:5], MRLaunchDesc._fields_[6]]


def test_plan_validates_before_encoding_and_rebinds(lib):
    ptr = ctypes.c_void_p
    size = ctypes.c_size_t
    lib.mr_plan_create.argtypes = [
        ctypes.POINTER(MRLaunchDesc),
        size,
        ctypes.POINTER(ptr),
        ptr,
    ]
    lib.mr_batch_add_plan.argtypes = [ptr, ptr, ctypes.POINTER(MRBindings), size, ptr]
    lib.mr_release_plan.argtypes = [ptr]
    source = b"""
    #include <metal_stdlib>
    using namespace metal;
    kernel void add(device float* y [[buffer(0)]], constant float& x [[buffer(1)]]) {
        y[0] += x;
    }
    """
    status, library, _ = _compile(lib, source)
    assert status == MR_OK
    status, pipeline, _ = _get_pipeline(lib, library, b"add")
    assert status == MR_OK
    plan, batch, buf = ptr(), ptr(), ptr()
    try:
        assert lib.mr_buffer_alloc(32, ctypes.byref(buf), None) == MR_OK
        data = (ctypes.c_float * 8).from_address(lib.mr_buffer_contents(buf))
        data[:] = [0] * 8
        value = ctypes.c_float(2)
        buffers = (ptr * 1)(buf)
        offsets = (size * 1)(0)
        scalars = (ptr * 1)(ctypes.addressof(value))
        desc = MRLaunchDesc(pipeline, buffers, offsets, 1, scalars, (size * 1)(4), 1)
        desc.grid_x = desc.grid_y = desc.grid_z = 1
        seq = (MRLaunchDesc * 2)(desc, desc)
        assert lib.mr_plan_create(seq, 2, ctypes.byref(plan), None) == MR_OK
        lib.mr_release_pipeline(pipeline)
        pipeline = ptr()
        args = (MRBindings * 2)(
            MRBindings(buffers, offsets, 1, scalars, 1),
            MRBindings(buffers, (size * 1)(32), 1, scalars, 1),
        )
        assert lib.mr_batch_create(ctypes.byref(batch), None) == MR_OK
        assert (
            lib.mr_batch_add_plan(batch, plan, args, 2, None)
            == MR_ERROR_INVALID_ARGUMENT
        )
        args[1].buffer_offsets[0] = 16
        assert lib.mr_batch_add_plan(batch, plan, args, 2, None) == MR_OK
        value.value = 3
        offsets[0] = 16
        assert lib.mr_batch_add_plan(batch, plan, args, 2, None) == MR_OK
        assert lib.mr_batch_wait(batch, None) == MR_OK
        assert lib.mr_batch_add_plan(batch, plan, args, 2, None) != MR_OK
        assert data[:] == [2, 0, 0, 0, 8, 0, 0, 0]
    finally:
        lib.mr_release_batch(batch)
        lib.mr_release_plan(plan)
        lib.mr_release_buffer(buf)
        lib.mr_release_pipeline(pipeline)
        lib.mr_release_library(library)


def test_pool_arena_and_completion(lib):
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    lib.mr_pool_create.argtypes = [size, ptr, ptr]
    lib.mr_pool_acquire.argtypes = [ptr, size, ptr, ptr]
    lib.mr_release_pool.argtypes = [ptr]
    lib.mr_pool_stats.argtypes = [ptr, ptr, ptr]
    lib.mr_arena_reserve.argtypes = [ptr, size, size, ptr, ptr, ptr]
    lib.mr_batch_recycle.argtypes = [ptr, ptr, ptr]
    pool, batch, buf = ptr(), ptr(), ptr()
    stats = (size * 5)()
    assert lib.mr_pool_create(512, ctypes.byref(pool), None) == 0
    assert lib.mr_pool_acquire(pool, 400, ctypes.byref(buf), None) == 0
    pos, off = size(3), size()
    assert (
        lib.mr_arena_reserve(buf, 32, 16, ctypes.byref(pos), ctypes.byref(off), None)
        == 0
    )
    assert (pos.value, off.value) == (48, 16)
    assert (
        lib.mr_arena_reserve(buf, 353, 16, ctypes.byref(pos), ctypes.byref(off), None)
        == 5
    )
    assert pos.value == 48
    assert lib.mr_batch_create(ctypes.byref(batch), None) == 0
    assert lib.mr_batch_recycle(batch, buf, None) == 0
    assert lib.mr_pool_stats(pool, stats, None) == 0
    assert stats[:] == [1, 0, 512, 512, 0]
    assert lib.mr_batch_wait(batch, None) == 0
    lib.mr_release_batch(batch)
    assert lib.mr_pool_acquire(pool, 300, ctypes.byref(buf), None) == 0
    assert lib.mr_buffer_size(buf) == 300
    lib.mr_release_buffer(buf)
    assert lib.mr_pool_acquire(pool, 128, ctypes.byref(buf), None) == 0
    lib.mr_release_buffer(buf)
    assert lib.mr_pool_stats(pool, stats, None) == 0
    assert stats[:] == [2, 1, 0, 512, 256]
    lib.mr_release_pool(pool)


def test_shared_compilation_cache(lib):
    from concurrent.futures import ThreadPoolExecutor

    class Stats(ctypes.Structure):
        _fields_ = [(k, ctypes.c_size_t) for k in ("hits", "builds", "joined")] + [
            ("seconds", ctypes.c_double)
        ]

    lib.mr_cache_stats.argtypes = [ctypes.c_void_p] * 3
    mr.clear_library_cache()
    before = Stats()
    assert lib.mr_cache_stats(None, ctypes.byref(before), None) == 0

    def build(_):
        status, library, _ = _compile(lib, _ADD_ONE_SOURCE)
        assert status == 0
        status, pipeline, _ = _get_pipeline(lib, library, b"add_one")
        assert status == 0
        lib.mr_release_pipeline(pipeline)
        return library

    with ThreadPoolExecutor(8) as executor:
        handles = list(executor.map(build, range(16)))
    try:
        stats = Stats()
        assert lib.mr_cache_stats(None, ctypes.byref(stats), None) == 0
        assert stats.builds == before.builds + 1
        assert lib.mr_cache_stats(handles[0], ctypes.byref(stats), None) == 0
        assert stats.builds == 1
        assert stats.hits + stats.joined == 15
    finally:
        for handle in handles:
            lib.mr_release_library(handle)


def test_batch_completion_after_release(lib):
    ptr = ctypes.c_void_p
    cb = ctypes.CFUNCTYPE(None, ctypes.c_int, ptr)
    lib.mr_batch_on_complete.argtypes = [ptr, cb, ptr, ptr]
    lib.mr_batch_poll.argtypes = [ptr, ptr, ptr]
    batch, done = ptr(), ctypes.c_int(-1)
    event = threading.Event()
    results = []

    @cb
    def callback(status, ctx):
        results.append((status, ctx))
        event.set()

    assert lib.mr_batch_create(ctypes.byref(batch), None) == 0
    assert lib.mr_batch_poll(batch, ctypes.byref(done), None) == 0 and not done.value
    assert lib.mr_batch_on_complete(batch, callback, 17, None) == 0
    assert lib.mr_batch_commit(batch, None) == 0
    lib.mr_release_batch(batch)
    assert event.wait(5)
    assert results == [(0, 17)]


def test_poll_after_completion_and_rejected_recycle(lib):
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    lib.mr_pool_create.argtypes = [size, ptr, ptr]
    lib.mr_pool_acquire.argtypes = [ptr, size, ptr, ptr]
    lib.mr_release_pool.argtypes = [ptr]
    lib.mr_batch_recycle.argtypes = [ptr, ptr, ptr]
    lib.mr_batch_poll.argtypes = [ptr, ptr, ptr]
    batch, buf, pool, done = ptr(), ptr(), ptr(), ctypes.c_int()
    assert lib.mr_batch_create(ctypes.byref(batch), None) == 0
    assert lib.mr_pool_create(512, ctypes.byref(pool), None) == 0
    assert lib.mr_pool_acquire(pool, 300, ctypes.byref(buf), None) == 0
    lib.mr_release_pool(pool)
    assert lib.mr_batch_wait(batch, None) == 0
    assert lib.mr_batch_poll(batch, ctypes.byref(done), None) == 0 and done.value == 1
    assert lib.mr_batch_recycle(batch, buf, None) != 0
    assert lib.mr_buffer_size(buf) == 300
    lib.mr_release_buffer(buf)
    lib.mr_release_batch(batch)


def test_tune_shape_c(lib):
    ptr = ctypes.c_void_p
    lib.mr_tune_shape.argtypes = [ptr, ptr, ptr]
    src = b"""
    #include <metal_stdlib>
    using namespace metal;
    kernel void fill(device uint* out [[buffer(0)]], uint2 i [[thread_position_in_grid]]) {
        out[i.y * 32 + i.x] = i.y * 32 + i.x;
    }
    """
    status, library, _ = _compile(lib, src)
    assert status == 0
    status, pipeline, _ = _get_pipeline(lib, library, b"fill")
    assert status == 0
    buf = ptr()
    try:
        assert lib.mr_buffer_alloc(4096, ctypes.byref(buf), None) == 0
        desc = MRLaunchDesc(pipeline, (ptr * 1)(buf), (ctypes.c_size_t * 1)(0), 1)
        desc.grid_x, desc.grid_y, desc.grid_z = 32, 32, 1
        shape = (ctypes.c_size_t * 3)()
        assert lib.mr_tune_shape(ctypes.byref(desc), shape, None) == 0
        assert min(shape) > 0 and shape[2] == 1
        data = (ctypes.c_uint32 * 1024).from_address(lib.mr_buffer_contents(buf))
        assert data[:] == list(range(1024))
    finally:
        lib.mr_release_buffer(buf)
        lib.mr_release_pipeline(pipeline)
        lib.mr_release_library(library)


def test_pool_retains_nested_views(lib):
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    lib.mr_pool_create.argtypes = [size, ptr, ptr]
    lib.mr_pool_acquire.argtypes = [ptr, size, ptr, ptr]
    lib.mr_release_pool.argtypes = [ptr]
    lib.mr_buffer_view.argtypes = [ptr, size, size, ptr, ptr]
    pool, root, a, b, other = (ptr() for _ in range(5))
    assert lib.mr_pool_create(512, ctypes.byref(pool), None) == 0
    assert lib.mr_pool_acquire(pool, 400, ctypes.byref(root), None) == 0
    start = lib.mr_buffer_contents(root)
    assert lib.mr_buffer_view(root, 16, 32, ctypes.byref(a), None) == 0
    assert lib.mr_buffer_view(a, 16, 17, ctypes.byref(b), None) == 5
    assert lib.mr_buffer_view(a, 16, 16, ctypes.byref(b), None) == 0
    lib.mr_release_buffer(root)
    lib.mr_release_buffer(a)
    assert lib.mr_pool_acquire(pool, 400, ctypes.byref(other), None) == 0
    assert lib.mr_buffer_contents(other) != start
    assert lib.mr_buffer_contents(b) == start + 32
    lib.mr_release_buffer(other)
    lib.mr_release_buffer(b)
    lib.mr_release_pool(pool)


def test_blit_ranges(lib):
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    lib.mr_batch_copy.argtypes = [ptr, ptr, size, ptr, size, size, ptr]
    lib.mr_batch_fill.argtypes = [ptr, ptr, size, size, ctypes.c_uint8, ptr]
    buf, batch = ptr(), ptr()
    assert lib.mr_buffer_alloc(32, ctypes.byref(buf), None) == 0
    assert lib.mr_batch_create(ctypes.byref(batch), None) == 0
    try:
        assert lib.mr_batch_fill(batch, buf, 0, 32, 0, None) == 0
        assert lib.mr_batch_fill(batch, buf, 4, 8, 42, None) == 0
        assert lib.mr_batch_copy(batch, buf, 4, buf, 20, 8, None) == 0
        assert lib.mr_batch_copy(batch, buf, 4, buf, 8, 8, None) == 5
        assert lib.mr_batch_fill(batch, buf, 31, 2, 0, None) == 5
        assert lib.mr_batch_wait(batch, None) == 0
        assert (
            ctypes.string_at(lib.mr_buffer_contents(buf), 32)
            == (bytes(4) + bytes([42]) * 8 + bytes(4)) * 2
        )
    finally:
        lib.mr_release_batch(batch)
        lib.mr_release_buffer(buf)
