"""Steady-state C ABI overhead including ctypes, and Python plan replay."""

import ctypes as c
from pathlib import Path

import mew

from metal_runtime import c_api

lib = c.CDLL(str(Path(c_api.library_dir()) / "libmetal_runtime.dylib"))
ptr, size = c.c_void_p, c.c_size_t


@mew.parametrize(
    [{"pooled": p} for p in (False, True)], ids=["fresh", "pool"], use_real_time=True
)
def bench_scratch(state: mew.State, pooled: bool) -> None:
    lib.mr_buffer_alloc.argtypes = [size, ptr, ptr]
    lib.mr_release_buffer.argtypes = [ptr]
    lib.mr_pool_create.argtypes = [size, ptr, ptr]
    lib.mr_pool_acquire.argtypes = [ptr, size, ptr, ptr]
    lib.mr_release_pool.argtypes = [ptr]
    pool, buf = ptr(), ptr()
    n = 1 << 20
    if lib.mr_pool_create(n, c.byref(pool), None):
        raise RuntimeError("pool creation failed")
    alloc = lib.mr_pool_acquire if pooled else lib.mr_buffer_alloc
    args = (n, c.byref(buf), None)
    if pooled:
        args = (pool, *args)
    try:
        for _ in state:
            if alloc(*args):
                raise RuntimeError("allocation failed")
            lib.mr_release_buffer(buf)
    finally:
        lib.mr_release_pool(pool)


@mew.benchmark(use_real_time=True)
def bench_compile_c(state: mew.State) -> None:
    src = b"#include <metal_stdlib>\nkernel void k(device float *a [[buffer(0)]]){a[0]+=1;}"
    lib.mr_compile_library.argtypes = [c.c_char_p, size, c.c_int, ptr, ptr]
    lib.mr_get_pipeline.argtypes = [ptr, c.c_char_p, ptr, ptr]
    lib.mr_release_library.argtypes = [ptr]
    lib.mr_release_pipeline.argtypes = [ptr]
    library, pipeline = ptr(), ptr()
    for _ in state:
        if lib.mr_compile_library(src, len(src), 2, c.byref(library), None):
            raise RuntimeError("compile failed")
        if lib.mr_get_pipeline(library, b"k", c.byref(pipeline), None):
            raise RuntimeError("pipeline failed")
        lib.mr_release_pipeline(pipeline)
        lib.mr_release_library(library)


@mew.parametrize(
    [{"plan": p} for p in (False, True)], ids=["ordinary", "plan"], use_real_time=True
)
def bench_plan(state: mew.State, plan: bool) -> None:
    import metal_runtime as mr

    source = "#include <metal_stdlib>\nkernel void k(device float *a [[buffer(0)]]){a[0]+=1;}"
    kernel, buf = mr.Kernel(source, "k"), mr.Buffer.zeros([1])
    seq = mr.Plan()
    for _ in range(64):
        seq.add(kernel, 1, buffers=[buf])
    for n in state.batches(256):
        batch = mr.Batch()
        if plan:
            for _ in range(n // 64):
                batch.add_plan(seq)
        else:
            for _ in range(n):
                batch.add(kernel, 1, buffers=[buf])


@mew.parametrize(
    [{"changing": p} for p in (False, True)],
    ids=["fixed", "changing"],
    use_real_time=True,
)
def bench_scalar_values(state: mew.State, changing: bool) -> None:
    import numpy as np

    import metal_runtime as mr

    src = """#include <metal_stdlib>
    kernel void k(device float* a [[buffer(0)]],constant float& b [[buffer(1)]],
                  constant float& c [[buffer(2)]],constant float& d [[buffer(3)]],
                  constant float& e [[buffer(4)]]) {a[0]+=b+c+d+e;}"""
    kernel, buf = mr.Kernel(src, "k"), mr.Buffer.zeros([1])
    values = [[np.float32(v)] * 4 for v in (1, 2)]
    for n in state.batches(256):
        batch = mr.Batch()
        for i in range(n):
            batch.add(kernel, 1, buffers=[buf], scalars=values[i & int(changing)])


@mew.parametrize(
    [{"changing": p} for p in (False, True)],
    ids=["fixed", "changing"],
    use_real_time=True,
)
def bench_plan_buffers(state: mew.State, changing: bool) -> None:
    import metal_runtime as mr

    params = ", ".join(f"device float* a{i} [[buffer({i})]]" for i in range(8))
    terms = "+".join(f"a{i}[0]" for i in range(8))
    src = f"#include <metal_stdlib>\nkernel void k({params}){{a0[0]={terms};}}"
    kernel = mr.Kernel(src, "k")
    sets = [[mr.Buffer.zeros([1]) for _ in range(8)] for _ in range(2)]
    seq = mr.Plan()
    for i in range(64):
        seq.add(kernel, 1, buffers=sets[i & int(changing)])
    for n in state.batches(256):
        batch = mr.Batch()
        for _ in range(n // 64):
            batch.add_plan(seq)


@mew.parametrize(
    [
        {"rank": r, "mode": m}
        for r in (2, 3)
        for m in ("default", "tuned", "lookup", "search")
    ],
    ids=[f"{r}d-{m}" for r in (2, 3) for m in ("default", "tuned", "lookup", "search")],
    use_real_time=True,
)
def bench_shape(state: mew.State, rank: int, mode: str) -> None:
    import tempfile

    import numpy as np

    import metal_runtime as mr

    source = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void map_nd(device float* out [[buffer(0)]], uint3 i [[thread_position_in_grid]],
                       uint3 n [[threads_per_grid]]) {
        uint j = (i.z * n.y + i.y) * n.x + i.x;
        out[j] = sqrt(float(j));
    }
    """
    grid = (256, 256) if rank == 2 else (64, 32, 32)
    k = mr.Kernel(source, "map_nd")
    out = mr.Buffer.zeros([65536])
    with tempfile.TemporaryDirectory() as path:
        group = mr.tune_cached(k, grid, [out], directory=path, key="map-v1")
        np.testing.assert_allclose(out.to_numpy(), np.sqrt(np.arange(65536)), rtol=2e-6)
        if mode == "lookup":
            for _ in state:
                mr.tune_cached(k, grid, [out], directory=path, key="map-v1")
        elif mode == "search":
            for _ in state:
                mr.tune_shape(k, grid, [out])
        else:
            tg = group if mode == "tuned" else None
            for n in state.batches(128):
                batch = mr.Batch()
                for _ in range(n):
                    batch.add(k, grid, tg, [out])
                batch.wait()


@mew.benchmark(use_real_time=True)
def bench_poll_complete(state: mew.State) -> None:
    """Host cost of querying a completed batch through ctypes."""
    lib.mr_batch_create.argtypes = [ptr, ptr]
    lib.mr_batch_wait.argtypes = [ptr, ptr]
    lib.mr_batch_poll.argtypes = [ptr, ptr, ptr]
    lib.mr_release_batch.argtypes = [ptr]
    batch, done = ptr(), c.c_int()
    if lib.mr_batch_create(c.byref(batch), None):
        raise RuntimeError("batch creation failed")
    try:
        if lib.mr_batch_wait(batch, None):
            raise RuntimeError("batch failed")
        args = batch, c.byref(done), None
        for _ in state:
            if lib.mr_batch_poll(*args):
                raise RuntimeError("poll failed")
        assert done.value
    finally:
        lib.mr_release_batch(batch)
