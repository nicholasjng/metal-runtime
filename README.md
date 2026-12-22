# metal-runtime

A small Metal GPU runtime for Python, built on Apple's
[metal-cpp](https://developer.apple.com/metal/cpp/).
Compiles MSL kernel source at runtime (no offline `metal`/`metallib` toolchain),
moves NumPy arrays into shared GPU buffers with zero-copy readback, and dispatches.

```python
import numpy as np

import metal_runtime as mr

source = """
#include <metal_stdlib>
using namespace metal;

kernel void add_one(device float* buf [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    buf[tid] = buf[tid] + 1.0f;
}
"""

array = np.arange(16, dtype=np.float32)
buffer = mr.Buffer(array)
kernel = mr.Kernel(source, "add_one")

mr.run(kernel, grid=16, buffers=[buffer])

print(buffer.to_numpy())  # [1. 2. 3. ... 16.]
```

`threadgroup` is optional; if not provided, it is set from the kernel's own occupancy limits.

## What it does

**Buffers.** `mr.Buffer(array)` uploads a C-contiguous host array (`bool`,
`int8`-`int64`, `uint8`-`uint64`, `float16`, `float32`, `bfloat16`; `float64`
is rejected). Buffers also export through DLPack.

Wait for GPU writes before reading a buffer. `np.asarray(buffer)` returns a
writable view of shared memory. Use `copy=True` for a snapshot or `copy=False`
to raise if the requested dtype requires a copy. `np.asarray(buffer, dtype=...)`
converts values, while `buffer.to_numpy(dtype=...)` reinterprets bytes at
the same element width.

For bfloat16, upload with `mr.Buffer(array.view(np.uint16), dtype="bfloat16")`
and read with `buffer.to_numpy(dtype="uint16").view(ml_dtypes.bfloat16)`.

**Scalars.** Non-array kernel arguments go in `scalars`, bound after
`buffers`, and are checked against the kernel's declared width:

```python
mr.run(kernel, grid=n, buffers=[y, x], scalars=[np.float32(alpha), np.uint32(n)])
```

**Grids.** `grid` and `threadgroup` take an `int` or a 1- to 3-tuple.
`threadgroup_memory` takes byte sizes for `[[threadgroup(i)]]`. A buffer can
bind at an offset via a `(buffer, offset)` tuple to suballocate one arena.

**Indirect dispatch.** Passing a `Buffer` as `grid` reads threadgroup counts
from that buffer at dispatch time, so a kernel earlier in the same batch can
size the next launch without a host round trip.

**Launch validation.** Missing arguments and threadgroup-memory overruns are
caught before dispatch and raise a clear error, instead of a GPU fault or
process abort.

**Batching.** `Batch` encodes several launches into one command buffer,
amortizing per-launch overhead to a few µs:

```python
with mr.Batch() as batch:
    batch.add(k1, grid=n, buffers=[a, b])
    batch.add(k2, grid=n, buffers=[b, c])
# committed and waited on at exit; discarded if the body raises
```

`batch.commit()` is non-blocking, so a stepping loop can encode batch *n+1*
while *n* executes. `mr.Batch(concurrent=True)` lets independent launches
overlap on the GPU. Metal's queue holds at most 64 command buffers, committed
or not, so creating a 65th batch (or calling `run`) blocks until one
completes or is dropped.

**GPU capture.** Capture dispatches on the runtime's Metal device to an Xcode
GPU trace document. The context manager stops capture even if the profiled
block raises:

```python
with mr.Capture("attention.gputrace"):
    run_flash_attention()
```

For manual control, use `mr.start_capture(path)`, `mr.stop_capture()`, and
`mr.is_capturing()`. `CaptureError` reports unsupported or failed capture
requests.

**Compile options.** `Kernel` takes `math_mode` and preprocessor `defines`.
`math_mode` defaults to `FAST` (Metal's default), which permits
reassociation and can silently optimize away compensated arithmetic like a
Kahan update. Use `SAFE` for anything relying on error-free transformations.

**Function constants.** `[[function_constant(i)]]` values bake in at
pipeline creation and reuse the compiled library, so specializing per block
size skips the MSL front end:

```python
kernel = mr.Kernel(source, "step", constants={"DECAY": 0.999, "N": n})
```

Required constants must be set and unknown names raise, validated against
the kernel's own reflection.

**Errors.** All derive from `MetalError`. `CompileError` (with
`FunctionNotFoundError` and `PipelineBuildError` as subclasses) for bad MSL, a
missing entry point, or a failed pipeline build; `DispatchError` for a
GPU-aborted command buffer; `DeviceError` when there is no Metal device;
`CaptureError` for a failed trace capture. Bad arguments raise `ValueError`
and a refused allocation raises `MemoryError`, as elsewhere in Python.

**Introspection.** `mr.device_info()` reports device limits; per-kernel
limits are available on the `Kernel` object. Compiled libraries are cached
by source text, bounded by `mr.set_library_cache_limit()`. There is no
on-disk pipeline cache: macOS caches compiled pipelines across processes on
its own, and a binary archive measured no faster.

**C API.** `libmetal_runtime.dylib` ships in the package with `c_api.h`
(see `metal_runtime.c_api.include_dir()` and `library_dir()`), so a host
without Python or the GIL, such as an XLA FFI handler, can compile and
dispatch through the same runtime the Python extension uses.
For repeated launches, allocate shared storage once with `mr_buffer_alloc`,
fill it through `mr_buffer_contents`, and reuse the handle in each launch.
`mr_buffer_size` reports the logical byte count. Wait for the last batch
using the buffer before reading its results, overwriting it or releasing
it with `mr_release_buffer`. Use `mr_wrap_buffer` for existing host arrays
and `mr_buffer_flush_to` after completion to copy back any staged results.

`benchmarks/bench_overhead.py` measures the runtime's own overhead,
separated from GPU execution via `gpu_time`.

The extension is built free-threaded and is safe to use from several
threads on a free-threaded interpreter.

## Installation

With a `[tool.uv.sources]` entry in your `pyproject.toml`:

```toml
[tool.uv.sources]
metal-runtime = { git = "https://github.com/nicholasjng/metal-runtime" }
```

```console
$ uv add metal-runtime
```

Requires macOS with a Metal-capable GPU and Python 3.11+. Source builds
use CMake, nanobind and a C++20 compiler. C clients need only the installed
header and shared library.

Apple Silicon is the tested target. Older GPUs without non-uniform
threadgroup support fall back to a dispatch path requiring `grid` to divide
evenly by `threadgroup`.

## Development

Install the development tools and test dependencies once, then run the checks
in that environment. Repeat the sync after dependency or interpreter changes.

```console
$ uv sync --locked --group test
$ uv run --no-sync pytest
$ uvx prek run --all-files
```

For benchmarks, include `--group bench` in the sync command and run
`uv run --no-sync mew run`.

The `core-stub` hook builds the extension in `build/clangd` and refreshes
`src/metal_runtime/_core.pyi`. Review and stage any changes. To regenerate
manually, run `scripts/update-stub.sh`. To verify without updating, run
`cmake --build build/clangd --target check_metal_runtime_core_stub`.

Run `uv run --no-sync python scripts/configure-clangd.py` to refresh
`compile_commands.json` after moving the checkout or changing interpreters.
Wheel builds ship the checked-in stub and leave the source tree alone.

## Runtime APIs

### Replaying a C launch sequence

Call `mr_plan_create` once with an array of valid `MRLaunchDesc` examples.
For each replay, pass one `MRBindings` per launch to `mr_batch_add_plan`.
Buffers, byte offsets and scalar values may change. Rebuild the plan when
changing kernels, grids, threadgroups, scratch sizes, argument counts or
scalar widths. Release it with `mr_release_plan`. A plan retains pipelines
and borrows arguments under the same lifetime rules as `mr_batch_add`.
See `benchmarks/plan.cpp` for a native encoding benchmark.

### Choosing a 1D threadgroup

For a width-independent kernel that can safely run many times on the same
data, call `width = metal_runtime.tune_threadgroup(kernel, n, buffers, scalars)`
or `mr_tune_threadgroup` with automatic sizing. **This executes the kernel
repeatedly and can overwrite the supplied buffers.** Use representative
scratch inputs and outputs. Avoid accumulators, in-place updates and kernels
that assume a particular group layout. Tuning is synchronous.

Keep the result per kernel and workload shape and pass it to subsequent
launches or plan creation. The tuner compares the default with legal
SIMD-aligned widths from 64 through 512 using median batch GPU times. It
keeps the default unless another candidate saves over 5%. Automatic sizing
on ordinary launches is unchanged.

### Python plans

For a fixed sequence, record the launches once. The plan holds the kernels,
buffers and scalar arrays. It reads array contents when you call
`add_plan`, so a mutable scalar array can carry a new value on each replay.
Keep its storage and shape stable. The first replay seals the sequence.

```python
plan = mr.Plan()
plan.add(step, grid=n, buffers=[state])
plan.add(update, grid=n, buffers=[state, weights])
batch = mr.Batch()
for _ in range(32):
    batch.add_plan(plan)
batch.wait()
```

Use serial batches for dependent launches. A concurrent batch allows
overlap within the plan. To substitute different buffer handles or byte
offsets at replay, use the C API's `MRBindings`.

### Scratch storage and completion in C

Create a pool with `mr_pool_create` and a budget for idle bytes. Acquire
uninitialized storage with `mr_pool_acquire`. Requests round up to power-of-two
capacities starting at 256 bytes. The logical size remains the requested size.
The pool evicts the oldest idle allocations first. Zero budget disables reuse.
`mr_pool_stats` reports allocations, reuse, current and peak active capacity,
and retained bytes. These counts describe pool storage, not total device use.

For several temporaries in one allocation, start a `size_t cursor` at zero.
Call `mr_arena_reserve` with that cursor and a power-of-two alignment to get
each launch offset. The caller manages overlapping lifetimes and must ensure
each access stays within its slice.

* After synchronous use, wait for the last GPU access before calling
  `mr_release_buffer`. The pool may immediately reissue that storage.
* For asynchronous use, pass the buffer to `mr_batch_recycle` after encoding
  its final use, before committing that batch. Success transfers ownership.
  Discarding an unsubmitted batch releases its scratch too. Keep other uses
  ordered before this batch. Releasing the pool handle leaves outstanding
  allocations valid.
* Register `mr_batch_on_complete` before commit. The callback receives status
  and your context on a Metal thread. Keep the context alive until it returns.
  Avoid blocking or waiting on that same batch. A discarded batch sends no
  callback. `mr_batch_poll` checks GPU completion without committing or
  waiting for callbacks. Use `mr_batch_wait` when callbacks must have returned.

The C and Python entry points share compiled libraries and specialized
pipelines. Concurrent requests for a missing key wait for one build and
share its result or failure. Failed builds can be retried. Pass NULL to
`mr_cache_stats` for library totals or a library handle for pipeline totals.

### Multidimensional tuning

`mr.tune_shape(kernel, grid, buffers, scalars)` and `mr_tune_shape` return
three dimensions for a 1D, 2D or 3D grid. They have the same replay and
shape-independence requirements as the 1D tuner. Python can persist the
decision across runs with an explicit workload key.

```python
shape = mr.tune_cached(kernel, (256, 256), [out], directory=cache_dir,
                       key="map-v2-float32")
mr.run(kernel, (256, 256), shape, [out])
```

Change the key when the source, compiler options, function constants or
workload characteristics change. The cache includes the grid, device name,
OS release, entry point, math mode and kernel limits. A cache hit skips
execution and argument validation. Always dispatch the actual computation.
Keep the shape in memory for hot loops.

### Contiguous views

`state = arena.view((128, 64), offset=4096, dtype="float32")` shares storage
with its parent. Offsets are in bytes and relative to the parent view.
The shape and dtype must fit inside the parent. NumPy, DLPack and Metal
see the same slice. In C use `mr_buffer_view` and release each handle once.
A view keeps pooled memory checked out. Kernel authors still control indexing
inside the shader and must respect the logical bounds.

### Device copies and fills

Use `batch.fill(dst, 0)` to clear an accumulator and `batch.copy(src, dst)`
to save a solver state. Sizes and offsets are bytes relative to the view.
Fill repeats one byte. Copy defaults to the remaining source bytes and
rejects overlap. Both can appear between kernel launches in a serial batch.
The C equivalents are `mr_batch_fill` and `mr_batch_copy`.

### Native consumers

Set `MetalRuntime_DIR` to the installed package's `cmake` directory,
call `find_package(MetalRuntime CONFIG REQUIRED)` and link
`MetalRuntime::C`. Alternatively add its `pkgconfig` directory to
`PKG_CONFIG_PATH` and use `pkg-config --cflags --libs metal-runtime`.
The dylib uses `@rpath`. Include its directory in the runtime search path.

Compare the high 16 bits of `mr_abi_version()` with `MR_ABI_VERSION`
and check the low 16 bits for a sufficient minor version. Check optional
entry points with `mr_capabilities()`. These calls work before device
initialization. `MRStatus` carries a stable error category and optional
allocated detail strings must be freed using `mr_free_error_message`.

### Symbolic programs

```python
program = mr.Program()
x = program.input("x", n, "float32")
tmp = program.scratch(n)
out = program.output("out", n)
program.add(transform, n, [x, tmp])
program.add(normalize, n, [tmp, out])
executable = program.compile()
bound = executable.bind(x=state)
result = bound.run()["out"]
```

Shapes count elements. Compilation computes scratch lifetimes and reuses
identical layouts with disjoint lifetimes. Binding allocates storage and
validates concrete launches. Repeated runs overwrite the same outputs.
Use separate bindings for independent submissions. Scratch and outputs
start uninitialized. Fully write them before reading them.

### Submissions

`event = batch.submit()` commits without blocking and retains the batch.
Use `event.done()`, `event.wait()` or `await event`. The async wait uses
a worker thread for pending work. Cancellation does not cancel submitted
GPU work. Read `event.gpu_time` in seconds after waiting. A bound program
also offers `submit()`. Submit producers first on the single runtime queue.

Use `pool = mr.BufferPool(limit=256 << 20)` and
`tmp = pool.empty((128, 128))` in Python. The limit covers idle bytes.
Buffers return automatically once the last view, array, plan and GPU use
have finished. Use `pool.stats()` to inspect active and retained bytes.

### Rust workspace

Set `METAL_RUNTIME_DIR` to the absolute directory containing
`libmetal_runtime.dylib` and `include/c_api.h`. Set the executable's rpath
or export `DYLD_LIBRARY_PATH="$METAL_RUNTIME_DIR"` for local tests.
Run `cargo test --manifest-path rust/Cargo.toml` with libclang available.

The `metal-runtime-sys` crate generates raw bindings from that installed
header. The `metal-runtime` crate owns homogeneous typed buffers, kernels
and batches. Launch is unsafe because the caller must verify MSL indexing,
argument layout and race freedom. Submitting moves the buffers into a
submission. Use `.wait()?` or `.await?` to regain host access. The raw
crate exposes heterogeneous bindings, scalar parameters and prepared plans.

Use `mr.Kernel(source, "axpy", signature=[mr.ReadWrite("float32"),
mr.Read("float32"), mr.Scalar("float32"), mr.Scalar("uint32")])` to check
argument order, count, buffer dtype and alignment, and scalar dtype and
width. Read-only declarations must agree with reflection for used slots.
Write and read-write labels describe caller intent. The runtime cannot
infer indexing safety, alias freedom or the shader's full type contract.

### Submission profiles

Use `with mr.profile() as prof:` around `batch.submit()`, `bound.run()`
or `bound.submit()`. Normal exit waits for recorded submissions. Inspect
`prof.summary()` for host commit and wait seconds, summed device seconds,
dispatch count and blit byte count. Encoding time covers bound program
replay only. Plain `mr.run` and direct `batch.commit()` are outside the
scope of this profiler. `prof.export_chrome_trace("trace.json")` writes
host and GPU intervals at batch granularity. Release profiles when done
to free retained command buffers.

### Native Metal interoperability

Include `metal_interop.h` for the optional Metal bridge. Check
`MR_CAP_METAL_INTEROP` before using it. `mr_metal_device` and
`mr_metal_buffer` borrow native objects. Use the returned absolute offset
when exporting a view. Import shared storage with `mr_metal_import_buffer`
and a pipeline with its matching binding reflection using
`mr_metal_import_pipeline`. `mr_metal_encode` opens and closes one compute
pass on the caller's command buffer. The caller owns synchronization,
submission, error checks and resource lifetimes. See `tests/interop.m`.

## License

This project is licensed under the Apache-2.0 license.
