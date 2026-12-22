# Python API

Examples use `import metal_runtime as mr` and `import numpy as np`.

`threadgroup` is optional; if not provided, it is set from the kernel's own occupancy limits.

## Buffers

`mr.Buffer(array)` uploads a C-contiguous host array (`bool`,
`int8`-`int64`, `uint8`-`uint64`, `float16`, `float32`, `bfloat16`; `float64`
is rejected). Buffers also export through DLPack.

Wait for GPU writes before reading a buffer. `np.asarray(buffer)` returns a
writable view of shared memory. Use `copy=True` for a snapshot or `copy=False`
to raise if the requested dtype requires a copy. `np.asarray(buffer, dtype=...)`
converts values, while `buffer.to_numpy(dtype=...)` reinterprets bytes at
the same element width.

For bfloat16, upload with `mr.Buffer(array.view(np.uint16), dtype="bfloat16")`
and read with `buffer.to_numpy(dtype="uint16").view(ml_dtypes.bfloat16)`.

## Scalars

Non-array kernel arguments go in `scalars`, bound after
`buffers`, and are checked against the kernel's declared width:

```python
mr.run(kernel, grid=n, buffers=[y, x], scalars=[np.float32(alpha), np.uint32(n)])
```

## Grids

`grid` and `threadgroup` take an `int` or a 1- to 3-tuple.
`threadgroup_memory` takes byte sizes for `[[threadgroup(i)]]`. A buffer can
bind at an offset via a `(buffer, offset)` tuple to suballocate one arena.

## Indirect dispatch

Passing a `Buffer` as `grid` reads threadgroup counts
from that buffer at dispatch time, so a kernel earlier in the same batch can
size the next launch without a host round trip.

## Launch validation

Missing arguments and threadgroup-memory overruns are
caught before dispatch and raise a clear error, instead of a GPU fault or
process abort.

## Kernel signatures

Use `mr.Kernel(source, "axpy", signature=[mr.ReadWrite("float32"),
mr.Read("float32"), mr.Scalar("float32"), mr.Scalar("uint32")])` to check
argument order, count, buffer dtype and alignment, and scalar dtype and
width. Read-only declarations must agree with reflection for used slots.
Write and read-write labels describe caller intent. The runtime cannot
infer indexing safety, alias freedom or the shader's full type contract.

## Batching

`Batch` encodes several launches into one command buffer,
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

## GPU capture

Capture dispatches on the runtime's Metal device to an Xcode
GPU trace document. The context manager stops capture even if the profiled
block raises:

```python
with mr.Capture("attention.gputrace"):
    run_flash_attention()
```

For manual control, use `mr.start_capture(path)`, `mr.stop_capture()`, and
`mr.is_capturing()`. `CaptureError` reports unsupported or failed capture
requests.

## Compile options

`Kernel` takes `math_mode` and preprocessor `defines`.
`math_mode` defaults to `FAST` (Metal's default), which permits
reassociation and can silently optimize away compensated arithmetic like a
Kahan update. Use `SAFE` for anything relying on error-free transformations.

## Function constants

`[[function_constant(i)]]` values bake in at
pipeline creation and reuse the compiled library, so specializing per block
size skips the MSL front end:

```python
kernel = mr.Kernel(source, "step", constants={"DECAY": 0.999, "N": n})
```

Required constants must be set and unknown names raise, validated against
the kernel's own reflection.

## Errors

All derive from `MetalError`. `CompileError` (with
`FunctionNotFoundError` and `PipelineBuildError` as subclasses) for bad MSL, a
missing entry point, or a failed pipeline build; `DispatchError` for a
GPU-aborted command buffer; `DeviceError` when there is no Metal device;
`CaptureError` for a failed trace capture. Bad arguments raise `ValueError`
and a refused allocation raises `MemoryError`, as elsewhere in Python.

## Introspection

`mr.device_info()` reports device limits; per-kernel
limits are available on the `Kernel` object. Compiled libraries are cached
by source text, bounded by `mr.set_library_cache_limit()`. There is no
on-disk pipeline cache: macOS caches compiled pipelines across processes on
its own, and a binary archive measured no faster.

The extension is built free-threaded and is safe to use from several
threads on a free-threaded interpreter.

## Contiguous views

`state = arena.view((128, 64), offset=4096, dtype="float32")` shares storage
with its parent. Offsets are in bytes and relative to the parent view.
The shape and dtype must fit inside the parent. NumPy, DLPack and Metal
see the same slice. In C use `mr_buffer_view` and release each handle once.
A view keeps pooled memory checked out. Kernel authors still control indexing
inside the shader and must respect the logical bounds.

## Device copies and fills

Use `batch.fill(dst, 0)` to clear an accumulator and `batch.copy(src, dst)`
to save a solver state. Sizes and offsets are bytes relative to the view.
Fill repeats one byte. Copy defaults to the remaining source bytes and
rejects overlap. Both can appear between kernel launches in a serial batch.
The C equivalents are `mr_batch_fill` and `mr_batch_copy`.

## Python plans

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

## Symbolic programs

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

## Submissions

`event = batch.submit()` commits without blocking and retains the batch.
Use `event.done()`, `event.wait()` or `await event`. The async wait uses
a worker thread for pending work. Cancellation does not cancel submitted
GPU work. Read `event.gpu_time` in seconds after waiting. A bound program
also offers `submit()`. Submit producers first on the single runtime queue.

Use `pool = mr.BufferPool(limit=256 << 20)` and
`tmp = pool.empty((128, 128))` in Python. The limit covers idle bytes.
Buffers return automatically once the last view, array, plan and GPU use
have finished. Use `pool.stats()` to inspect active and retained bytes.

## Submission profiles

Use `with mr.profile() as prof:` around `batch.submit()`, `bound.run()`
or `bound.submit()`. Normal exit waits for recorded submissions. Inspect
`prof.summary()` for host commit and wait seconds, summed device seconds,
dispatch count and blit byte count. Encoding time covers bound program
replay only. Plain `mr.run` and direct `batch.commit()` are outside the
scope of this profiler. `prof.export_chrome_trace("trace.json")` writes
host and GPU intervals at batch granularity. Release profiles when done
to free retained command buffers.
