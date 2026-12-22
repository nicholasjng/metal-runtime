# C API and Metal interoperability

## C API

`libmetal_runtime.dylib` ships in the package with `c_api.h`
(see `metal_runtime.c_api.include_dir()` and `library_dir()`), so a host
without Python or the GIL, such as an XLA FFI handler, can compile and
dispatch through the same runtime the Python extension uses.
For repeated launches, allocate shared storage once with `mr_buffer_alloc`,
fill it through `mr_buffer_contents`, and reuse the handle in each launch.
`mr_buffer_size` reports the logical byte count. Wait for the last batch
using the buffer before reading its results, overwriting it or releasing
it with `mr_release_buffer`. Use `mr_wrap_buffer` for existing host arrays
and `mr_buffer_flush_to` after completion to copy back any staged results.

## Native consumers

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

## Replaying a C launch sequence

Call `mr_plan_create` once with an array of valid `MRLaunchDesc` examples.
For each replay, pass one `MRBindings` per launch to `mr_batch_add_plan`.
Buffers, byte offsets and scalar values may change. Rebuild the plan when
changing kernels, grids, threadgroups, scratch sizes, argument counts or
scalar widths. Release it with `mr_release_plan`. A plan retains pipelines
and borrows arguments under the same lifetime rules as `mr_batch_add`.
See `benchmarks/plan.cpp` for a native encoding benchmark.

## Scratch storage and completion in C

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

## Native Metal interoperability

Include `metal_interop.h` for the optional Metal bridge. Check
`MR_CAP_METAL_INTEROP` before using it. `mr_metal_device` and
`mr_metal_buffer` borrow native objects. Use the returned absolute offset
when exporting a view. Import shared storage with `mr_metal_import_buffer`
and a pipeline with its matching binding reflection using
`mr_metal_import_pipeline`. `mr_metal_encode` opens and closes one compute
pass on the caller's command buffer. The caller owns synchronization,
submission, error checks and resource lifetimes. See `tests/interop.m`.
