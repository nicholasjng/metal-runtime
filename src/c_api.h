// C entry point into metal-runtime for callers without Python or the GIL,
// such as an XLA FFI handler. Opaque handles and POD structs only.
//
// Compile once (mr_compile_library + mr_get_pipeline), hold the handles for
// the process lifetime, release at teardown.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__)
#define MR_EXPORT __attribute__((visibility("default")))
#else
#define MR_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ABI major in the upper 16 bits, additive minor in the lower 16.
// Existing descriptor layouts are frozen within one major. New extensible
// descriptors must start with struct_size and flags. These calls need no GPU.
#define MR_ABI_VERSION 0x00010001u
#define MR_CAP_METAL_INTEROP (UINT64_C(1) << 6)
#define MR_CAP_VIEWS (UINT64_C(1) << 0)
#define MR_CAP_BLIT (UINT64_C(1) << 1)
#define MR_CAP_PLANS (UINT64_C(1) << 2)
#define MR_CAP_POOLS (UINT64_C(1) << 3)
#define MR_CAP_COMPLETION (UINT64_C(1) << 4)
#define MR_CAP_TUNING (UINT64_C(1) << 5)
MR_EXPORT uint32_t mr_abi_version(void);
MR_EXPORT uint64_t mr_capabilities(void);

typedef struct MRLibrary MRLibrary;
typedef struct MRPipeline MRPipeline;
typedef struct MRBuffer MRBuffer;
typedef struct MRBatch MRBatch;

typedef enum MRStatus {
    MR_OK = 0,
    MR_ERROR_NO_DEVICE = 1,
    MR_ERROR_COMPILE = 2,
    MR_ERROR_FUNCTION_NOT_FOUND = 3,
    MR_ERROR_DISPATCH = 4,
    MR_ERROR_INVALID_ARGUMENT = 5,
    MR_ERROR_UNKNOWN = 6,
    MR_ERROR_ALLOCATION = 7,
} MRStatus;

// Mirrors library.h's MathMode. FAST (Metal's default) permits reassociation;
// compensated arithmetic needs SAFE.
typedef enum MRMathMode {
    MR_MATH_MODE_SAFE = 0,
    MR_MATH_MODE_RELAXED = 1,
    MR_MATH_MODE_FAST = 2,
} MRMathMode;

// No-op on NULL. Every *out_err_msg below is untouched on success.
MR_EXPORT void mr_free_error_message(char* msg);

MR_EXPORT MRStatus mr_compile_library(const char* msl_source, size_t msl_source_len,
                                      MRMathMode math_mode, MRLibrary** out_library,
                                      char** out_err_msg);
MR_EXPORT void mr_release_library(MRLibrary* library);

typedef struct MRCacheStats {
    size_t hits, builds, joined;
    double build_seconds;
} MRCacheStats;
// NULL library selects process-wide library stats. Otherwise pipeline stats.
MR_EXPORT MRStatus mr_cache_stats(MRLibrary* library, MRCacheStats* out, char** error);

// Cached per library and function name.
MR_EXPORT MRStatus mr_get_pipeline(MRLibrary* library, const char* function_name,
                                   MRPipeline** out_pipeline, char** out_err_msg);
MR_EXPORT void mr_release_pipeline(MRPipeline* pipeline);

// Limits of the device every mr_* call runs on. Metal has no device-wide SIMD
// width; see MRPipelineInfo.
typedef struct MRDeviceInfo {
    size_t max_threads_per_threadgroup;
    size_t max_threadgroup_memory_length;  // bytes
    size_t max_buffer_length;              // bytes
    size_t recommended_max_working_set_size;
    int has_unified_memory;
    int supports_non_uniform_threadgroups;  // else the grid must divide by the threadgroup
} MRDeviceInfo;

MR_EXPORT MRStatus mr_device_info(MRDeviceInfo* out_info, char** out_err_msg);

// One kernel's limits, which register pressure can push below the device's.
typedef struct MRPipelineInfo {
    size_t thread_execution_width;  // the SIMD-group width
    size_t max_threads_per_threadgroup;
    size_t static_threadgroup_memory_length;  // bytes the kernel declares itself
} MRPipelineInfo;

MR_EXPORT MRStatus mr_pipeline_info(const MRPipeline* pipeline, MRPipelineInfo* out_info,
                                    char** out_err_msg);

// A thread-safe pool of uninitialized shared scratch buffers. The byte limit
// covers idle storage only. Outstanding buffers keep the pool alive.
typedef struct MRPool MRPool;
typedef struct MRPoolStats {
    size_t allocations, reuses, active_bytes, peak_active_bytes, retained_bytes;
} MRPoolStats;
MR_EXPORT MRStatus mr_pool_create(size_t budget, MRPool** out, char** error);
MR_EXPORT void mr_release_pool(MRPool* pool);
MR_EXPORT MRStatus mr_pool_stats(MRPool* pool, MRPoolStats* out, char** error);
MR_EXPORT MRStatus mr_pool_acquire(MRPool* pool, size_t bytes, MRBuffer** out, char** error);
// Reserve aligned bytes from an owned buffer. The caller owns the cursor,
// initially zero. Use the resulting byte offset in MRLaunchDesc.
MR_EXPORT MRStatus mr_arena_reserve(MRBuffer* arena, size_t bytes, size_t alignment, size_t* cursor,
                                    size_t* offset, char** error);
// Transfer a pooled buffer to its last uncommitted batch. On success the
// handle is consumed. Otherwise the caller still owns it. For synchronous
// use, call mr_release_buffer after waiting instead.
MR_EXPORT MRStatus mr_batch_recycle(MRBatch* batch, MRBuffer* buffer, char** error);

// Shared storage owned by the runtime until mr_release_buffer. Reuse across
// launches. Wait for conflicting GPU work before accessing the bytes on CPU.
MR_EXPORT MRStatus mr_buffer_alloc(size_t size_bytes, MRBuffer** out_buffer, char** out_err_msg);

// A bounded alias with its own handle. Offsets are relative to the parent.
// Release either handle first. Keep external storage alive for all aliases.
MR_EXPORT MRStatus mr_buffer_view(MRBuffer* parent, size_t offset, size_t bytes, MRBuffer** out,
                                  char** error);

// Logical view, including the offset for wrapped memory. For a fallback copy,
// this addresses the copy. NULL handles return NULL and 0 respectively.
MR_EXPORT void* mr_buffer_contents(const MRBuffer* buffer);
MR_EXPORT size_t mr_buffer_size(const MRBuffer* buffer);

// Wraps `ptr` for mr_dispatch without copying: the range is rounded out to
// page boundaries (a Metal requirement) and dispatch binds at the true
// offset. Falls back to an owned copy, synced back by mr_buffer_flush_to,
// only if the rounded range would leave ptr's VM mapping. The caller keeps
// owning `ptr`.
MR_EXPORT MRStatus mr_wrap_buffer(void* ptr, size_t size_bytes, MRBuffer** out_buffer,
                                  char** out_err_msg);

// Copies the contents back to `ptr` after a dispatch. No-op for a zero-copy wrap.
MR_EXPORT MRStatus mr_buffer_flush_to(MRBuffer* buffer, char** out_err_msg);

// Never frees the wrapped pointer.
MR_EXPORT void mr_release_buffer(MRBuffer* buffer);

// One kernel launch. buffers/buffer_offsets and scalars/scalar_sizes are
// parallel arrays. threadgroup_x == 0 picks a default threadgroup.
typedef struct MRLaunchDesc {
    MRPipeline* pipeline;
    MRBuffer* const* buffers;
    const size_t* buffer_offsets;
    size_t buffer_count;
    const void* const* scalars;
    const size_t* scalar_sizes;
    size_t scalar_count;
    const size_t* threadgroup_memory;
    size_t threadgroup_memory_count;
    size_t grid_x, grid_y, grid_z;
    size_t threadgroup_x, threadgroup_y, threadgroup_z;
} MRLaunchDesc;

// A reusable sequence. Preparation validates example launches, retains their
// pipelines and copies all static dimensions, scalar sizes and scratch sizes.
// Example buffers and scalar data are borrowed only during preparation.
typedef struct MRPlan MRPlan;
typedef struct MRBindings {
    MRBuffer* const* buffers;
    const size_t* buffer_offsets;
    size_t buffer_count;
    const void* const* scalars;
    size_t scalar_count;
} MRBindings;

MR_EXPORT MRStatus mr_plan_create(const MRLaunchDesc* launches, size_t count, MRPlan** out_plan,
                                  char** out_err_msg);
MR_EXPORT void mr_release_plan(MRPlan* plan);

// One binding set per launch, in order. Each scalar pointer must provide the
// byte count declared at preparation. All bindings are checked before encoding.
// Concurrent calls using the same plan serialize during host encoding only.
MR_EXPORT MRStatus mr_batch_add_plan(MRBatch* batch, MRPlan* plan, const MRBindings* bindings,
                                     size_t count, char** out_err_msg);

// Repeatedly runs a replay-safe 1D kernel on the supplied data. Requires
// automatic sizing, no dynamic scratch and correctness at any group width.
// Store the result in threadgroup_x with threadgroup_y = threadgroup_z = 1.
MR_EXPORT MRStatus mr_tune_threadgroup(const MRLaunchDesc* launch, size_t* out_width,
                                       char** out_err_msg);

// As above for 1D, 2D and 3D grids. Writes three dimensions to out_xyz.
MR_EXPORT MRStatus mr_tune_shape(const MRLaunchDesc* launch, size_t out_xyz[3], char** error);

// Blocks until the launch completes.
MR_EXPORT MRStatus mr_dispatch(const MRLaunchDesc* launch, char** out_err_msg);

// Launches in one command buffer: create, add each launch (the descriptor is
// copied, so its arrays may change afterwards), commit, wait. Commit submits
// without blocking. Releasing without waiting leaves faults unreported.
// Metal's queue holds at most 64 command buffers, committed or not: past that,
// mr_batch_create and mr_dispatch block until one completes or is released.
MR_EXPORT MRStatus mr_batch_create(MRBatch** out_batch, char** out_err_msg);
// Byte ranges relative to each logical view. Copy ranges must not overlap.
MR_EXPORT MRStatus mr_batch_copy(MRBatch* batch, const MRBuffer* src, size_t src_offset,
                                 MRBuffer* dst, size_t dst_offset, size_t bytes, char** error);
MR_EXPORT MRStatus mr_batch_fill(MRBatch* batch, MRBuffer* dst, size_t offset, size_t bytes,
                                 uint8_t value, char** error);
MR_EXPORT MRStatus mr_batch_add(MRBatch* batch, const MRLaunchDesc* launch, char** out_err_msg);
// Register before commit. Runs on Metal's completion thread, including after
// release of a submitted batch. Keep context alive and do not wait on this
// batch in the callback. Uncommitted batches never invoke the callback.
typedef void (*MRCompletion)(MRStatus status, void* context);
MR_EXPORT MRStatus mr_batch_on_complete(MRBatch* batch, MRCompletion callback, void* context,
                                        char** error);
// Nonblocking GPU status. Writes 0 before submission or while pending, 1
// after GPU success. Returns MR_ERROR_DISPATCH on failure. Does not wait
// for callbacks or submit pending commands.
MR_EXPORT MRStatus mr_batch_poll(MRBatch* batch, int* done, char** error);
MR_EXPORT MRStatus mr_batch_commit(MRBatch* batch, char** out_err_msg);

// Commits if needed, then blocks; a faulted command buffer is MR_ERROR_DISPATCH.
MR_EXPORT MRStatus mr_batch_wait(MRBatch* batch, char** out_err_msg);

MR_EXPORT void mr_release_batch(MRBatch* batch);

#ifdef __cplusplus
}  // extern "C"
#endif
