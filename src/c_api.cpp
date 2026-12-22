#include "c_api.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "buffer.h"
#include "dispatch.h"
#include "errors.h"
#include "library.h"
#include "metal.h"
#include "metal_interop.h"
#include "runtime.h"

struct MRLibrary {
    std::shared_ptr<Library> library;
};

struct MRPipeline {
    std::shared_ptr<ComputePipeline> pipeline;
};

struct PoolState;
struct MRBuffer {
    Buffer buffer;
    void* external_ptr = nullptr;  // set even on the copy path, for flush_to
    size_t external_offset = 0;    // buffer.contents() + external_offset == external_ptr
    bool owns_copy = false;        // true: buffer is a private copy, flush_to must run
    size_t logical_size = 0;       // excludes the enclosing page padding
    std::shared_ptr<PoolState> pool = {};
    // Views keep pooled storage checked out even after the original is released.
    MRBuffer* pooled_root = nullptr;
    std::atomic<size_t> leases{1};
};

namespace {

void set_error(char** out_err_msg, const std::string& message) {
    if (!out_err_msg) return;
    *out_err_msg = (char*)std::malloc(message.size() + 1);
    if (!*out_err_msg) return;
    std::memcpy(*out_err_msg, message.c_str(), message.size() + 1);
}

// Maps exceptions to MRStatus.
template <typename Fn>
MRStatus mr_guard(char** out_err_msg, Fn&& fn) {
    AutoreleaseScope scope;
    try {
        fn();
        return MR_OK;
    } catch (const MSLFunctionNotFoundError& e) {
        set_error(out_err_msg, e.what());
        return MR_ERROR_FUNCTION_NOT_FOUND;
    } catch (const MSLCompileError& e) {
        set_error(out_err_msg, e.what());
        return MR_ERROR_COMPILE;
    } catch (const DispatchError& e) {
        set_error(out_err_msg, e.what());
        return MR_ERROR_DISPATCH;
    } catch (const NoDeviceError& e) {
        set_error(out_err_msg, e.what());
        return MR_ERROR_NO_DEVICE;
    } catch (const AllocationError& e) {
        set_error(out_err_msg, e.what());
        return MR_ERROR_ALLOCATION;
    } catch (const std::invalid_argument& e) {
        set_error(out_err_msg, e.what());
        return MR_ERROR_INVALID_ARGUMENT;
    } catch (const std::exception& e) {
        set_error(out_err_msg, e.what());
        return MR_ERROR_UNKNOWN;
    }
}

// True if every byte of [start, start + length) lies in one mapped, r+w VM region.
bool region_is_mapped_rw(void* start, size_t length) {
    if (length == 0) return true;
    mach_vm_address_t queried = (mach_vm_address_t)(uintptr_t)start;
    mach_vm_address_t addr = queried;
    mach_vm_size_t region_size = 0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t info_count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object_name = MACH_PORT_NULL;
    kern_return_t kr =
        mach_vm_region(mach_task_self(), &addr, &region_size, VM_REGION_BASIC_INFO_64,
                       (vm_region_info_t)&info, &info_count, &object_name);
    if (object_name != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object_name);
    if (kr != KERN_SUCCESS) return false;
    // mach_vm_region moves `addr` forward when the query falls in a hole.
    if (addr > queried) return false;
    if (!(info.protection & VM_PROT_READ) || !(info.protection & VM_PROT_WRITE)) return false;
    mach_vm_size_t offset = queried - addr;
    return offset <= region_size && length <= region_size - offset;
}

}  // namespace

uint32_t mr_abi_version(void) { return MR_ABI_VERSION; }

uint64_t mr_capabilities(void) {
    return MR_CAP_VIEWS | MR_CAP_BLIT | MR_CAP_PLANS | MR_CAP_POOLS | MR_CAP_COMPLETION |
           MR_CAP_TUNING | MR_CAP_METAL_INTEROP;
}

void mr_free_error_message(char* msg) { std::free(msg); }

MRStatus mr_compile_library(const char* msl_source, size_t msl_source_len, MRMathMode math_mode,
                            MRLibrary** out_library, char** out_err_msg) {
    if (out_library) *out_library = nullptr;
    return mr_guard(out_err_msg, [&] {
        if (!out_library) throw std::invalid_argument("mr_compile_library: out_library is null");
        if (!msl_source) throw std::invalid_argument("mr_compile_library: msl_source is null");
        CompileOptions options;
        switch (math_mode) {
            case MR_MATH_MODE_SAFE:
                options.math_mode = MathMode::Safe;
                break;
            case MR_MATH_MODE_RELAXED:
                options.math_mode = MathMode::Relaxed;
                break;
            case MR_MATH_MODE_FAST:
                options.math_mode = MathMode::Fast;
                break;
            default:
                throw std::invalid_argument("mr_compile_library: unknown math_mode");
        }
        auto* lib =
            new MRLibrary{runtime().library_for(std::string(msl_source, msl_source_len), options)};
        *out_library = lib;
    });
}

MRStatus mr_cache_stats(MRLibrary* library, MRCacheStats* out, char** error) {
    return mr_guard(error, [&] {
        if (!out) throw std::invalid_argument("mr_cache_stats: null output");
        auto stats = library ? library->library->stats() : runtime().stats();
        *out = {stats.hits, stats.builds, stats.joined, stats.build_seconds};
    });
}

void mr_release_library(MRLibrary* library) { delete library; }

MRStatus mr_get_pipeline(MRLibrary* library, const char* function_name, MRPipeline** out_pipeline,
                         char** out_err_msg) {
    if (out_pipeline) *out_pipeline = nullptr;
    return mr_guard(out_err_msg, [&] {
        if (!out_pipeline) throw std::invalid_argument("mr_get_pipeline: out_pipeline is null");
        if (!library) throw std::invalid_argument("mr_get_pipeline: library is null");
        if (!function_name) throw std::invalid_argument("mr_get_pipeline: function_name is null");
        auto* pipeline = new MRPipeline{library->library->pipeline_for(function_name)};
        *out_pipeline = pipeline;
    });
}

void mr_release_pipeline(MRPipeline* pipeline) { delete pipeline; }

MRStatus mr_device_info(MRDeviceInfo* out_info, char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        if (!out_info) throw std::invalid_argument("mr_device_info: out_info is null");
        MetalRuntime& rt = runtime();
        *out_info = MRDeviceInfo{
            rt.max_threads_per_threadgroup(), rt.max_threadgroup_memory_length(),
            rt.max_buffer_length(),           rt.recommended_max_working_set_size(),
            rt.has_unified_memory(),          rt.supports_non_uniform_threadgroups(),
        };
    });
}

MRStatus mr_pipeline_info(const MRPipeline* pipeline, MRPipelineInfo* out_info,
                          char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        if (!pipeline) throw std::invalid_argument("mr_pipeline_info: pipeline is null");
        if (!out_info) throw std::invalid_argument("mr_pipeline_info: out_info is null");
        const ComputePipeline& p = *pipeline->pipeline;
        *out_info = MRPipelineInfo{
            p.thread_execution_width(),
            p.max_threads_per_threadgroup(),
            p.static_threadgroup_memory_length(),
        };
    });
}

MRStatus mr_buffer_alloc(size_t size_bytes, MRBuffer** out_buffer, char** out_err_msg) {
    if (out_buffer) *out_buffer = nullptr;
    return mr_guard(out_err_msg, [&] {
        if (!out_buffer) throw std::invalid_argument("mr_buffer_alloc: out_buffer is null");
        *out_buffer =
            new MRBuffer{Buffer(runtime().device(), size_bytes), nullptr, 0, false, size_bytes};
    });
}

MRStatus mr_buffer_view(MRBuffer* parent, size_t offset, size_t bytes, MRBuffer** out,
                        char** error) {
    if (out) *out = nullptr;
    return mr_guard(error, [&] {
        if (!parent || !out || offset > parent->logical_size ||
            bytes > parent->logical_size - offset)
            throw std::invalid_argument("mr_buffer_view: invalid parent, output or range");
        auto external = static_cast<char*>(parent->external_ptr);
        auto root = parent->pool ? parent : parent->pooled_root;
        *out = new MRBuffer{Buffer(parent->buffer, parent->external_offset + offset, bytes),
                            external ? external + offset : nullptr,
                            0,
                            parent->owns_copy,
                            bytes,
                            {},
                            root};
        if (root) root->leases.fetch_add(1, std::memory_order_relaxed);
    });
}

void* mr_buffer_contents(const MRBuffer* buffer) {
    if (!buffer) return nullptr;
    return static_cast<char*>(buffer->buffer.contents()) + buffer->external_offset;
}

size_t mr_buffer_size(const MRBuffer* buffer) { return buffer ? buffer->logical_size : 0; }

MRStatus mr_wrap_buffer(void* ptr, size_t size_bytes, MRBuffer** out_buffer, char** out_err_msg) {
    if (out_buffer) *out_buffer = nullptr;
    return mr_guard(out_err_msg, [&] {
        if (!out_buffer) throw std::invalid_argument("mr_wrap_buffer: out_buffer is null");
        if (!ptr && size_bytes > 0) {
            throw std::invalid_argument("mr_wrap_buffer: ptr is null for a nonzero size");
        }

        if (size_bytes > 0) {
            size_t page_size = (size_t)getpagesize();
            uintptr_t addr = (uintptr_t)ptr;
            uintptr_t page_start = addr & ~(uintptr_t)(page_size - 1);
            size_t offset = addr - page_start;
            constexpr size_t max_size = std::numeric_limits<size_t>::max();
            if (size_bytes > std::numeric_limits<uintptr_t>::max() - addr ||
                size_bytes > max_size - offset ||
                offset + size_bytes > max_size - (page_size - 1)) {
                throw std::invalid_argument("mr_wrap_buffer: memory range overflows");
            }
            size_t wrapped_length = ((offset + size_bytes + page_size - 1) / page_size) * page_size;
            if (wrapped_length > std::numeric_limits<uintptr_t>::max() - page_start) {
                throw std::invalid_argument("mr_wrap_buffer: page-rounded memory range overflows");
            }

            if (region_is_mapped_rw((void*)page_start, wrapped_length)) {
                auto* buf =
                    new MRBuffer{Buffer(runtime().device(), (void*)page_start, wrapped_length), ptr,
                                 offset, false, size_bytes};
                *out_buffer = buf;
                return;
            }
        }

        Buffer owned(runtime().device(), size_bytes);
        if (size_bytes > 0) std::memcpy(owned.contents(), ptr, size_bytes);
        auto* buf = new MRBuffer{std::move(owned), ptr, 0, true, size_bytes};
        *out_buffer = buf;
    });
}

MRStatus mr_buffer_flush_to(MRBuffer* buffer, char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        if (!buffer) throw std::invalid_argument("mr_buffer_flush_to: buffer is null");
        if (!buffer->owns_copy) return;
        if (buffer->buffer.size() > 0) {
            std::memcpy(buffer->external_ptr, buffer->buffer.contents(), buffer->buffer.size());
        }
    });
}

Buffer::Buffer(std::shared_ptr<MRBuffer> pooled) : Buffer(pooled->buffer, 0, pooled->logical_size) {
    lease_ = std::move(pooled);
}

struct PoolState {
    std::mutex mutex;
    size_t budget;
    MRPoolStats stats{};
    std::list<std::unique_ptr<MRBuffer>> idle;
};

struct MRPool {
    std::shared_ptr<PoolState> state = std::make_shared<PoolState>();
};

MRStatus mr_pool_create(size_t budget, MRPool** out, char** error) {
    if (out) *out = nullptr;
    return mr_guard(error, [&] {
        if (!out) throw std::invalid_argument("mr_pool_create: null output");
        *out = new MRPool;
        (*out)->state->budget = budget;
    });
}

void mr_release_pool(MRPool* pool) { delete pool; }

MRStatus mr_pool_stats(MRPool* pool, MRPoolStats* out, char** error) {
    return mr_guard(error, [&] {
        if (!out || !pool) throw std::invalid_argument("mr_pool_stats: null handle");
        std::lock_guard lock(pool->state->mutex);
        *out = pool->state->stats;
    });
}

MRStatus mr_pool_acquire(MRPool* pool, size_t bytes, MRBuffer** out, char** error) {
    if (out) *out = nullptr;
    return mr_guard(error, [&] {
        if (!out || !pool) throw std::invalid_argument("mr_pool_acquire: null handle");
        auto& p = *pool->state;
        size_t capacity = 256;
        while (capacity < bytes && capacity <= SIZE_MAX / 2) capacity *= 2;
        auto limit = runtime().max_buffer_length();
        if (capacity > limit) capacity = std::max<size_t>(1, bytes);
        if (capacity < bytes || capacity > limit)
            throw std::invalid_argument("mr_pool_acquire: size exceeds device limit");
        std::unique_lock lock(p.mutex);
        auto it = std::find_if(p.idle.begin(), p.idle.end(),
                               [&](const auto& b) { return b->buffer.size() == capacity; });
        if (it != p.idle.end()) {
            *out = it->release();
            p.idle.erase(it);
            p.stats.retained_bytes -= capacity;
            ++p.stats.reuses;
        } else {
            lock.unlock();
            auto fresh =
                std::unique_ptr<MRBuffer>(new MRBuffer{Buffer(runtime().device(), capacity)});
            lock.lock();
            *out = fresh.release();
            ++p.stats.allocations;
        }
        (*out)->logical_size = bytes;
        (*out)->pool = pool->state;
        p.stats.active_bytes += capacity;
        p.stats.peak_active_bytes = std::max(p.stats.active_bytes, p.stats.peak_active_bytes);
    });
}

void mr_release_buffer(MRBuffer* buffer) {
    if (!buffer) return;
    if (auto* root = buffer->pooled_root) {
        delete buffer;
        buffer = root;
    }
    if (!buffer->pool) {
        delete buffer;
        return;
    }
    if (buffer->leases.fetch_sub(1) != 1) return;
    buffer->leases.store(1);
    std::unique_ptr<MRBuffer> owned(buffer);
    auto p = std::move(buffer->pool);
    std::lock_guard lock(p->mutex);
    size_t capacity = buffer->buffer.size();
    p->stats.active_bytes -= capacity;
    if (capacity > p->budget) return;
    while (p->stats.retained_bytes > p->budget - capacity) {
        p->stats.retained_bytes -= p->idle.back()->buffer.size();
        p->idle.pop_back();
    }
    try {
        p->idle.push_front(std::move(owned));
        p->stats.retained_bytes += capacity;
    } catch (const std::bad_alloc&) {
        // Caching is optional, even when called from a Metal completion handler.
    }
}

MRStatus mr_arena_reserve(MRBuffer* arena, size_t bytes, size_t alignment, size_t* cursor,
                          size_t* offset, char** error) {
    return mr_guard(error, [&] {
        if (!arena || arena->external_ptr || !cursor || !offset || cursor == offset || !alignment ||
            (alignment & (alignment - 1)) || *cursor > SIZE_MAX - (alignment - 1))
            throw std::invalid_argument("mr_arena_reserve: invalid arena, cursor or alignment");
        size_t start = (*cursor + alignment - 1) & ~(alignment - 1);
        if (start > arena->logical_size || bytes > arena->logical_size - start)
            throw std::invalid_argument("mr_arena_reserve: out of space");
        *offset = start;
        *cursor = start + bytes;
    });
}

namespace {

// `who` names the entry point in error messages.
void bind_arguments(Launch& launch, const MRBindings& args, const char* who) {
    if (args.buffer_count != launch.buffers.size() || args.scalar_count != launch.scalars.size() ||
        (args.buffer_count && (!args.buffers || !args.buffer_offsets)) ||
        (args.scalar_count && !args.scalars)) {
        throw std::invalid_argument(std::string(who) + ": invalid argument arrays or counts");
    }
    for (size_t i = 0; i < args.buffer_count; ++i) {
        if (!args.buffers[i]) {
            throw std::invalid_argument(std::string(who) + ": buffers[" + std::to_string(i) +
                                        "] is null");
        }
        const MRBuffer& buffer = *args.buffers[i];
        size_t offset = args.buffer_offsets[i];
        if ((offset >= buffer.logical_size && !(offset == 0 && buffer.logical_size == 0)) ||
            offset > std::numeric_limits<size_t>::max() - buffer.external_offset) {
            throw std::invalid_argument(std::string(who) + ": buffers[" + std::to_string(i) +
                                        "] offset " + std::to_string(offset) +
                                        " is out of bounds for a logical buffer of " +
                                        std::to_string(buffer.logical_size) + " bytes");
        }
        launch.buffers[i] = {&args.buffers[i]->buffer, offset + buffer.external_offset};
    }
    for (size_t i = 0; i < args.scalar_count; ++i) {
        if (!args.scalars[i]) {
            throw std::invalid_argument(std::string(who) + ": scalars[" + std::to_string(i) +
                                        "] is null");
        }
        launch.scalars[i].data = args.scalars[i];
    }
}

Launch build_launch(const MRLaunchDesc* launch_desc, const char* who) {
    if (!launch_desc) throw std::invalid_argument(std::string(who) + ": launch is null");
    if (!launch_desc->pipeline)
        throw std::invalid_argument(std::string(who) + ": launch has no pipeline");
    if (launch_desc->buffer_count && (!launch_desc->buffers || !launch_desc->buffer_offsets)) {
        throw std::invalid_argument(std::string(who) +
                                    ": buffers and buffer_offsets are required when buffer_count "
                                    "is nonzero");
    }
    if (launch_desc->scalar_count && (!launch_desc->scalars || !launch_desc->scalar_sizes)) {
        throw std::invalid_argument(std::string(who) +
                                    ": scalars and scalar_sizes are required when scalar_count is "
                                    "nonzero");
    }
    if (launch_desc->threadgroup_memory_count && !launch_desc->threadgroup_memory) {
        throw std::invalid_argument(std::string(who) +
                                    ": threadgroup_memory is required when its count is nonzero");
    }

    if (launch_desc->buffer_count > 31 ||
        launch_desc->scalar_count > 31 - launch_desc->buffer_count)
        throw std::invalid_argument(std::string(who) + ": Metal allows at most 31 buffer bindings");
    Launch launch;
    launch.pipeline = launch_desc->pipeline->pipeline.get();
    launch.buffers.resize(launch_desc->buffer_count);
    launch.scalars.resize(launch_desc->scalar_count);
    bind_arguments(launch,
                   {launch_desc->buffers, launch_desc->buffer_offsets, launch_desc->buffer_count,
                    launch_desc->scalars, launch_desc->scalar_count},
                   who);
    for (size_t i = 0; i < launch_desc->scalar_count; ++i) {
        launch.scalars[i].size = launch_desc->scalar_sizes[i];
    }
    if (launch_desc->threadgroup_memory_count) {
        launch.threadgroup_memory.assign(
            launch_desc->threadgroup_memory,
            launch_desc->threadgroup_memory + launch_desc->threadgroup_memory_count);
    }
    launch.grid = {launch_desc->grid_x, launch_desc->grid_y, launch_desc->grid_z};

    if (launch_desc->threadgroup_x == 0) {
        launch.threadgroup = launch.pipeline->default_threadgroup(launch.grid);
    } else {
        launch.threadgroup = {launch_desc->threadgroup_x, launch_desc->threadgroup_y,
                              launch_desc->threadgroup_z};
    }
    return launch;
}

}  // namespace

MRStatus mr_tune_threadgroup(const MRLaunchDesc* desc, size_t* out_width, char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        if (!out_width || !desc || desc->threadgroup_x)
            throw std::invalid_argument(
                "mr_tune_threadgroup: expected automatic sizing and output");
        *out_width = tune_threadgroup(runtime(), build_launch(desc, "mr_tune_threadgroup"));
    });
}

MRStatus mr_tune_shape(const MRLaunchDesc* desc, size_t out_xyz[3], char** error) {
    return mr_guard(error, [&] {
        if (!out_xyz || !desc || desc->threadgroup_x)
            throw std::invalid_argument("mr_tune_shape: expected automatic sizing and output");
        auto d = tune_shape(runtime(), build_launch(desc, "mr_tune_shape"));
        out_xyz[0] = d.x;
        out_xyz[1] = d.y;
        out_xyz[2] = d.z;
    });
}

MRStatus mr_dispatch(const MRLaunchDesc* launch_desc, char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        Launch launch = build_launch(launch_desc, "mr_dispatch");
        dispatch(runtime(), launch);
    });
}

struct MRBatch {
    explicit MRBatch(MetalRuntime& rt) : batch(rt) {}
    CommandBatch batch;
};

MRStatus mr_batch_recycle(MRBatch* batch, MRBuffer* buffer, char** error) {
    return mr_guard(error, [&] {
        if (!batch || !buffer || !buffer->pool)
            throw std::invalid_argument("mr_batch_recycle: expected batch and pooled buffer");
        // On discard the captured owner is destroyed without invoking the handler.
        struct Pending {
            MRBuffer* buffer = nullptr;
            ~Pending() { mr_release_buffer(buffer); }
        };
        auto pending = std::make_shared<Pending>();
        pending->buffer = buffer;
        try {
            batch->batch.on_complete(
                [pending](bool) { mr_release_buffer(std::exchange(pending->buffer, nullptr)); });
        } catch (...) {
            pending->buffer = nullptr;
            throw;
        }
    });
}

struct MRPlan {
    std::mutex mutex;
    std::vector<std::shared_ptr<ComputePipeline>> pipelines;
    std::vector<Launch> launches;

    void prepare(const MRLaunchDesc& desc) {
        Launch launch = build_launch(&desc, "mr_plan_create");
        CommandBatch::validate_plan_launch(launch, runtime());
        pipelines.push_back(desc.pipeline->pipeline);
        launches.push_back(std::move(launch));
    }

    void add(CommandBatch& batch, const MRBindings* args) {
        std::lock_guard<std::mutex> lock(mutex);
        // Refresh every borrowed pointer before use, even after a failed replay.
        for (size_t i = 0; i < launches.size(); ++i)
            bind_arguments(launches[i], args[i], "mr_batch_add_plan");
        std::lock_guard<std::mutex> batch_lock(batch.state_mutex_);
        batch.check_open();
        for (const auto& launch : launches) batch.encode_locked(launch);
    }
};

MRStatus mr_plan_create(const MRLaunchDesc* launches, size_t count, MRPlan** out_plan,
                        char** out_err_msg) {
    if (out_plan) *out_plan = nullptr;
    return mr_guard(out_err_msg, [&] {
        if (!launches || !count || !out_plan)
            throw std::invalid_argument("mr_plan_create: expected launches and an output");
        auto plan = std::make_unique<MRPlan>();
        for (size_t i = 0; i < count; ++i) plan->prepare(launches[i]);
        *out_plan = plan.release();
    });
}

void mr_release_plan(MRPlan* plan) { delete plan; }

MRStatus mr_batch_add_plan(MRBatch* batch, MRPlan* plan, const MRBindings* bindings, size_t count,
                           char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        if (!batch || !plan || !bindings || count != plan->launches.size())
            throw std::invalid_argument("mr_batch_add_plan: invalid handles or binding count");
        plan->add(batch->batch, bindings);
    });
}

MRStatus mr_batch_wait(MRBatch* batch, char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        if (!batch) throw std::invalid_argument("mr_batch_wait: batch is null");
        batch->batch.wait();
    });
}

void mr_release_batch(MRBatch* batch) { delete batch; }

MRStatus mr_batch_create(MRBatch** out_batch, char** out_err_msg) {
    if (out_batch) *out_batch = nullptr;
    return mr_guard(out_err_msg, [&] {
        if (!out_batch) throw std::invalid_argument("mr_batch_create: out_batch is null");
        *out_batch = new MRBatch(runtime());
    });
}

MRStatus mr_batch_copy(MRBatch* batch, const MRBuffer* src, size_t from, MRBuffer* dst, size_t to,
                       size_t bytes, char** error) {
    return mr_guard(error, [&] {
        if (!batch || !src || !dst || from > src->logical_size ||
            bytes > src->logical_size - from || to > dst->logical_size ||
            bytes > dst->logical_size - to)
            throw std::invalid_argument("mr_batch_copy: invalid buffer or range");
        auto a = reinterpret_cast<uintptr_t>(mr_buffer_contents(src)) + from;
        auto b = reinterpret_cast<uintptr_t>(mr_buffer_contents(dst)) + to;
        if (std::max(a, b) - std::min(a, b) < bytes)
            throw std::invalid_argument("mr_batch_copy: overlapping ranges");
        batch->batch.copy(src->buffer, src->external_offset + from, dst->buffer,
                          dst->external_offset + to, bytes);
    });
}

MRStatus mr_batch_fill(MRBatch* batch, MRBuffer* dst, size_t offset, size_t bytes, uint8_t value,
                       char** error) {
    return mr_guard(error, [&] {
        if (!batch || !dst || offset > dst->logical_size || bytes > dst->logical_size - offset)
            throw std::invalid_argument("mr_batch_fill: invalid buffer or range");
        batch->batch.fill(dst->buffer, dst->external_offset + offset, bytes, value);
    });
}

MRStatus mr_batch_add(MRBatch* batch, const MRLaunchDesc* launch_desc, char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        if (!batch) throw std::invalid_argument("mr_batch_add: batch is null");
        Launch launch = build_launch(launch_desc, "mr_batch_add");
        batch->batch.add(launch);
    });
}

MRStatus mr_batch_on_complete(MRBatch* batch, MRCompletion callback, void* context, char** error) {
    return mr_guard(error, [&] {
        if (!batch || !callback) throw std::invalid_argument("mr_batch_on_complete: null argument");
        batch->batch.on_complete(
            [callback, context](bool ok) { callback(ok ? MR_OK : MR_ERROR_DISPATCH, context); });
    });
}

MRStatus mr_batch_poll(MRBatch* batch, int* done, char** error) {
    return mr_guard(error, [&] {
        if (!batch || !done) throw std::invalid_argument("mr_batch_poll: null argument");
        *done = batch->batch.poll();
    });
}

MRStatus mr_batch_commit(MRBatch* batch, char** out_err_msg) {
    return mr_guard(out_err_msg, [&] {
        if (!batch) throw std::invalid_argument("mr_batch_commit: batch is null");
        batch->batch.commit();
    });
}

MRStatus mr_metal_device(void** device, char** error) {
    return mr_guard(error, [&] {
        if (!device) throw std::invalid_argument("mr_metal_device: null output");
        *device = runtime().device();
    });
}

MRStatus mr_metal_import_buffer(void* object, size_t offset, size_t bytes, MRBuffer** out,
                                char** error) {
    if (out) *out = nullptr;
    return mr_guard(error, [&] {
        auto buffer = static_cast<MTL::Buffer*>(object);
        if (!out || !buffer || buffer->device() != runtime().device() ||
            buffer->storageMode() != MTL::StorageModeShared)
            throw std::invalid_argument(
                "mr_metal_import_buffer: need shared storage on the runtime device");
        *out = new MRBuffer{Buffer(Buffer(buffer), offset, bytes), nullptr, 0, false, bytes};
    });
}

MRStatus mr_metal_buffer(const MRBuffer* buffer, void** object, size_t* offset, char** error) {
    return mr_guard(error, [&] {
        if (!buffer || !object || !offset)
            throw std::invalid_argument("mr_metal_buffer: null argument");
        *object = buffer->buffer.handle();
        *offset = buffer->buffer.offset() + buffer->external_offset;
    });
}

MRStatus mr_metal_import_pipeline(void* state, void* reflection, MRPipeline** out, char** error) {
    if (out) *out = nullptr;
    return mr_guard(error, [&] {
        auto p = static_cast<MTL::ComputePipelineState*>(state);
        if (!out || !p || !reflection || p->device() != runtime().device())
            throw std::invalid_argument(
                "mr_metal_import_pipeline: expected local pipeline and reflection");
        *out = new MRPipeline{std::make_shared<ComputePipeline>(
            p, static_cast<MTL::ComputePipelineReflection*>(reflection))};
    });
}

MRStatus mr_metal_encode(void* command_buffer, const MRLaunchDesc* desc, char** error) {
    return mr_guard(error, [&] {
        auto cb = static_cast<MTL::CommandBuffer*>(command_buffer);
        if (!cb || cb->device() != runtime().device() ||
            cb->status() != MTL::CommandBufferStatusNotEnqueued)
            throw std::invalid_argument(
                "mr_metal_encode: expected unsubmitted local command buffer");
        CommandBatch batch(runtime(), cb);
        batch.add(build_launch(desc, "mr_metal_encode"));
    });
}
