#include "dispatch.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "errors.h"
#include "metal.h"
#include "runtime.h"

namespace {

// Metal's ceiling on a setBytes argument.
constexpr size_t kMaxInlineScalarBytes = 4096;

// Threadgroup memory allocations are sized in 16-byte units.
constexpr size_t kThreadgroupMemoryAlignment = 16;

// MTLDispatchThreadgroupsIndirectArguments: three uint32 threadgroup counts.
constexpr size_t kIndirectArgumentsSize = 3 * sizeof(uint32_t);

std::string to_string(Dim3 d) {
    return "(" + std::to_string(d.x) + ", " + std::to_string(d.y) + ", " + std::to_string(d.z) +
           ")";
}

size_t rounded_threadgroup_length(size_t length) {
    if (length > std::numeric_limits<size_t>::max() - (kThreadgroupMemoryAlignment - 1)) {
        throw std::invalid_argument("dispatch: threadgroup memory allocation overflows");
    }
    return (length + kThreadgroupMemoryAlignment - 1) / kThreadgroupMemoryAlignment *
           kThreadgroupMemoryAlignment;
}

// Host-side checks for what Metal would fault, abort or misbehave on. Check
// order decides which error a launch with several faults reports.
void validate(const Launch& launch, bool non_uniform, size_t max_threadgroup_memory) {
    const ComputePipeline* pipeline = launch.pipeline;
    if (!pipeline) throw std::invalid_argument("dispatch: launch has no pipeline");

    const Dim3 grid = launch.grid;
    const Dim3 tg = launch.threadgroup;
    if (!launch.indirect_grid && (grid.x == 0 || grid.y == 0 || grid.z == 0)) {
        throw std::invalid_argument("dispatch: grid " + to_string(grid) +
                                    " must be non-zero in every dimension");
    }
    if (tg.x == 0 || tg.y == 0 || tg.z == 0) {
        throw std::invalid_argument("dispatch: threadgroup " + to_string(tg) +
                                    " must be non-zero in every dimension");
    }
    size_t max_total = pipeline->max_threads_per_threadgroup();
    if (tg.x > max_total || tg.y > max_total || tg.z > max_total || tg.volume() > max_total) {
        throw std::invalid_argument("dispatch: threadgroup " + to_string(tg) + " has " +
                                    std::to_string(tg.volume()) +
                                    " threads, but this kernel supports at most " +
                                    std::to_string(max_total) + " per threadgroup");
    }

    size_t binding_count = launch.buffers.size() + launch.scalars.size();
    if (binding_count > 31) {
        throw std::invalid_argument("dispatch: " + std::to_string(binding_count) +
                                    " buffer bindings requested, but Metal allows at most 31");
    }
    // A used binding the launch doesn't cover reads unbound memory.
    for (const BindingInfo& binding : pipeline->buffer_bindings()) {
        if (binding.index >= binding_count) {
            throw std::invalid_argument(
                "dispatch: kernel '" + pipeline->label() + "' reads argument '" + binding.name +
                "' at buffer index " + std::to_string(binding.index) + ", but only " +
                std::to_string(binding_count) +
                " bindings were provided (buffers bind first, scalars after)");
        }
    }
    for (const BindingInfo& binding : pipeline->threadgroup_bindings()) {
        if (binding.index >= launch.threadgroup_memory.size()) {
            throw std::invalid_argument("dispatch: kernel '" + pipeline->label() +
                                        "' uses threadgroup memory '" + binding.name +
                                        "' at index " + std::to_string(binding.index) +
                                        "; pass its byte size in threadgroup_memory");
        }
    }

    // Static and dynamic threadgroup memory share one budget; exceeding it
    // downstream is a process abort (Metal API validation), not an error.
    size_t threadgroup_total = pipeline->static_threadgroup_memory_length();
    for (size_t length : launch.threadgroup_memory) {
        size_t rounded = rounded_threadgroup_length(length);
        if (threadgroup_total > max_threadgroup_memory ||
            rounded > max_threadgroup_memory - threadgroup_total) {
            throw std::invalid_argument(
                "dispatch: threadgroup memory exceeds this device's budget of " +
                std::to_string(max_threadgroup_memory) + " bytes per threadgroup");
        }
        threadgroup_total += rounded;
    }
    if (threadgroup_total > max_threadgroup_memory) {
        throw std::invalid_argument(
            "dispatch: " + std::to_string(threadgroup_total) +
            " bytes of threadgroup memory requested (including " +
            std::to_string(pipeline->static_threadgroup_memory_length()) +
            " bytes of static allocations in the kernel), but this device supports at most " +
            std::to_string(max_threadgroup_memory) + " bytes per threadgroup");
    }

    for (const Launch::Scalar& scalar : launch.scalars) {
        if (scalar.size > kMaxInlineScalarBytes) {
            throw std::invalid_argument("dispatch: inline scalar of " +
                                        std::to_string(scalar.size) + " bytes exceeds Metal's " +
                                        std::to_string(kMaxInlineScalarBytes) +
                                        "-byte setBytes limit; pass it as a Buffer instead");
        }
    }
    // Reflection reports `constant T&` and `constant T*` alike, so a scalar
    // may be an array of T, but anything narrower makes the kernel read past it.
    for (const BindingInfo& binding : pipeline->buffer_bindings()) {
        if (binding.index < launch.buffers.size() || binding.data_size == 0) continue;
        size_t position = binding.index - launch.buffers.size();
        size_t size = launch.scalars[position].size;
        if (size < binding.data_size || size % binding.data_size != 0) {
            throw std::invalid_argument(
                "dispatch: scalars[" + std::to_string(position) + "] is " + std::to_string(size) +
                " bytes, but kernel '" + pipeline->label() + "' declares '" + binding.name +
                "' at buffer index " + std::to_string(binding.index) + " with " +
                std::to_string(binding.data_size) + "-byte elements");
        }
    }
    for (size_t i = 0; i < launch.buffers.size(); ++i) {
        const auto& [buffer, offset] = launch.buffers[i];
        if (offset >= buffer->size() && !(offset == 0 && buffer->size() == 0)) {
            throw std::invalid_argument(
                "dispatch: buffers[" + std::to_string(i) + "] offset " + std::to_string(offset) +
                " is out of bounds for a buffer of " + std::to_string(buffer->size()) + " bytes");
        }
    }

    if (launch.indirect_grid) {
        size_t size = launch.indirect_grid->size();
        if ((launch.indirect_grid->offset() + launch.indirect_offset) % 4 != 0 ||
            launch.indirect_offset > size ||
            kIndirectArgumentsSize > size - launch.indirect_offset) {
            throw std::invalid_argument(
                "dispatch: indirect grid arguments need " + std::to_string(kIndirectArgumentsSize) +
                " bytes at a 4-byte-aligned offset, but offset " +
                std::to_string(launch.indirect_offset) + " into a buffer of " +
                std::to_string(size) + " bytes doesn't provide that");
        }
    } else if (!non_uniform && (grid.x % tg.x || grid.y % tg.y || grid.z % tg.z)) {
        throw std::invalid_argument(
            "dispatch: this GPU does not support non-uniform threadgroups, so grid " +
            to_string(grid) + " must divide evenly by threadgroup " + to_string(tg));
    }
}

}  // namespace

ComputePipeline::ComputePipeline(MTL::Device* device, MTL::Function* function,
                                 const std::string& label)
    : label_(label) {
    AutoreleaseScope scope;
    NS::Error* error = nullptr;

    // Binding reflection backs the host-side launch validation in add().
    MTL::ComputePipelineReflection* reflection = nullptr;
    pipeline_ = NS::TransferPtr(device->newComputePipelineState(
        function, MTL::PipelineOptionBindingInfo, &reflection, &error));
    if (!pipeline_) {
        throw PipelineBuildError("failed to build compute pipeline: " + describe(error));
    }
    read_limits(reflection);
}

ComputePipeline::ComputePipeline(MTL::ComputePipelineState* state,
                                 MTL::ComputePipelineReflection* reflection)
    : pipeline_(NS::RetainPtr(state)), label_("imported pipeline") {
    read_limits(reflection);
}

void ComputePipeline::read_limits(MTL::ComputePipelineReflection* reflection) {
    max_threads_per_threadgroup_ = pipeline_->maxTotalThreadsPerThreadgroup();
    thread_execution_width_ = pipeline_->threadExecutionWidth();
    static_threadgroup_memory_length_ = pipeline_->staticThreadgroupMemoryLength();

    if (reflection) {
        NS::Array* bindings = reflection->bindings();
        for (NS::UInteger i = 0; i < bindings->count(); ++i) {
            auto* binding = (MTL::Binding*)bindings->object(i);
            if (!binding->isUsed()) continue;
            BindingInfo info{binding->index(), binding->name()->utf8String()};
            if (binding->type() == MTL::BindingTypeBuffer) {
                info.data_size = ((MTL::BufferBinding*)binding)->bufferDataSize();
                if (info.index < 31 && binding->access() == MTL::BindingAccessReadOnly)
                    read_only_slots_ |= uint32_t{1} << info.index;
                buffer_bindings_.push_back(std::move(info));
            } else if (binding->type() == MTL::BindingTypeThreadgroupMemory) {
                threadgroup_bindings_.push_back(std::move(info));
            }
        }
    }
}

ComputePipeline::~ComputePipeline() = default;

Dim3 ComputePipeline::default_threadgroup(Dim3 grid) const {
    size_t max_total = std::max<size_t>(max_threads_per_threadgroup(), 1);
    size_t width = std::max<size_t>(thread_execution_width(), 1);

    Dim3 tg;
    if (grid.y <= 1 && grid.z <= 1) {
        // Whole SIMD groups, as many as the kernel's register budget allows,
        // but never more threads than there is work to do.
        size_t total = (max_total / width) * width;
        if (total == 0) total = max_total;
        tg.x = std::max<size_t>(std::min(grid.x, total), 1);
        return tg;
    }
    // 2D/3D: one SIMD group along x, then spend what's left on y and z.
    tg.x = std::max<size_t>(std::min(grid.x, width), 1);
    tg.y = std::max<size_t>(std::min(grid.y, max_total / tg.x), 1);
    tg.z = std::max<size_t>(std::min(grid.z, max_total / (tg.x * tg.y)), 1);
    return tg;
}

CommandBatch::CommandBatch(MetalRuntime& rt, bool concurrent)
    : non_uniform_(rt.supports_non_uniform_threadgroups()),
      max_threadgroup_memory_(rt.max_threadgroup_memory_length()) {
    AutoreleaseScope scope;
    MTL::CommandQueue* queue = rt.queue();

    // Both come back autoreleased and the batch outlives this pool, so retain.
    command_buffer_ = NS::RetainPtr(queue->commandBuffer());
    if (!command_buffer_) {
        throw DispatchError("could not create a Metal command buffer");
    }
    concurrent_ = concurrent;
}

CommandBatch::CommandBatch(MetalRuntime& rt, MTL::CommandBuffer* external)
    : concurrent_(false),
      command_buffer_(NS::RetainPtr(external)),
      non_uniform_(rt.supports_non_uniform_threadgroups()),
      max_threadgroup_memory_(rt.max_threadgroup_memory_length()) {}

void CommandBatch::pin(const Buffer& b) {
    const auto& lease = b.lease();
    if (!lease || pinned_.count(lease.get())) return;
    // Metal retains the MTLBuffer but cannot see the pool's reuse policy.
    command_buffer_->addCompletedHandler(
        [owner = lease](MTL::CommandBuffer*) mutable { owner.reset(); });
    pinned_.insert(lease.get());
}

void CommandBatch::end_encoding() {
    if (encoder_) {
        encoder_->endEncoding();
        encoder_.reset();
        pipeline_ = nullptr;
        std::fill_n(buffers_, 31, nullptr);
        scalar_slots_ = 0;
    }
    if (blit_) {
        blit_->endEncoding();
        blit_.reset();
    }
}

void CommandBatch::compute() {
    if (encoder_) return;
    end_encoding();
    AutoreleaseScope scope;
    encoder_ = NS::RetainPtr(
        concurrent_ ? command_buffer_->computeCommandEncoder(MTL::DispatchTypeConcurrent)
                    : command_buffer_->computeCommandEncoder());
    if (!encoder_) throw DispatchError("could not create a Metal compute command encoder");
}

void CommandBatch::blit() {
    if (blit_) return;
    end_encoding();
    AutoreleaseScope scope;
    blit_ = NS::RetainPtr(command_buffer_->blitCommandEncoder());
    if (!blit_) throw DispatchError("could not create a Metal blit encoder");
}

CommandBatch::~CommandBatch() { end_encoding(); }

void CommandBatch::copy(const Buffer& src, size_t from, Buffer& dst, size_t to, size_t bytes) {
    std::lock_guard lock(state_mutex_);
    check_open();
    if (from > src.size() || bytes > src.size() - from || to > dst.size() ||
        bytes > dst.size() - to)
        throw std::invalid_argument("copy exceeds buffer bounds");
    if (!bytes) return;
    from += src.offset();
    to += dst.offset();
    if (src.handle() == dst.handle() && std::max(from, to) - std::min(from, to) < bytes)
        throw std::invalid_argument("overlapping Metal buffer copy");
    blit();
    pin(src);
    pin(dst);
    metrics_.blit_bytes += bytes;
    blit_->copyFromBuffer(src.handle(), from, dst.handle(), to, bytes);
}

void CommandBatch::fill(Buffer& dst, size_t offset, size_t bytes, uint8_t value) {
    std::lock_guard lock(state_mutex_);
    check_open();
    if (offset > dst.size() || bytes > dst.size() - offset)
        throw std::invalid_argument("fill exceeds buffer bounds");
    if (!bytes) return;
    blit();
    pin(dst);
    metrics_.blit_bytes += bytes;
    blit_->fillBuffer(dst.handle(), NS::Range::Make(dst.offset() + offset, bytes), value);
}

void CommandBatch::validate_plan_launch(const Launch& launch, const MetalRuntime& rt) {
    validate(launch, rt.supports_non_uniform_threadgroups(), rt.max_threadgroup_memory_length());
}

void CommandBatch::check_open() const {
    if (committed_ || discarded_) {
        throw DispatchError(std::string("cannot add to a batch that has already been ") +
                            (committed_ ? "committed" : "discarded"));
    }
}

void CommandBatch::add(const Launch& launch) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    check_open();
    validate(launch, non_uniform_, max_threadgroup_memory_);
    encode_locked(launch);
}

void CommandBatch::encode_locked(const Launch& launch) {
    compute();
    ++metrics_.launches;
    if (pipeline_ != launch.pipeline->handle()) {
        pipeline_ = launch.pipeline->handle();
        encoder_->setComputePipelineState(pipeline_);
    }
    NS::UInteger index = 0;
    // A wide, changing argument list amortizes setBuffers. Keep the
    // individual state cache for fixed bindings and offset-only updates.
    if (launch.buffers.size() >= 8 && buffers_[0] != launch.buffers.front().buffer->handle() &&
        buffers_[1] != launch.buffers[1].buffer->handle()) {
        for (const auto& [buffer, offset] : launch.buffers) {
            if (buffer->lease()) pin(*buffer);
            buffers_[index] = buffer->handle();
            offsets_[index++] = buffer->offset() + offset;
        }
        encoder_->setBuffers(buffers_, offsets_, NS::Range::Make(0, index));
    } else {
        for (const auto& [buffer, relative] : launch.buffers) {
            const size_t offset = buffer->offset() + relative;
            if (buffers_[index] != buffer->handle()) {
                if (buffer->lease()) pin(*buffer);
                encoder_->setBuffer(buffer->handle(), offset, index);
                buffers_[index] = buffer->handle();
            } else if (offset != offsets_[index]) {
                encoder_->setBufferOffset(offset, index);
            }
            offsets_[index++] = offset;
        }
    }
    uint32_t next_slots = 0;
    for (const auto& scalar : launch.scalars) {
        const uint32_t bit = uint32_t{1} << index;
        if (scalar.size == sizeof(uint32_t) && (launch.pipeline->read_only_slots() & bit)) {
            uint32_t bits;
            std::memcpy(&bits, scalar.data, sizeof(bits));
            next_slots |= bit;
            if ((scalar_slots_ & bit) && scalar_bits_[index] == bits) {
                ++index;
                continue;
            }
            scalar_bits_[index] = bits;
        }
        buffers_[index] = nullptr;  // setBytes replaces any buffer at this slot.
        encoder_->setBytes(scalar.data, scalar.size, index++);
    }
    scalar_slots_ = next_slots;
    for (size_t i = 0; i < launch.threadgroup_memory.size(); ++i) {
        encoder_->setThreadgroupMemoryLength(
            rounded_threadgroup_length(launch.threadgroup_memory[i]), i);
    }

    const Dim3 grid = launch.grid;
    const Dim3 tg = launch.threadgroup;
    MTL::Size mtl_tg = MTL::Size::Make(tg.x, tg.y, tg.z);
    if (launch.indirect_grid) {
        pin(*launch.indirect_grid);
        encoder_->dispatchThreadgroups(launch.indirect_grid->handle(),
                                       launch.indirect_grid->offset() + launch.indirect_offset,
                                       mtl_tg);
    } else if (non_uniform_) {
        encoder_->dispatchThreads(MTL::Size::Make(grid.x, grid.y, grid.z), mtl_tg);
    } else {
        encoder_->dispatchThreadgroups(MTL::Size::Make(grid.x / tg.x, grid.y / tg.y, grid.z / tg.z),
                                       mtl_tg);
    }
}

void FixedPlan::add(Launch launch) {
    CommandBatch::validate_plan_launch(launch, runtime());
    launches_.push_back(std::move(launch));
}

void FixedPlan::replay(CommandBatch& batch) const {
    if (launches_.empty()) throw std::invalid_argument("cannot replay an empty plan");
    std::lock_guard lock(batch.state_mutex_);
    batch.check_open();
    for (const auto& launch : launches_) batch.encode_locked(launch);
}

void CommandBatch::barrier() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (committed_ || discarded_) {
        throw DispatchError(std::string("cannot add a barrier to a batch that has already been ") +
                            (committed_ ? "committed" : "discarded"));
    }
    if (encoder_) encoder_->memoryBarrier(MTL::BarrierScopeBuffers);
}

void CommandBatch::on_complete(std::function<void(bool)> handler) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    check_open();
    command_buffer_->addCompletedHandler([handler = std::move(handler)](MTL::CommandBuffer* cb) {
        AutoreleaseScope scope;
        handler(cb->status() == MTL::CommandBufferStatusCompleted);
    });
}

bool CommandBatch::poll() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!committed_) return false;
    auto status = command_buffer_->status();
    if (status == MTL::CommandBufferStatusError)
        throw DispatchError("kernel execution failed: " + describe(command_buffer_->error()));
    return status == MTL::CommandBufferStatusCompleted;
}

void CommandBatch::commit() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    commit_locked();
}

void CommandBatch::commit_locked() {
    if (discarded_) throw DispatchError("this batch was discarded without being committed");
    if (committed_) return;
    committed_ = true;

    AutoreleaseScope scope;
    end_encoding();
    command_buffer_->commit();
}

void CommandBatch::wait() {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        commit_locked();
    }
    {
        // Every caller blocks; waitUntilCompleted returns at once on a finished buffer.
        AutoreleaseScope scope;
        command_buffer_->waitUntilCompleted();
    }

    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!gpu_time_) {
        metrics_.gpu_start = command_buffer_->GPUStartTime();
        metrics_.gpu_end = command_buffer_->GPUEndTime();
        gpu_time_ = metrics_.gpu_end - metrics_.gpu_start;
    }

    if (command_buffer_->status() == MTL::CommandBufferStatusError) {
        throw DispatchError("kernel execution failed: " + describe(command_buffer_->error()));
    }
}

void CommandBatch::discard() {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (committed_ || discarded_) return;
    discarded_ = true;

    // The queue counts uncommitted command buffers against its limit too.
    AutoreleaseScope scope;
    end_encoding();
    command_buffer_.reset();
}

void dispatch(MetalRuntime& rt, const Launch& launch) {
    CommandBatch batch(rt);
    batch.add(launch);
    batch.wait();
}

size_t tune_threadgroup(MetalRuntime& rt, Launch launch) {
    if (!launch.pipeline || !launch.grid.x || launch.grid.y != 1 || launch.grid.z != 1 ||
        launch.indirect_grid || !launch.threadgroup_memory.empty()) {
        throw std::invalid_argument("tuning requires a direct 1D grid without dynamic scratch");
    }
    return tune_shape(rt, std::move(launch)).x;
}

Dim3 tune_shape(MetalRuntime& rt, Launch launch) {
    auto grid = launch.grid;
    if (!launch.pipeline || !grid.x || !grid.y || !grid.z || launch.indirect_grid ||
        !launch.threadgroup_memory.empty())
        throw std::invalid_argument("tuning requires a direct grid without dynamic scratch");
    const auto legal = [&](Dim3 d) {
        return rt.supports_non_uniform_threadgroups() ||
               (!(grid.x % d.x) && !(grid.y % d.y) && !(grid.z % d.z));
    };
    auto initial = launch.pipeline->default_threadgroup(grid);
    std::vector<Dim3> shapes{legal(initial) ? initial : Dim3{}};
    auto consider = [&](Dim3 d) {
        if (d.x > grid.x || d.y > grid.y || d.z > grid.z ||
            d.volume() > launch.pipeline->max_threads_per_threadgroup() ||
            d.volume() % std::max<size_t>(1, launch.pipeline->thread_execution_width()) ||
            !legal(d))
            return;
        if (d.x != initial.x || d.y != initial.y || d.z != initial.z) shapes.push_back(d);
    };
    if (grid.y == 1 && grid.z == 1) {
        for (size_t n : {64, 128, 256, 512}) consider({n, 1, 1});
    } else {
        for (Dim3 d : {Dim3{8, 8, 1}, Dim3{16, 8, 1}, Dim3{16, 16, 1}, Dim3{32, 4, 1},
                       Dim3{32, 8, 1}, Dim3{4, 4, 4}, Dim3{8, 4, 4}, Dim3{8, 8, 4}, Dim3{16, 4, 2}})
            consider(d);
    }
    auto measure = [&](Dim3 shape, size_t repeats) {
        launch.threadgroup = shape;
        CommandBatch batch(rt);
        for (size_t i = 0; i < repeats; ++i) batch.add(launch);
        batch.wait();
        return batch.gpu_time().value();
    };

    // Warm up every candidate. Amortize timestamp noise on short kernels,
    // but avoid multiplying the cost of long-running ones.
    double slowest = 0;
    for (auto shape : shapes) slowest = std::max(slowest, measure(shape, 1));
    const size_t repeats = std::clamp(0.0005 / std::max(slowest, 1e-6), 1.0, 64.0);
    std::vector<std::vector<double>> samples(shapes.size());
    for (size_t round = 0; round < 5; ++round) {
        for (size_t j = 0; j < shapes.size(); ++j) {
            size_t i = (j + round) % shapes.size();
            samples[i].push_back(measure(shapes[i], repeats));
        }
    }
    size_t best = 0;
    for (size_t i = 0; i < shapes.size(); ++i) {
        auto& row = samples[i];
        std::sort(row.begin(), row.end());
        if (row[2] > 0 && row[2] < samples[best][2]) best = i;
    }
    // Keep the default for small differences or unavailable timestamps.
    return samples[best][2] < 0.95 * samples[0][2] ? shapes[best] : shapes[0];
}
