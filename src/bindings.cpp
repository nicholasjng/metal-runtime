#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "buffer.h"
#include "c_api.h"
#include "dispatch.h"
#include "dtype.h"
#include "errors.h"
#include "library.h"
#include "runtime.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

// A bare int is the 1D case.
using Extent = std::variant<size_t, std::vector<size_t>>;

class PyBuffer;

// Host extents, or a Buffer of three uint32 threadgroup counts (indirect).
using GridArg = std::variant<Extent, PyBuffer*>;

// A buffer binding, optionally at a byte offset.
using BufferArg = std::variant<PyBuffer*, std::pair<PyBuffer*, size_t>>;

Dim3 to_dim3(size_t n, const char*) {
    Dim3 out;
    out.x = n;
    return out;
}

Dim3 to_dim3(const std::vector<size_t>& dims, const char* what) {
    if (dims.empty() || dims.size() > 3) {
        throw std::invalid_argument(std::string(what) + " must have 1 to 3 dimensions, got " +
                                    std::to_string(dims.size()));
    }
    Dim3 out;
    out.x = dims[0];
    if (dims.size() > 1) out.y = dims[1];
    if (dims.size() > 2) out.z = dims[2];
    return out;
}

Dim3 to_dim3(const Extent& extent, const char* what) {
    if (const size_t* n = std::get_if<size_t>(&extent)) return to_dim3(*n, what);
    return to_dim3(std::get<std::vector<size_t>>(extent), what);
}

DType from_dlpack(nb::dlpack::dtype dt) {
    if (dt.lanes != 1) {
        throw std::invalid_argument("vector dtypes are not supported; pass a scalar dtype");
    }
    DType out{dt.code, dt.bits};
    if (!dtype_name(out)) {
        if (out.code == DType::Float && out.bits == 64) {
            throw std::invalid_argument(
                "dtype 'float64' is not supported: Metal has no double-precision type. "
                "Convert with .astype(numpy.float32) before uploading.");
        }
        throw std::invalid_argument("unsupported array dtype (DLPack code " +
                                    std::to_string(out.code) + ", " + std::to_string(out.bits) +
                                    " bits); supported: " + supported_dtype_names());
    }
    return out;
}

nb::dlpack::dtype to_dlpack(DType dt) { return nb::dlpack::dtype{dt.code, dt.bits, 1}; }

void check_scalar_dtype(const HostArray& scalar, size_t position) {
    nb::dlpack::dtype dt = scalar.dtype();
    if (dt.code == DType::Float && dt.bits == 64 && dt.lanes == 1) {
        throw std::invalid_argument(
            "scalars[" + std::to_string(position) +
            "] is a float64, numpy's default: Metal has no double-precision type, and a kernel "
            "expecting a 4-byte scalar would silently read half of it. Pass an explicit width, "
            "e.g. numpy.float32(value).");
    }
    try {
        from_dlpack(dt);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument("scalars[" + std::to_string(position) + "]: " + e.what());
    }
}

size_t checked_element_count(const std::vector<size_t>& shape) {
    size_t count = 1;
    for (size_t dim : shape) {
        if (dim != 0 && count > SIZE_MAX / dim) {
            throw std::invalid_argument("buffer shape is too large: element count overflows");
        }
        count *= dim;
    }
    return count;
}

// An explicit dtype name reinterprets the bytes (`.view` semantics).
DType resolve_dtype(const HostArray& array, const std::optional<std::string>& override_name) {
    if (!override_name) return from_dlpack(array.dtype());

    DType requested = dtype_from_name(*override_name);
    if (array.dtype().lanes != 1) {
        throw std::invalid_argument("vector dtypes are not supported; pass a scalar dtype");
    }
    if (array.itemsize() != requested.itemsize()) {
        throw std::invalid_argument(
            "dtype '" + *override_name + "' is " + std::to_string(requested.itemsize()) +
            " bytes per element, but the array is " + std::to_string(array.itemsize()) +
            "; reinterpreting bytes cannot change element width, so .view() the array to a "
            "matching width first");
    }
    return requested;
}

class PyBuffer {
   public:
    explicit PyBuffer(HostArray array, const std::optional<std::string>& dtype)
        : PyBuffer(std::vector<size_t>(array.shape_ptr(), array.shape_ptr() + array.ndim()),
                   resolve_dtype(array, dtype), /*zero_fill=*/false) {
        std::memcpy(buffer_.contents(), array.data(), array.nbytes());
    }

    static PyBuffer pooled(MRPool* pool, std::vector<size_t> shape, const std::string& dtype) {
        auto dt = dtype_from_name(dtype);
        size_t bytes = checked_byte_count(checked_element_count(shape), dt);
        MRBuffer* b = nullptr;
        if (mr_pool_acquire(pool, bytes, &b, nullptr) != MR_OK)
            throw AllocationError("could not acquire pooled Metal buffer");
        return PyBuffer(std::move(shape), dt,
                        Buffer(std::shared_ptr<MRBuffer>(b, mr_release_buffer)));
    }

    static PyBuffer zeros(std::vector<size_t> shape, const std::string& dtype) {
        return PyBuffer(std::move(shape), dtype_from_name(dtype), /*zero_fill=*/true);
    }

    static PyBuffer empty(std::vector<size_t> shape, const std::string& dtype) {
        return PyBuffer(std::move(shape), dtype_from_name(dtype), /*zero_fill=*/false);
    }

    PyBuffer view(std::vector<size_t> shape, size_t offset,
                  const std::optional<std::string>& name) const {
        DType dtype = name ? dtype_from_name(*name) : dtype_;
        if ((buffer_.offset() + offset) % dtype.itemsize())
            throw std::invalid_argument("view offset must be aligned to the element width");
        size_t bytes = checked_byte_count(checked_element_count(shape), dtype);
        return PyBuffer(std::move(shape), dtype, Buffer(buffer_, offset, bytes));
    }

    // Shape may differ, byte count may not.
    void copy_from(const HostArray& array, const std::optional<std::string>& dtype) {
        DType incoming = resolve_dtype(array, dtype);
        if (incoming != dtype_) {
            throw std::invalid_argument(std::string("copy_from(): array resolves to dtype '") +
                                        dtype_name(incoming) + "', but this buffer holds '" +
                                        this->dtype() +
                                        "'; pass dtype=... to relabel, or match the array dtype");
        }
        if (array.nbytes() != nbytes()) {
            throw std::invalid_argument("copy_from(): array has " + std::to_string(array.nbytes()) +
                                        " bytes, but this buffer holds " +
                                        std::to_string(nbytes()) +
                                        "; copy_from cannot resize an allocation");
        }
        std::memcpy(buffer_.contents(), array.data(), array.nbytes());
    }

    nb::ndarray<nb::numpy> to_numpy(const std::optional<std::string>& dtype) const {
        DType out = dtype_;
        if (dtype) {
            out = dtype_from_name(*dtype);
            if (out.itemsize() != dtype_.itemsize()) {
                throw std::invalid_argument("dtype '" + *dtype + "' is " +
                                            std::to_string(out.itemsize()) +
                                            " bytes per element, but this buffer holds " +
                                            std::to_string(dtype_.itemsize()) + "-byte elements");
            }
        }
        if (out.code == DType::Bfloat) {
            throw nb::type_error(
                "to_numpy(): NumPy has no native bfloat16 dtype. Read the bytes back with "
                "to_numpy(dtype='uint16'), which ml_dtypes can .view() as bfloat16.");
        }
        return nb::ndarray<nb::numpy>(buffer_.contents(), shape_.size(), shape_.data(),
                                      nb::find(*this), nullptr, to_dlpack(out));
    }

    // A raw capsule skips NumPy's dtype table, so bfloat16 exports too.
    nb::ndarray<> to_dlpack_ndarray() const {
        return nb::ndarray<>(buffer_.contents(), shape_.size(), shape_.data(), nb::find(*this),
                             nullptr, to_dlpack(dtype_));
    }

    Buffer* buffer() { return &buffer_; }

    const std::vector<size_t>& shape() const { return shape_; }
    const char* dtype() const { return dtype_name(dtype_); }
    size_t size() const { return nbytes() / dtype_.itemsize(); }
    size_t nbytes() const { return buffer_.size(); }

   private:
    PyBuffer(std::vector<size_t> shape, DType dtype, Buffer buffer)
        : shape_(std::move(shape)), dtype_(dtype), buffer_(std::move(buffer)) {}

    PyBuffer(std::vector<size_t> shape, DType dtype, bool zero_fill)
        : shape_(std::move(shape)),
          dtype_(dtype),
          buffer_(runtime().device(), checked_byte_count(checked_element_count(shape_), dtype_)) {
        if (zero_fill) std::memset(buffer_.contents(), 0, nbytes());
    }

    static size_t checked_byte_count(size_t count, DType dtype) {
        if (count != 0 && dtype.itemsize() > SIZE_MAX / count) {
            throw std::invalid_argument("buffer shape is too large: byte size overflows");
        }
        return count * dtype.itemsize();
    }

    std::vector<size_t> shape_;
    DType dtype_;
    Buffer buffer_;
};

// Python scalars coerce to the declared MSL type; a numpy scalar must match it exactly.
FunctionConstants parse_constants(const nb::dict& constants) {
    FunctionConstants out;
    out.reserve(constants.size());
    for (auto [key, value] : constants) {
        FunctionConstant c;
        c.name = nb::cast<std::string>(key);
        // bool before int: Python bools are ints.
        if (nb::isinstance<nb::bool_>(value)) {
            c.value = nb::cast<bool>(value);
        } else if (nb::isinstance<nb::int_>(value)) {
            int64_t v;
            if (!nb::try_cast<int64_t>(value, v)) {
                throw std::invalid_argument(
                    "function constant '" + c.name +
                    "' is out of range for a signed 64-bit integer; for a larger 'ulong' "
                    "constant, pass numpy.uint64(value)");
            }
            c.value = v;
        } else if (nb::isinstance<nb::float_>(value)) {
            c.value = nb::cast<double>(value);
        } else {
            HostArray scalar;
            if (!nb::try_cast<HostArray>(value, scalar) || scalar.size() != 1) {
                throw std::invalid_argument(
                    "function constant '" + c.name +
                    "' must be a bool, int, float, or a single numpy scalar");
            }
            FunctionConstant::ExactScalar exact{from_dlpack(scalar.dtype())};
            std::memcpy(exact.bytes.data(), scalar.data(), exact.dtype.itemsize());
            c.value = exact;
        }
        out.push_back(std::move(c));
    }
    // Sorted so the cache key is order-independent.
    std::sort(out.begin(), out.end(),
              [](const FunctionConstant& a, const FunctionConstant& b) { return a.name < b.name; });
    return out;
}

class PyPool {
    MRPool* pool_ = nullptr;

   public:
    explicit PyPool(size_t limit) {
        if (mr_pool_create(limit, &pool_, nullptr) != MR_OK)
            throw AllocationError("could not create pool");
    }
    PyPool(const PyPool&) = delete;
    ~PyPool() { mr_release_pool(pool_); }
    PyBuffer empty(std::vector<size_t> shape, const std::string& dtype) {
        return PyBuffer::pooled(pool_, std::move(shape), dtype);
    }
    nb::dict stats() const {
        MRPoolStats s{};
        if (mr_pool_stats(pool_, &s, nullptr) != MR_OK) throw DispatchError("pool stats failed");
        nb::dict out;
        out["allocations"] = s.allocations;
        out["reuses"] = s.reuses;
        out["active_bytes"] = s.active_bytes;
        out["peak_active_bytes"] = s.peak_active_bytes;
        out["retained_bytes"] = s.retained_bytes;
        return out;
    }
};

struct Argument {
    std::string kind;
    std::string dtype;
    Argument(const std::string& kind, const std::string& dtype) : kind(kind), dtype(dtype) {
        if (kind != "read" && kind != "write" && kind != "readwrite" && kind != "scalar")
            throw std::invalid_argument("invalid argument access");
        dtype_from_name(dtype);
    }
};
using Signature = std::optional<std::vector<Argument>>;

class PyKernel {
   public:
    PyKernel(const std::string& msl_source, const std::string& function_name, MathMode math_mode,
             const std::map<std::string, std::string>& defines, const nb::dict& constants,
             Signature signature)
        : signature_(std::move(signature)),
          math_mode_(math_mode),
          library_(runtime().library_for(msl_source, CompileOptions{math_mode, defines})),
          pipeline_(library_->pipeline_for(function_name, parse_constants(constants))) {
        if (!signature_) return;
        bool scalar = false;
        if (signature_->size() > 31) throw std::invalid_argument("too many signature arguments");
        for (size_t i = 0; i < signature_->size(); ++i) {
            const auto& arg = signature_->at(i);
            if (arg.kind == "scalar")
                scalar = true;
            else if (scalar)
                throw std::invalid_argument("signature buffers must precede scalars");
            if (arg.kind == "read" || arg.kind == "scalar") {
                for (const auto& binding : pipeline_->buffer_bindings())
                    if (binding.index == i && !(pipeline_->read_only_slots() & (uint32_t{1} << i)))
                        throw std::invalid_argument(
                            "signature marks writable Metal argument read-only");
            }
        }
    }

    const Signature& signature() const { return signature_; }

    MathMode math_mode() const { return math_mode_; }
    ComputePipeline& pipeline() { return *pipeline_; }
    const std::string& function_name() const { return pipeline_->label(); }

   private:
    Signature signature_;
    MathMode math_mode_;
    std::shared_ptr<Library> library_;  // held: the library cache evicts
    std::shared_ptr<ComputePipeline> pipeline_;
};

// A Launch plus the Python objects it points into, pinned because dispatch
// runs with the GIL released.
struct PreparedLaunch {
    Launch launch;
    std::vector<nb::object> keepalive;
    std::vector<HostArray> scalars;
};

PreparedLaunch prepare(PyKernel& kernel, const GridArg& grid,
                       const std::optional<Extent>& threadgroup,
                       const std::vector<BufferArg>& buffers, std::vector<HostArray> scalars,
                       const std::vector<size_t>& threadgroup_memory, size_t indirect_offset) {
    PreparedLaunch prepared;
    prepared.scalars = std::move(scalars);

    prepared.launch.pipeline = &kernel.pipeline();
    prepared.launch.threadgroup_memory = threadgroup_memory;
    prepared.keepalive.push_back(nb::find(kernel));

    if (PyBuffer* const* indirect = std::get_if<PyBuffer*>(&grid)) {
        if (!threadgroup) {
            throw std::invalid_argument(
                "an indirect grid needs an explicit threadgroup size: the buffer holds "
                "threadgroup counts, so there is no thread total to derive one from");
        }
        prepared.launch.indirect_grid = (*indirect)->buffer();
        prepared.launch.indirect_offset = indirect_offset;
        prepared.launch.threadgroup = to_dim3(*threadgroup, "threadgroup");
        prepared.keepalive.push_back(nb::find(**indirect));
    } else {
        if (indirect_offset != 0) {
            throw std::invalid_argument(
                "indirect_offset is only meaningful when grid is a Buffer of threadgroup counts");
        }
        prepared.launch.grid = to_dim3(std::get<Extent>(grid), "grid");
        prepared.launch.threadgroup =
            threadgroup ? to_dim3(*threadgroup, "threadgroup")
                        : kernel.pipeline().default_threadgroup(prepared.launch.grid);
    }

    const auto& sig = kernel.signature();
    if (sig && sig->size() != buffers.size() + prepared.scalars.size())
        throw std::invalid_argument("signature argument count mismatch");
    prepared.launch.buffers.reserve(buffers.size());
    for (const BufferArg& arg : buffers) {
        PyBuffer* buffer = nullptr;
        size_t offset = 0;
        if (PyBuffer* const* plain = std::get_if<PyBuffer*>(&arg)) {
            buffer = *plain;
        } else {
            const auto& [b, o] = std::get<std::pair<PyBuffer*, size_t>>(arg);
            buffer = b;
            offset = o;
        }
        if (!buffer) throw std::invalid_argument("buffers contains None");
        if (sig) {
            size_t i = prepared.launch.buffers.size();
            const auto& arg = (*sig)[i];
            if (arg.kind == "scalar" || arg.dtype != buffer->dtype() ||
                offset % dtype_from_name(arg.dtype).itemsize())
                throw std::invalid_argument("signature mismatch at buffer " + std::to_string(i));
        }
        prepared.launch.buffers.push_back({buffer->buffer(), offset});
        prepared.keepalive.push_back(nb::find(*buffer));
    }

    prepared.launch.scalars.reserve(prepared.scalars.size());
    for (size_t i = 0; i < prepared.scalars.size(); ++i) {
        const HostArray& scalar = prepared.scalars[i];
        check_scalar_dtype(scalar, i);
        if (sig) {
            const auto& arg = (*sig)[buffers.size() + i];
            if (arg.kind != "scalar" || scalar.size() != 1 ||
                dtype_from_name(arg.dtype) != from_dlpack(scalar.dtype()))
                throw std::invalid_argument("signature mismatch at scalar " + std::to_string(i));
        }
        prepared.launch.scalars.push_back({scalar.data(), scalar.nbytes()});
    }
    return prepared;
}

void run(PyKernel& kernel, const GridArg& grid, const std::optional<Extent>& threadgroup,
         const std::vector<BufferArg>& buffers, std::vector<HostArray> scalars,
         const std::vector<size_t>& threadgroup_memory, size_t indirect_offset) {
    PreparedLaunch prepared = prepare(kernel, grid, threadgroup, buffers, std::move(scalars),
                                      threadgroup_memory, indirect_offset);
    nb::gil_scoped_release release;
    dispatch(runtime(), prepared.launch);
}

class PyPlan {
    FixedPlan plan_;
    std::vector<PreparedLaunch> owners_;
    std::mutex mutex_;
    bool sealed_ = false;

   public:
    void add(PyKernel& kernel, const GridArg& grid, const std::optional<Extent>& threadgroup,
             const std::vector<BufferArg>& buffers, std::vector<HostArray> scalars,
             const std::vector<size_t>& threadgroup_memory, size_t indirect_offset) {
        auto prepared = prepare(kernel, grid, threadgroup, buffers, std::move(scalars),
                                threadgroup_memory, indirect_offset);
        std::lock_guard lock(mutex_);
        if (sealed_) throw std::invalid_argument("plan already replayed");
        owners_.push_back(std::move(prepared));
        try {
            plan_.add(std::move(owners_.back().launch));
        } catch (...) {
            owners_.pop_back();
            throw;
        }
    }
    void replay(CommandBatch& batch) {
        std::lock_guard lock(mutex_);
        plan_.replay(batch);
        sealed_ = true;
    }
};

class PyBatch {
   public:
    explicit PyBatch(bool concurrent) : batch_(runtime(), concurrent) {}

    void add(PyKernel& kernel, const GridArg& grid, const std::optional<Extent>& threadgroup,
             const std::vector<BufferArg>& buffers, std::vector<HostArray> scalars,
             const std::vector<size_t>& threadgroup_memory, size_t indirect_offset) {
        PreparedLaunch prepared = prepare(kernel, grid, threadgroup, buffers, std::move(scalars),
                                          threadgroup_memory, indirect_offset);
        std::lock_guard<std::mutex> lock(keepalive_mutex_);
        batch_.add(prepared.launch);
        // Pinned once each until wait().
        for (nb::object& obj : prepared.keepalive)
            keepalive_.try_emplace(obj.ptr(), std::move(obj));
    }

    void copy(PyBuffer& src, PyBuffer& dst, std::optional<size_t> size, size_t src_offset,
              size_t dst_offset) {
        if (src_offset > src.nbytes()) throw std::invalid_argument("copy exceeds buffer bounds");
        batch_.copy(*src.buffer(), src_offset, *dst.buffer(), dst_offset,
                    size.value_or(src.nbytes() - src_offset));
    }
    void fill(PyBuffer& dst, uint8_t value, std::optional<size_t> size, size_t offset) {
        if (offset > dst.nbytes()) throw std::invalid_argument("fill exceeds buffer bounds");
        batch_.fill(*dst.buffer(), offset, size.value_or(dst.nbytes() - offset), value);
    }

    void add_plan(PyPlan& plan) {
        auto owner = nb::find(plan);
        std::lock_guard lock(keepalive_mutex_);
        keepalive_.try_emplace(owner.ptr(), std::move(owner));
        plan.replay(batch_);
    }

    bool done() { return batch_.poll(); }
    void barrier() { batch_.barrier(); }

    void commit() {
        nb::gil_scoped_release release;
        batch_.commit();
    }

    void wait() {
        {
            nb::gil_scoped_release release;
            batch_.wait();
        }
        // Decref outside the lock: finalizers may re-enter this batch.
        std::unordered_map<PyObject*, nb::object> released;
        {
            std::lock_guard<std::mutex> lock(keepalive_mutex_);
            released.swap(keepalive_);
        }
    }

    // A `with` target or traceback can keep the batch alive long after the body raised.
    void discard() { batch_.discard(); }

    nb::dict metrics() const {
        const auto m = batch_.metrics();
        nb::dict out;
        out["launches"] = m.launches;
        out["blit_bytes"] = m.blit_bytes;
        out["gpu_start"] = m.gpu_start;
        out["gpu_end"] = m.gpu_end;
        return out;
    }
    std::optional<double> gpu_time() const { return batch_.gpu_time(); }

   private:
    CommandBatch batch_;
    std::mutex keepalive_mutex_;
    std::unordered_map<PyObject*, nb::object> keepalive_;
};

#define METAL_RUNTIME_LAUNCH_PARAMS                           \
    "kernel: Kernel, grid: int | Sequence[int] | Buffer, "    \
    "threadgroup: int | Sequence[int] | None = None, "        \
    "buffers: Sequence[Buffer | tuple[Buffer, int]] = [], "   \
    "scalars: Sequence[numpy.ndarray | numpy.generic] = [], " \
    "threadgroup_memory: Sequence[int] = [], indirect_offset: int = 0"

constexpr const char* kLaunchSignature = "def run(" METAL_RUNTIME_LAUNCH_PARAMS ") -> None";
constexpr const char* kAddSignature = "def add(self, " METAL_RUNTIME_LAUNCH_PARAMS ") -> None";

nb::dict device_info() {
    MetalRuntime& rt = runtime();
    nb::dict info;
    info["name"] = rt.device_name();
    info["unified_memory"] = rt.has_unified_memory();
    info["recommended_max_working_set_size"] = rt.recommended_max_working_set_size();
    info["max_threads_per_threadgroup"] = rt.max_threads_per_threadgroup();
    info["max_threadgroup_memory_length"] = rt.max_threadgroup_memory_length();
    info["max_buffer_length"] = rt.max_buffer_length();
    info["supports_non_uniform_threadgroups"] = rt.supports_non_uniform_threadgroups();
    return info;
}

}  // namespace

NB_MODULE(_core, m) {
    // nanobind tries translators most-recent-first, so a derived exception
    // must be registered after its base.
    nb::object metal_error = nb::exception<MetalError>(m, "MetalError");
    metal_error.attr("__doc__") = "Base class of every metal_runtime error.";
    nb::exception<NoDeviceError>(m, "DeviceError", metal_error);
    nb::object compile_error = nb::exception<MSLCompileError>(m, "CompileError", metal_error);
    nb::exception<MSLFunctionNotFoundError>(m, "FunctionNotFoundError", compile_error);
    nb::exception<PipelineBuildError>(m, "PipelineBuildError", compile_error);
    nb::exception<DispatchError>(m, "DispatchError", metal_error);
    nb::exception<CaptureError>(m, "CaptureError", metal_error);
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const AllocationError& e) {
            PyErr_SetString(PyExc_MemoryError, e.what());
        }
    });

    m.def(
        "start_capture", [](const std::string& path) { runtime().start_capture(path); }, "path"_a,
        R"doc(
Start capturing command buffers submitted to this runtime's Metal device.

Parameters
----------
path : str
    Destination path for the .gputrace document.

Raises
------
CaptureError
    Capture is already active, unsupported, or could not be started.
)doc");
    m.def(
        "stop_capture", []() { runtime().stop_capture(); },
        "Stop the active Metal trace capture and write its GPU trace document.");
    m.def(
        "is_capturing", []() { return runtime().is_capturing(); },
        "Whether a Metal trace capture is currently active in this process.");

    m.def("device_info", &device_info,
          R"doc(
Device capabilities and limits.

Returns
-------
dict
    Keys: name, unified_memory, recommended_max_working_set_size,
    max_threads_per_threadgroup, max_threadgroup_memory_length,
    max_buffer_length, supports_non_uniform_threadgroups.
)doc");
    m.def(
        "library_cache_size", []() { return runtime().library_cache_size(); },
        R"doc(
Number of compiled MSL libraries currently cached.

Returns
-------
int
)doc");
    m.def(
        "set_library_cache_limit", [](size_t limit) { runtime().set_library_cache_limit(limit); },
        "limit"_a,
        R"doc(
Cap the library cache size, evicting least-recently-used entries.

Parameters
----------
limit : int
    0 disables eviction.
)doc");
    m.def(
        "clear_library_cache", []() { runtime().clear_library_cache(); },
        "Drop every cached library.");

    nb::class_<PyBuffer>(m, "Buffer")
        .def(nb::init<HostArray, const std::optional<std::string>&>(), "array"_a,
             "dtype"_a = nb::none(),
             R"doc(
Upload a NumPy array into a new device buffer.

Parameters
----------
array : numpy.ndarray
    C-contiguous, any dtype Metal can address; float64 is rejected.
dtype : str, optional
    Relabels the array's bytes rather than converting them (`.view`
    semantics). Element width must match.
)doc")
        .def_static("zeros", &PyBuffer::zeros, "shape"_a, "dtype"_a = "float32",
                    R"doc(
Allocate a zero-filled buffer without an upload.

Parameters
----------
shape : Sequence[int]
dtype : str, optional
    Defaults to "float32".

Returns
-------
Buffer
)doc")
        .def_static("empty", &PyBuffer::empty, "shape"_a, "dtype"_a = "float32",
                    R"doc(
Allocate an uninitialized buffer: no upload, no zero-fill.

Parameters
----------
shape : Sequence[int]
dtype : str, optional
    Defaults to "float32".

Returns
-------
Buffer
)doc")
        .def("copy_from", &PyBuffer::copy_from, "array"_a, "dtype"_a = nb::none(),
             R"doc(
Refill this buffer's allocation in place.

Parameters
----------
array : numpy.ndarray
    Byte count must match this buffer's; shape may differ.
dtype : str, optional
    Relabels rather than converts, like the constructor.

Raises
------
ValueError
    Byte count or resolved dtype doesn't match this buffer.
)doc")
        .def("view", &PyBuffer::view, "shape"_a, "offset"_a = 0, "dtype"_a = nb::none(),
             "Contiguous zero-copy view. Byte offsets are relative to this buffer.")
        .def("to_numpy", &PyBuffer::to_numpy, "dtype"_a = nb::none(),
             R"doc(
A live NumPy view of this buffer's memory. Not a copy.

Parameters
----------
dtype : str, optional
    Relabels the bytes on the way out; element width must match.

Returns
-------
numpy.ndarray

Raises
------
TypeError
    dtype is bfloat16, which NumPy has no native dtype for.
)doc")
        .def(
            "__dlpack__",
            // max_version is advisory: the spec allows an unversioned capsule.
            [](PyBuffer& b, nb::handle stream, nb::handle, nb::handle dl_device,
               std::optional<bool> copy) {
                if (!stream.is_none()) {
                    throw nb::type_error(
                        "Buffer.__dlpack__ only supports stream=None for CPU-accessible Metal "
                        "shared memory");
                }
                std::pair<int, int> device{1, 0};
                if (!dl_device.is_none() &&
                    (!nb::try_cast(dl_device, device) || device != std::pair<int, int>{1, 0})) {
                    throw nb::type_error("Buffer.__dlpack__ only supports dl_device=(1, 0) (CPU)");
                }
                if (copy.value_or(false)) {
                    throw nb::type_error(
                        "Buffer.__dlpack__(copy=True) is unsupported; use Buffer.to_numpy() and "
                        "copy the returned array");
                }
                return b.to_dlpack_ndarray();
            },
            nb::kw_only(), nb::arg("stream").none() = nb::none(),
            nb::arg("max_version").none() = nb::none(), nb::arg("dl_device").none() = nb::none(),
            nb::arg("copy").none() = nb::none(),
            nb::sig("def __dlpack__(self, *, stream: None = None, max_version: tuple[int, int] | "
                    "None = None, dl_device: tuple[int, int] | None = None, copy: bool | None = "
                    "None) -> typing.Any"),
            "DLPack capsule for this buffer's memory. Zero-copy and unversioned; only CPU "
            "export (stream=None, dl_device=(1, 0)) without a copy is supported.")
        .def(
            "__dlpack_device__", [](PyBuffer&) { return nb::make_tuple(1, 0); },
            "DLPack device tuple: (kDLCPU, 0), since Metal's shared storage is "
            "host-addressable.")
        .def_prop_ro(
            "shape", [](const PyBuffer& b) { return nb::tuple(nb::cast(b.shape())); },
            "Array shape.")
        .def_prop_ro("dtype", &PyBuffer::dtype, "dtype name, e.g. 'float32'.")
        .def_prop_ro("size", &PyBuffer::size, "Element count.")
        .def_prop_ro("nbytes", &PyBuffer::nbytes, "Byte count.")
        .def("__repr__", [](const PyBuffer& b) {
            nb::str shape = nb::repr(nb::tuple(nb::cast(b.shape())));
            return "Buffer(shape=" + std::string(shape.c_str()) + ", dtype='" + b.dtype() + "')";
        });

    nb::enum_<MathMode>(m, "MathMode", nb::is_str(),
                        "How much freedom the Metal compiler has to rewrite floating-point "
                        "arithmetic.")
        .str_value("SAFE", MathMode::Safe, "safe",
                   "IEEE semantics. Required for compensated summation and double-single "
                   "arithmetic, whose error terms FAST is free to fold away.")
        .str_value("RELAXED", MathMode::Relaxed, "relaxed",
                   "Permits reassociation like FAST (so it also deletes compensated "
                   "arithmetic), but keeps infinities and NaNs well-defined instead of "
                   "assuming they never occur.")
        .str_value("FAST", MathMode::Fast, "fast",
                   "Metal's default: permits reassociation and flushes denormals.");

    nb::class_<PyPool>(m, "BufferPool")
        .def(nb::init<size_t>(), "limit"_a)
        .def("empty", &PyPool::empty, "shape"_a, "dtype"_a = "float32",
             "Acquire uninitialized shared storage. All aliases keep it checked out.")
        .def("stats", &PyPool::stats);
    nb::class_<Argument>(m, "Argument")
        .def(nb::init<const std::string&, const std::string&>(), "kind"_a, "dtype"_a)
        .def_ro("kind", &Argument::kind)
        .def_ro("dtype", &Argument::dtype);
    nb::class_<PyKernel>(m, "Kernel")
        .def(nb::init<const std::string&, const std::string&, MathMode,
                      const std::map<std::string, std::string>&, const nb::dict&, Signature>(),
             "msl_source"_a, "function_name"_a, "math_mode"_a = MathMode::Fast,
             "defines"_a = std::map<std::string, std::string>(), "constants"_a = nb::dict(),
             "signature"_a = nb::none(),
             R"doc(
Compile MSL source into a dispatchable kernel.

Parameters
----------
msl_source : str
function_name : str
    Entry point within `msl_source`.
math_mode : MathMode, optional
    Defaults to FAST.
defines : Mapping[str, str], optional
    Preprocessor macros, part of the library cache key.
constants : dict, optional
    Function constant values, part of the pipeline cache key.

Raises
------
CompileError
    msl_source doesn't compile.
FunctionNotFoundError
    function_name isn't in msl_source.
)doc")
        .def_prop_ro("signature", &PyKernel::signature, nb::rv_policy::copy)
        .def_prop_ro("function_name", &PyKernel::function_name, "Entry point name.")
        .def_prop_ro("math_mode", &PyKernel::math_mode, "Compiled math mode.")
        .def_prop_ro(
            "max_threads_per_threadgroup",
            [](PyKernel& k) { return k.pipeline().max_threads_per_threadgroup(); },
            "This kernel's own ceiling, which can be below the device maximum.")
        .def_prop_ro(
            "thread_execution_width",
            [](PyKernel& k) { return k.pipeline().thread_execution_width(); },
            "SIMD width for this kernel.")
        .def_prop_ro(
            "static_threadgroup_memory_length",
            [](PyKernel& k) { return k.pipeline().static_threadgroup_memory_length(); },
            "Bytes of threadgroup memory the kernel itself declares, before any "
            "dynamic threadgroup_memory passed to run().")
        .def("__repr__",
             [](PyKernel& k) { return "Kernel(function_name='" + k.function_name() + "')"; });

    m.def(
        "tune_threadgroup",
        [](PyKernel& kernel, size_t grid, const std::vector<BufferArg>& buffers,
           std::vector<HostArray> scalars) {
            auto prepared =
                prepare(kernel, Extent{grid}, std::nullopt, buffers, std::move(scalars), {}, 0);
            nb::gil_scoped_release release;
            return tune_threadgroup(runtime(), std::move(prepared.launch));
        },
        nb::sig("def tune_threadgroup(kernel: Kernel, grid: int, "
                "buffers: Sequence[Buffer | tuple[Buffer, int]] = [], "
                "scalars: Sequence[numpy.ndarray | numpy.generic] = []) -> int"),
        "kernel"_a, "grid"_a, "buffers"_a = std::vector<BufferArg>(),
        "scalars"_a = std::vector<HostArray>(),
        "Repeatedly run a width-independent 1D kernel on replay-safe data and return a group "
        "width.");

    m.def(
        "tune_shape",
        [](PyKernel& kernel, const std::vector<size_t>& grid, const std::vector<BufferArg>& buffers,
           std::vector<HostArray> scalars) {
            auto prepared =
                prepare(kernel, Extent{grid}, std::nullopt, buffers, std::move(scalars), {}, 0);
            nb::gil_scoped_release release;
            auto d = tune_shape(runtime(), std::move(prepared.launch));
            return std::vector<size_t>{d.x, d.y, d.z};
        },
        nb::sig("def tune_shape(kernel: Kernel, grid: Sequence[int], buffers: Sequence[Buffer | "
                "tuple[Buffer, int]] = [], scalars: Sequence[numpy.ndarray | numpy.generic] = []) "
                "-> list[int]"),
        "kernel"_a, "grid"_a, "buffers"_a = std::vector<BufferArg>(),
        "scalars"_a = std::vector<HostArray>(),
        "Repeatedly execute a shape-independent kernel and return three group dimensions.");

    m.def("run", &run, nb::sig(kLaunchSignature), "kernel"_a, "grid"_a,
          "threadgroup"_a = nb::none(), "buffers"_a = std::vector<BufferArg>(),
          "scalars"_a = std::vector<HostArray>(), "threadgroup_memory"_a = std::vector<size_t>(),
          "indirect_offset"_a = 0,
          R"doc(
Dispatch one kernel launch and block until it completes.

Parameters
----------
kernel : Kernel
grid : int or Sequence[int] or Buffer
    Thread count per dimension, or a Buffer of three uint32
    threadgroup counts for an indirect dispatch.
threadgroup : int or Sequence[int], optional
    Explicit threadgroup size. None lets the runtime choose.
buffers : Sequence[Buffer or tuple[Buffer, int]], optional
    Bind in order; a (Buffer, offset) tuple binds at a byte offset
    into that buffer's allocation.
scalars : Sequence[numpy.ndarray or numpy.generic], optional
    Bound inline with setBytes, after buffers.
threadgroup_memory : Sequence[int], optional
    Byte size for each [[threadgroup(i)]] allocation.
indirect_offset : int, optional
    Byte offset into `grid` when it is a Buffer.

Raises
------
ValueError
    The launch doesn't satisfy the kernel's own binding reflection.
DispatchError
    The GPU aborted the command buffer.
)doc");

    nb::class_<PyPlan>(m, "Plan")
        .def(nb::init<>())
        .def("add", &PyPlan::add, nb::sig(kAddSignature), "kernel"_a, "grid"_a,
             "threadgroup"_a = nb::none(), "buffers"_a = std::vector<BufferArg>(),
             "scalars"_a = std::vector<HostArray>(), "threadgroup_memory"_a = std::vector<size_t>(),
             "indirect_offset"_a = 0,
             "Record a launch. Plan pins buffers and reads scalar array contents at replay.");

    nb::class_<PyBatch>(m, "Batch")
        // A full command queue blocks until a slot frees, so not with the GIL held.
        .def(nb::init<bool>(), "concurrent"_a = false, nb::call_guard<nb::gil_scoped_release>(),
             R"doc(
Encode several launches into one command buffer.

Parameters
----------
concurrent : bool, optional
    Lets independent launches overlap on the GPU; ordering then only
    exists across barrier(). Defaults to False (serial).
)doc")
        .def("add", &PyBatch::add, nb::sig(kAddSignature), "kernel"_a, "grid"_a,
             "threadgroup"_a = nb::none(), "buffers"_a = std::vector<BufferArg>(),
             "scalars"_a = std::vector<HostArray>(), "threadgroup_memory"_a = std::vector<size_t>(),
             "indirect_offset"_a = 0,
             R"doc(
Encode one launch into this batch. Same parameters as run().

Raises
------
DispatchError
    This batch has already been committed.
)doc")
        .def("copy", &PyBatch::copy, "src"_a, "dst"_a, "size"_a = nb::none(), "src_offset"_a = 0,
             "dst_offset"_a = 0,
             "Copy bytes, defaulting to the remainder of src. Overlap is invalid.")
        .def("fill", &PyBatch::fill, "dst"_a, "value"_a = 0, "size"_a = nb::none(), "offset"_a = 0,
             "Repeat a byte value over a range, defaulting to the remainder of dst.")
        .def("add_plan", &PyBatch::add_plan, "plan"_a,
             "Encode the plan in order. The first replay seals the plan.")
        .def("barrier", &PyBatch::barrier,
             "Order buffer writes across a concurrent batch. Meaningless on a "
             "serial (default) batch.")
        .def("done", &PyBatch::done, "Poll for GPU completion without submitting.")
        .def("commit", &PyBatch::commit, "Close encoding and submit without blocking.")
        .def("wait", &PyBatch::wait,
             R"doc(
Commit if needed, then block until the GPU is done.

Raises
------
DispatchError
    The command buffer faulted.
)doc")
        .def_prop_ro("metrics", &PyBatch::metrics,
                     "Dispatch counts, blit bytes and GPU timestamps in seconds after waiting.")
        .def_prop_ro("gpu_time", &PyBatch::gpu_time,
                     "Device-side execution seconds for the whole batch, set by wait().")
        .def(
            "__enter__", [](PyBatch& b) { return &b; }, nb::rv_policy::reference_internal,
            nb::sig("def __enter__(self) -> typing.Self"), "Returns self.")
        .def(
            "__exit__",
            [](PyBatch& b, nb::handle exc_type, nb::handle, nb::handle) {
                if (exc_type.is_none()) {
                    b.wait();
                } else {
                    b.discard();
                }
            },
            nb::arg("exc_type").none(), nb::arg("exc_value").none(), nb::arg("traceback").none(),
            nb::sig("def __exit__(self, exc_type: type[BaseException] | None, exc_value: "
                    "BaseException | None, traceback: types.TracebackType | None) -> None"),
            "Waits on the batch if the body didn't raise; otherwise discards it "
            "without committing.");
}
