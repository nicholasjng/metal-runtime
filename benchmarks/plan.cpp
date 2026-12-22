// Native encoding only. Build with clang++ -O3 -std=c++20 -Isrc benchmarks/plan.cpp
// -L<library_dir> -lmetal_runtime -Wl,-rpath,<library_dir> -o /tmp/plan
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "c_api.h"

static void check(MRStatus s) {
    if (s != MR_OK) {
        std::fprintf(stderr, "Metal runtime status %d\n", s);
        std::exit(1);
    }
}

int main() {
    constexpr char src[] = R"(
#include <metal_stdlib>
using namespace metal;
kernel void sum4(device float *a [[buffer(0)]], device float *b [[buffer(1)]],
                 device float *c [[buffer(2)]], device float *d [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {a[i] += b[i]+c[i]+d[i];}
)";
    MRLibrary* lib;
    MRPipeline* pipeline;
    check(mr_compile_library(src, sizeof(src) - 1, MR_MATH_MODE_FAST, &lib, nullptr));
    check(mr_get_pipeline(lib, "sum4", &pipeline, nullptr));
    MRBuffer* buffers[4];
    for (auto& b : buffers) check(mr_buffer_alloc(4096, &b, nullptr));
    size_t offsets[4] = {};
    MRLaunchDesc desc{pipeline, buffers, offsets, 4};
    desc.grid_x = 1024;
    desc.grid_y = desc.grid_z = 1;
    for (size_t n : {1, 8, 64}) {
        std::vector<MRLaunchDesc> seq(n, desc);
        std::vector<MRBindings> bindings(n, {buffers, offsets, 4, nullptr, 0});
        MRPlan* plan;
        check(mr_plan_create(seq.data(), n, &plan, nullptr));
        std::vector<double> times[2];
        for (int trial = 0; trial < 121; ++trial) {
            for (int k = 0; k < 2; ++k) {
                int prepared = (trial + k) % 2;
                MRBatch* batch;
                check(mr_batch_create(&batch, nullptr));
                using Clock = std::chrono::steady_clock;
                auto start = Clock::now();
                for (size_t j = 0; j < 1024; j += n) {
                    if (prepared)
                        check(mr_batch_add_plan(batch, plan, bindings.data(), n, nullptr));
                    else
                        for (auto& item : seq) check(mr_batch_add(batch, &item, nullptr));
                }
                std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
                if (trial >= 20) times[prepared].push_back(elapsed.count() / 1024);
                mr_release_batch(batch);
            }
        }
        for (auto& row : times) std::sort(row.begin(), row.end());
        std::printf("%zu launches: ordinary %.2f ns, planned %.2f ns per launch\n", n, times[0][50],
                    times[1][50]);
        mr_release_plan(plan);
    }
    for (auto b : buffers) mr_release_buffer(b);
    mr_release_pipeline(pipeline);
    mr_release_library(lib);
}
