// Compare 64 serial dependent increments and changing 8-buffer bindings.
// clang++ -O3 -std=c++20 -Isrc -I<metal-cpp> benchmarks/replay.cpp src/metal.cpp
// -framework Metal -framework Foundation -o /tmp/replay
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "metal.h"
int main() {
    AutoreleaseScope scope;
    auto d = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    auto q = NS::TransferPtr(d->newCommandQueue());
    NS::Error* err = nullptr;
    auto l = NS::TransferPtr(d->newLibrary(
        to_ns_string("#include <metal_stdlib>\nusing namespace metal; kernel void k(device uint *a "
                     "[[buffer(0)]], uint i [[thread_position_in_grid]]) {a[i]++;}",
                     "src"),
        nullptr, &err));
    if (!l) return 2;
    auto f = NS::TransferPtr(l->newFunction(to_ns_string("k", "name")));
    auto desc = NS::TransferPtr(MTL::ComputePipelineDescriptor::alloc()->init());
    desc->setComputeFunction(f.get());
    desc->setSupportIndirectCommandBuffers(true);
    auto p = NS::TransferPtr(
        d->newComputePipelineState(desc.get(), MTL::PipelineOptionNone, nullptr, &err));
    if (!p) return 3;
    auto id = NS::TransferPtr(MTL::IndirectCommandBufferDescriptor::alloc()->init());
    id->setCommandTypes(MTL::IndirectCommandTypeConcurrentDispatch);
    id->setInheritBuffers(false);
    id->setInheritPipelineState(false);
    id->setMaxKernelBufferBindCount(1);
    constexpr int n = 64;
    auto icb =
        NS::TransferPtr(d->newIndirectCommandBuffer(id.get(), n, MTL::ResourceStorageModeShared));
    if (!icb) return 4;
    auto b = NS::TransferPtr(d->newBuffer(4096, MTL::ResourceStorageModeShared));
    MTL::Size group(128, 1, 1), grid(8, 1, 1);
    for (int i = 0; i < n; ++i) {
        auto cmd = icb->indirectComputeCommand(i);
        cmd->setComputePipelineState(p.get());
        cmd->setKernelBuffer(b.get(), 0, 0);
        cmd->setBarrier();
        cmd->concurrentDispatchThreadgroups(grid, group);
    }
    std::vector<double> host[2], wall[2], gpu[2], bindings[2];
    using Clock = std::chrono::steady_clock;
    auto ns = [](auto start) {
        return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    };
    for (int i = 0; i < 242; ++i) {
        AutoreleaseScope inner;
        auto a = static_cast<unsigned*>(b->contents());
        std::fill_n(a, 1024, 0);
        int k = i % 2;
        auto start = Clock::now();
        auto cb = q->commandBuffer();
        auto enc = cb->computeCommandEncoder();
        auto t = Clock::now();
        if (k) {
            enc->useResource(b.get(), MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
            enc->executeCommandsInBuffer(icb.get(), NS::Range::Make(0, n));
        } else {
            enc->setComputePipelineState(p.get());
            enc->setBuffer(b.get(), 0, 0);
            for (int j = 0; j < n; ++j) enc->dispatchThreadgroups(grid, group);
        }
        double h = ns(t);
        enc->endEncoding();
        cb->commit();
        cb->waitUntilCompleted();
        double w = ns(start);
        if (cb->status() != MTL::CommandBufferStatusCompleted ||
            !std::all_of(a, a + 1024, [](auto x) { return x == n; }))
            return 5;
        if (i >= 40) {
            host[k].push_back(h / n);
            wall[k].push_back(w / n);
            gpu[k].push_back((cb->GPUEndTime() - cb->GPUStartTime()) * 1e9 / n);
        }
    }
    MTL::Buffer* buf[16];
    for (auto& x : buf) x = d->newBuffer(4096, MTL::ResourceStorageModeShared);
    NS::UInteger off[8] = {};
    for (int i = 0; i < 242; ++i) {
        AutoreleaseScope inner;
        auto enc = q->commandBuffer()->computeCommandEncoder();
        auto start = Clock::now();
        for (int j = 0; j < 512; ++j) {
            auto args = buf + 8 * (j % 2);
            if (i % 2)
                enc->setBuffers(args, off, NS::Range::Make(0, 8));
            else
                for (int s = 0; s < 8; ++s) enc->setBuffer(args[s], 0, s);
        }
        if (i >= 40) bindings[i % 2].push_back(ns(start) / 512);
        enc->endEncoding();
    }
    for (auto x : buf) x->release();
    const char* labels[] = {"host direct/ICB per dispatch", "wall direct/ICB per dispatch",
                            "GPU direct/ICB per dispatch", "eight bindings individual/bulk"};
    int label = 0;
    for (auto pair : {host, wall, gpu, bindings}) {
        printf("%s  ", labels[label++]);
        for (int i = 0; i < 2; ++i) {
            auto& row = pair[i];
            std::sort(row.begin(), row.end());
            printf("%.2f ns ", row[50]);
        }
        puts("");
    }
}
