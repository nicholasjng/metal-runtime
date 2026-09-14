// Compare descriptor builds using a re-opened binary archive and the driver cache.
// Supply a fresh path inside a temporary directory.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "metal.h"
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    AutoreleaseScope scope;
    auto d = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    NS::Error* err = nullptr;
    auto l = NS::TransferPtr(d->newLibrary(
        to_ns_string("#include <metal_stdlib>\nusing namespace metal; kernel void k(device float "
                     "*a [[buffer(0)]], uint i [[thread_position_in_grid]]) {a[i]=tanh(a[i]);}",
                     "src"),
        nullptr, &err));
    if (!l) return 2;
    auto f = NS::TransferPtr(l->newFunction(to_ns_string("k", "name")));
    auto desc = NS::TransferPtr(MTL::ComputePipelineDescriptor::alloc()->init());
    desc->setComputeFunction(f.get());
    auto ad = NS::TransferPtr(MTL::BinaryArchiveDescriptor::alloc()->init());
    auto url = NS::URL::fileURLWithPath(to_ns_string(argv[1], "archive"));
    auto archive = NS::TransferPtr(d->newBinaryArchive(ad.get(), &err));
    if (!archive || !archive->addComputePipelineFunctions(desc.get(), &err) ||
        !archive->serializeToURL(url, &err))
        return 3;
    archive.reset();
    ad->setUrl(url);
    auto loaded = NS::TransferPtr(d->newBinaryArchive(ad.get(), &err));
    if (!loaded) return 4;
    auto archives = NS::Array::array(loaded.get());
    desc->setBinaryArchives(archives);
    // Verify that the archive can actually satisfy this descriptor.
    auto check = NS::TransferPtr(d->newComputePipelineState(
        desc.get(), MTL::PipelineOptionFailOnBinaryArchiveMiss, nullptr, &err));
    if (!check) return 6;
    std::vector<double> samples[2];
    for (int i = 0; i < 220; ++i) {
        AutoreleaseScope inner;
        desc->setBinaryArchives(i % 2 ? archives : nullptr);
        MTL::ComputePipelineReflection* reflection = nullptr;
        auto start = std::chrono::steady_clock::now();
        auto p = NS::TransferPtr(d->newComputePipelineState(
            desc.get(), MTL::PipelineOptionBindingInfo, &reflection, &err));
        if (!p) return 5;
        if (i >= 18)
            samples[i % 2].push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                    .count());
    }
    for (auto& row : samples) {
        std::sort(row.begin(), row.end());
        printf("%.2f us ", row[50]);
    }
    puts("(driver, archive)");
}
