#import <Metal/Metal.h>
#include "metal_interop.h"

int main(void) {
    @autoreleasepool {
        void* device = NULL;
        if (mr_metal_device(&device, NULL) != MR_OK) return 1;
        id<MTLDevice> d = (__bridge id<MTLDevice>)device;
        id<MTLBuffer> data = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
        MRBuffer* b = NULL;
        if (mr_metal_import_buffer((__bridge void*)data, 16, 16, &b, NULL)) return 2;
        void* handle = NULL;
        size_t offset = 0;
        if (mr_metal_buffer(b, &handle, &offset, NULL) || handle != (__bridge void*)data ||
            offset != 16)
            return 3;
        NSString* src = @"#include <metal_stdlib>\nkernel void k(device uint* a [[buffer(0)]], "
                        @"uint i [[thread_position_in_grid]]) {a[i] += 5;}";
        id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:NULL];
        id<MTLFunction> fn = [lib newFunctionWithName:@"k"];
        MTLComputePipelineReflection* reflection = nil;
        id<MTLComputePipelineState> state =
            [d newComputePipelineStateWithFunction:fn
                                           options:MTLPipelineOptionBindingInfo
                                        reflection:&reflection
                                             error:NULL];
        MRPipeline* kernel = NULL;
        if (mr_metal_import_pipeline((__bridge void*)state, (__bridge void*)reflection, &kernel,
                                     NULL))
            return 4;
        size_t zero = 0;
        MRLaunchDesc desc = {.pipeline = kernel,
                             .buffers = &b,
                             .buffer_offsets = &zero,
                             .buffer_count = 1,
                             .grid_x = 4,
                             .grid_y = 1,
                             .grid_z = 1};
        id<MTLCommandQueue> queue = [d newCommandQueue];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:data range:NSMakeRange(0, 64) value:0];
        [blit endEncoding];
        if (mr_metal_encode((__bridge void*)cb, &desc, NULL)) return 5;
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) return 6;
        unsigned* values = data.contents;
        for (int i = 0; i < 16; ++i)
            if (values[i] != (i >= 4 && i < 8 ? 5 : 0)) return 7;
        mr_release_buffer(b);
        mr_release_pipeline(kernel);
    }
    return 0;
}
