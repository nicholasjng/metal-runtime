// Optional Apple-specific C ABI. Pass live objects of the stated protocol
// (__bridge void* under ARC). All objects must belong to mr_metal_device().
#pragma once
#include "c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Borrowed id<MTLDevice>. No release by the caller.
MR_EXPORT MRStatus mr_metal_device(void** device, char** error);
// Retains an id<MTLBuffer> in shared storage. Offsets and lengths are bytes.
MR_EXPORT MRStatus mr_metal_import_buffer(void* buffer, size_t offset, size_t bytes, MRBuffer** out,
                                          char** error);
// Borrowed id<MTLBuffer> and absolute byte offset. Keep the MRBuffer and any
// externally owned bytes alive through the last GPU use. Size via mr_buffer_size.
MR_EXPORT MRStatus mr_metal_buffer(const MRBuffer* buffer, void** object, size_t* offset,
                                   char** error);
// Pass an id<MTLComputePipelineState> and its matching MTLComputePipelineReflection
// built with MTLPipelineOptionBindingInfo. Retains the state and reads reflection now.
MR_EXPORT MRStatus mr_metal_import_pipeline(void* state, void* reflection, MRPipeline** out,
                                            char** error);
// Append a compute pass to an unsubmitted id<MTLCommandBuffer> with no active
// encoder. The caller serializes access, submits, checks errors and keeps
// all bindings alive through completion. Does not synchronize other queues.
MR_EXPORT MRStatus mr_metal_encode(void* command_buffer, const MRLaunchDesc* desc, char** error);
#ifdef __cplusplus
}
#endif
