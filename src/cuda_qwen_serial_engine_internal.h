/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_ENGINE_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_ENGINE_INTERNAL_H
#include "lie/cuda_qwen_serial_engine.h"
struct lie_cuda_qwen_serial_engine {
    lie_cuda_qwen_serial *model;
    lie_cuda_qwen_serial_prompt_warm *warm;
    lie_cuda_qwen_serial_request *request;
    lie_qwen_ple_pipeline *pages_pipeline;uint64_t page_budget,page_estimate;
    lie_cuda_qwen_serial_engine_options options;
    lie_cuda_qwen_serial_cache_markers markers;
    lie_cuda_qwen_serial_engine_phase phase;
    int32_t *marker_ids;
    uint32_t has_markers,active,enter,closing,aborted;
    uint64_t metadata_bytes;
};
#endif
