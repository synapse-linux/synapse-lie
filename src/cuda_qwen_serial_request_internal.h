/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_REQUEST_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_REQUEST_INTERNAL_H
#include "lie/cuda_qwen_serial_request.h"
struct lie_cuda_qwen_serial_request {
    lie_cuda_qwen_serial *owner;
    lie_cuda_qwen_serial_cache *cache;
    lie_cuda_qwen_serial_fallback *fallback;
    lie_cuda_qwen_serial_sample *sample;
    lie_cuda_qwen_serial_draft *draft;
    lie_cuda_qwen_serial_decode *decode;
    lie_cuda_qwen_serial_request_options options;
    lie_cuda_qwen_serial_request_input input;
    lie_cuda_qwen_serial_request_result result;
    lie_cuda_qwen_serial_request_phase phase;
    lie_qss_reservation own;
    int32_t *tokens,first;
    int64_t *points;
    uint32_t rows,count,cached,borrowed,active,enter,callback_active;
    uint32_t pending_grammar,pending_probabilities,decode_borrowed,fallback_borrowed,closing,aborted;
    uint64_t start_ns,end_ns;
};
#endif
