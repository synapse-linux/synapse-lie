/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_FALLBACK_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_FALLBACK_INTERNAL_H
#include "lie/cuda_qwen_serial_fallback.h"
struct lie_cuda_qwen_serial_fallback {
    lie_cuda_qwen_serial *primary,*twin;
    lie_cuda_qwen_serial_sample *sample;
    lie_cuda_qwen_serial_prefill *prefill;
    lie_cuda_qwen_serial_decode *decode;
    lie_cuda_qwen_serial_fallback_options options;
    lie_cuda_qwen_serial_fallback_request request;
    lie_cuda_qwen_serial_decode_result decoded;
    lie_cuda_qwen_serial_fallback_phase phase;
    lie_qss_reservation own;
    int32_t *tokens,first;
    uint32_t rows,count,borrowed,active,enter,callback_active,callback_stopped;
    uint32_t decode_borrowed,has_decode,closing,aborted;
    uint32_t pending_grammar,pending_probabilities;
    uint64_t start_ns,end_ns;
};
#endif
