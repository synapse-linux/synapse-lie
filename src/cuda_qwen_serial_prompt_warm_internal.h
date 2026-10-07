/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_PROMPT_WARM_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_PROMPT_WARM_INTERNAL_H
#include "lie/cuda_qwen_serial_prompt_warm.h"
struct lie_cuda_qwen_serial_prompt_warm {
    lie_cuda_qwen_serial *owner;
    lie_cuda_qwen_serial_sample *sample;
    lie_cuda_qwen_serial_prefill *prefill;
    lie_cuda_qwen_serial_prompt_warm_phase phase;
    lie_qss_reservation own;
    int32_t *tokens,first;
    uint32_t rows,keep_at,use_mtp,reset_queued,closing,aborted;
    uint64_t graph_captures,prefill_chunks;
};
#endif
