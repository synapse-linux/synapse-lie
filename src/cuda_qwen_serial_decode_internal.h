/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_DECODE_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_DECODE_INTERNAL_H
#include "lie/cuda_qwen_serial_decode.h"
#include "cuda_qwen_serial_draft_internal.h"
struct lie_cuda_qwen_serial_decode {
    lie_cuda_qwen_serial *owner;
    lie_cuda_qwen_serial_sample *main;
    lie_cuda_qwen_serial_draft *draft;
    lie_cuda_qwen_serial_decode_options options;
    lie_cuda_qwen_serial_decode_request request;
    lie_cuda_qwen_serial_decode_phase phase;
    lie_qss_reservation own;
    int32_t *tokens;
    uint32_t *keeps,*widths;
    int32_t proposals[15],round_tokens[16];
    uint32_t token_capacity,token_count,rounds,proposal_count,round_kept,round_emitted;
    uint32_t position0,committed_count,unabsorbed,borrowed,held,closing,aborted;
    uint32_t callback_active,callback_stopped,main_owned,draft_owned,draft_loan,source_owned;
    uint32_t end_queued,end_owned;
    uint64_t drafted,accepted,start_ns,end_ns;
    lie_cuda_completion_ticket end_point;
};
#endif
