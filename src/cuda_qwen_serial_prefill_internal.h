/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_PREFILL_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_PREFILL_INTERNAL_H
#include "lie/cuda_qwen_serial_prefill.h"
#include "lie/cuda_qwen_serial_mtp.h"
typedef struct {uint32_t end,point,next_rows;} lie_qser_prefill_piece;
/* Exact original prefill loop decision over normalized stops; metadata only. */
lie_status lie_qser_prefill_piece_plan(uint32_t rows,uint32_t prefill_rows,uint32_t start,uint32_t has_keep,uint32_t keep_at,
    const uint32_t *stops,uint32_t count,lie_qser_prefill_piece *,lie_error *);
struct lie_cuda_qwen_serial_prefill {
    lie_cuda_qwen_serial *owner;
    lie_cuda_qwen_serial_prefill_options options;
    lie_cuda_qwen_serial_prefill_sizes sizes;
    lie_cuda_qwen_serial_prefill_phase phase;
    int32_t *tokens;
    uint32_t *stops;
    uint32_t stop_count,start,end,point,use_mtp,borrowed,closing,resume_pinned,saved_pinned,saved_owned;
    uint32_t draft_pins;
    uint64_t chunks,frontier_generation,frontier_completed;
    lie_cuda_qwen_serial_ticket main_ticket;
    lie_cuda_qwen_serial_mtp_ticket mtp_ticket;
    lie_cuda_span logits,last_streams,next_last,main_streams;
    lie_cuda_qwen_serial_kept *resume,*cut,*pending,*saved;
};
#endif
