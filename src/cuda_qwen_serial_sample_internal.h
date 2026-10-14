/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_SAMPLE_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_SAMPLE_INTERNAL_H
#include "lie/cuda_qwen_serial_sample.h"
typedef struct {uint64_t device,pinned,metadata;} lie_qss_reservation;
struct lie_cuda_qwen_serial_sample {
    lie_cuda_qwen_serial *owner;
    lie_cuda_qwen_serial_sample_options options;
    lie_cuda_qwen_serial_sample_phase phase;
    lie_cuda_sampling_streams *sampler;
    lie_cuda_sampling_streams_ticket sample_ticket;
    lie_cuda_grammar_mask *mask;
    lie_cuda_logprob_capture *capture;
    lie_qss_reservation own,sampling,mask_sizes,capture_sizes;
    lie_cuda_qwen_serial_ticket main_ticket;
    lie_cuda_completion_ticket point;
    lie_cuda_qwen_serial_cache *cache;
    lie_cuda_qwen_serial_prefill *prefill;
    lie_grammar_constraint_window grammar_window;
    int32_t *input,*parents,*picks;
    uint64_t *positions;
    lie_cuda_span logits,guard;
    uint32_t maximum_rows,rows,remaining,stop_eos,speculative,first,kept,emitted;
    uint32_t grammar_held,probabilities_held,mask_pending,borrowed,closing,aborted;
    uint32_t draft_holds,decode_holds;
    uint64_t rounds,first_tokens,frontier_generation,frontier_completed;
};
#endif
