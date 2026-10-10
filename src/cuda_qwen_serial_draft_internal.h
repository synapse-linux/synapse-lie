/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_DRAFT_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_DRAFT_INTERNAL_H
#include "lie/cuda_qwen_serial_draft.h"
#include "cuda_qwen_serial_sample_internal.h"
#include "lie/cuda_draft_packet.h"
#include "lie/cuda_mapped_sample.h"
struct lie_cuda_qwen_serial_draft {
    lie_cuda_qwen_serial *owner;
    lie_cuda_qwen_serial_sample *main;
    lie_cuda_qwen_serial_draft_options options;
    lie_cuda_qwen_serial_draft_phase phase;
    lie_cuda_draft_packet *packet;
    lie_cuda_mapped_sample *mapped_sampler;
    lie_cuda_qwen_serial_prefill *prefill;
    const uint32_t *host_map;
    lie_cuda_span host_ids,source,logits,head_streams,guard;
    lie_qss_reservation own,profile,map_sizes;
    lie_cuda_qwen_serial_mtp_ticket mtp_ticket;
    lie_cuda_sampling_streams_ticket sample_ticket;
    lie_cuda_completion_ticket point;
    int32_t kept[16],tokens[15];
    int32_t selected_token;
    double selected_probability;
    uint32_t columns,mapped,keep_rows,limit,count,head_rows;
    uint32_t held,source_pending,borrowed,closing,aborted,point_owned,sampler_active;
    uint32_t decode_holds;
    uint64_t position,frontier_generation,frontier_completed,chains,picks,map_frontiers;
};
#endif
