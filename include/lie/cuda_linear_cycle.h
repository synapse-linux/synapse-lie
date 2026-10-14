/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LINEAR_CYCLE_H
#define LIE_CUDA_LINEAR_CYCLE_H
#include "lie/cuda_linear_layer.h"
#include "lie/cuda_gdn_cycle.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Additive complete original cohort multi-decode layer. No legacy GDN candidate
 * descriptor, fake state span or eager recurrent-bank publication. HC/QMM/MoE
 * use their qualified entry points; cycle owns retained P/K/V/G/B and tables.
 * The input projection produces round.front.P, output consumes back.OUT/XS.
 * output_projection.output_f32=1 optionally retains FP32 [split_k,rows,dims]
 * decode slices for ordered reduction/rounding in the following HC. This
 * requires split_k>1; zero preserves the reduced BF16 branch. All slices are
 * included in capacity/alias/guard validation and remain live through HC.
 * GDN stream count is independent of the HC stream count. One contiguous
 * cohort projection and expert launch cover every admitted sequence, with
 * distinct retained convolution/recurrent loans for each sequence.
 * Caller retains owner/ticket/arena/state/weights and pending MoE until actual
 * completion. Shared HC aliases have exactly the old deferred-flow contract. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_hc_args attention_hc,mlp_hc;
    lie_cuda_qmm_args projection,output_projection;
    lie_cuda_gdn_round_args round;
    lie_cuda_moe_args moe;
    lie_cuda_span input,output,output_pss,status;
} lie_cuda_linear_cycle_args;
lie_status lie_cuda_linear_cycle_validate(const lie_cuda_linear_cycle_args *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t qualified,lie_cuda_span guard,lie_error *);
lie_status lie_cuda_linear_cycle_enqueue(const lie_cuda_linear_cycle_args *,lie_cuda_gdn_cycle *,lie_pending_rows_ticket,uint32_t linear_layer,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t qualified,lie_cuda_span guard,lie_cuda_hc_writeback_args *pending,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
