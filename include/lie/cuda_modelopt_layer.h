/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_LAYER_H
#define LIE_CUDA_MODELOPT_LAYER_H
#include "lie/cuda_modelopt_attn.h"
#include "lie/cuda_modelopt_gdn.h"
#include "lie/cuda_modelopt_hc.h"
#include "lie/cuda_modelopt_ple.h"
#include "lie/cuda_nvfp4_moe.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_LAYER_ABI 1u
/* GPU-only deferred MoE output from one decoder layer. It remains borrowed
 * from the caller's pair buffers until the next layer or final mixer writes
 * it back. `bf16_pairs` describes its Y dtype, independently of whether
 * the enclosing forward is prefill. Serial decode uses BF16 pairs. `fault`
 * is the checked device counts[2] word, not HOST completion. */
typedef struct {
    uint32_t rows,slots,bf16_pairs;
    void *stream;
    lie_cuda_span y,weights,inject,fault;
} lie_cuda_modelopt_pending;
/* One sequence/segment, TP1 ModelOpt decoder. The caller owns all buffers,
 * cache candidates and stream completion. `previous` may be NULL for the
 * first layer. PLE rows must already be staged in the caller's GPU buffers.
 * The selected MoE union and branch follow the resident layer weights. */
typedef struct {
    uint32_t abi_version,struct_bytes,has_ple;
    const lie_cuda_qwen_modelopt_layer_weights *weights;
    const lie_cuda_qwen_modelopt_ple_weights *ple_weights;
    const lie_cuda_modelopt_pending *previous;
    lie_cuda_modelopt_ple_args ple;
    lie_cuda_modelopt_hc_args attn_hc,mlp_hc;
    lie_cuda_modelopt_gdn_args gdn;
    lie_cuda_modelopt_attn_args attn;
    lie_cuda_nvfp4_moe_args plain_moe;
    lie_cuda_nvfp4_face_moe_args face_moe;
} lie_cuda_modelopt_layer_args;
/* Matches forward.py::_pre_moe. Separate entry permits original mixed
 * decode/prefill to share one later expert launch, after both pre-MoE paths. */
lie_status lie_cuda_modelopt_layer_pre_moe_validate(const lie_cuda_modelopt_layer_args *,lie_error *);
lie_status lie_cuda_modelopt_layer_pre_moe_enqueue(const lie_cuda_modelopt_layer_args *,lie_error *);
/* Matches forward.py::layer_forward and returns the new deferred mode-2 MoE
 * writeback. Success means submitted on CUDA, never completed/published. */
lie_status lie_cuda_modelopt_layer_forward_validate(const lie_cuda_modelopt_layer_args *,lie_error *);
lie_status lie_cuda_modelopt_layer_forward_enqueue(const lie_cuda_modelopt_layer_args *,
    lie_cuda_modelopt_pending *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
