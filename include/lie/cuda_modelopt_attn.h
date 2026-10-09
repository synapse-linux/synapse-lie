/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_ATTN_H
#define LIE_CUDA_MODELOPT_ATTN_H
#include "lie/cuda_modelopt_face.h"
#include "lie/cuda_attn_block.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_ATTN_ABI 2u
/* One single-sequence ModelOpt attention branch. Projection faces keep their
 * checkpoint format; numerical prep/QSA/attention/gate use the pinned GPU
 * operators. The outer model owns cache frontier, rows, segment scheduling,
 * completion/fault sealing and output candidate publication. */
typedef struct {
    uint32_t abi_version,struct_bytes,prefill,tile_rows,cache_capacity;
    const lie_cuda_qwen_modelopt_branch_weights *weights;
    lie_cuda_modelopt_face_args input,output;
    lie_cuda_attn_prep_args prep;
    lie_cuda_qsa_score_args index;
    lie_cuda_qsa_select_args selection;
    lie_cuda_attention_args attention;
    lie_cuda_attn_gate_args gate;
    lie_cuda_span tile_control;
} lie_cuda_modelopt_attn_args;
lie_status lie_cuda_modelopt_attn_validate(const lie_cuda_modelopt_attn_args *,lie_error *);
lie_status lie_cuda_modelopt_attn_enqueue(const lie_cuda_modelopt_attn_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
