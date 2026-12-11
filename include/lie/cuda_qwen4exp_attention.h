/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_ATTENTION_H
#define LIE_CUDA_QWEN4EXP_ATTENTION_H
#include "lie/cuda_attention.h"
#include "lie/cuda_attn_prep.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_qsa_score.h"
#include "lie/cuda_attn_multi.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_ATTENTION_ABI 5u
enum {
    LIE_CUDA_QWEN4EXP_QSA_REFINE = 1u,
    LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE = 2u,
    LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT = 4u,
};
typedef struct {
    uint32_t abi_version,struct_bytes,rows,input_stride,tile_rows,mode;
    void *stream;
    lie_cuda_qwen4exp_tensor_view q,k,v,index_q,index_k,output;
    lie_cuda_span x;
    /* Optional immutable U32 guard from the preceding hyper-connection readout. */
    lie_cuda_span upstream_status;
    /* Separate BF16 projection results, then the TensorFold QSA row layout. */
    lie_cuda_span q_projection,k_projection,v_projection;
    lie_cuda_span index_q_projection,index_k_projection;
    lie_cuda_attn_prep_args prep;
    lie_cuda_qsa_score_args index;
    lie_cuda_qsa_select_args selection;
    lie_cuda_attention_args attention;
    lie_cuda_attn_gate_args gate;
    lie_cuda_span branch_output;
    /* Optional QSA windowing. A nonzero tile_rows is at most 256; tile_control
     * is device U32[2] for absolute tile position and sticky status. */
    lie_cuda_span tile_control;
    lie_cuda_span q8_partials;
    /* One original Q8 q/k/v/index-q/index-k projection into prep.projected. */
    uint32_t projection_fused;
    /* Runtime-admitted QSA prefill variants. The legacy 0/1 field has the
     * same layout and meaning for callers selecting only refinement. */
    union {
        uint32_t refine_prefill;
        uint32_t qsa_prefill_variants;
    };
} lie_cuda_qwen4exp_attention_args;
typedef struct {
    uint64_t input_bytes,projected_bytes,q_projection_bytes;
    uint64_t k_projection_bytes,v_projection_bytes;
    uint64_t index_q_projection_bytes,index_k_projection_bytes;
    uint64_t branch_output_bytes;
    lie_cuda_attn_prep_sizes prep;
    lie_cuda_qsa_score_sizes index;
    lie_cuda_qsa_select_sizes selection;
    lie_cuda_attention_sizes attention;
    lie_cuda_attn_gate_sizes gate;
} lie_cuda_qwen4exp_attention_sizes;

/* Qwen4Exp sparse-attention branch for the 12 attention layers. Dense Q8_0
 * matrices are read directly from their original GGUF bytes. Separate mode
 * packs five projections; fused mode projects exact adjacent original views
 * directly into the BF16 row expected by the existing QSA preparation,
 * pooling, scoring, selection, attention and gate operators. Normalization
 * scale spans are caller-prepared F32 gamma values (including the source
 * around-one adjustment); RoPE and KV/cache ownership remain caller-owned.
 * Callers retain every loan through completion and publish branch_output only
 * after successful completion and gate.status==0. No allocation, wait, worker,
 * state commit, or cache-frontier mutation occurs here. */
lie_status lie_cuda_qwen4exp_attention_plan(
    const lie_cuda_qwen4exp_attention_args *,
    lie_cuda_qwen4exp_attention_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_attention_validate(
    const lie_cuda_qwen4exp_attention_args *,
    lie_cuda_qwen4exp_attention_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_attention_enqueue(
    const lie_cuda_qwen4exp_attention_args *,lie_error *);

/* Original AttnStep decode composition over native GGUF Q8 projections.
 * Reuses Spark's sealed per-stream tables/positions/actual capacities and
 * prep_multi -> pool_multi -> per-stream score/select -> chunks/merge_multi.
 * Projection/gate scratch covers the contiguous cohort; no serial slicing.
 * All common contexts equal the fixed capacity; actual ends come from tables.
 * Whole cross-stage/cache/metadata admission precedes the first projection.
 * No table upload, allocation, wait, worker or accepted-state publication. */
lie_status lie_cuda_qwen4exp_attention_multi_storage_validate(
    const lie_cuda_qwen4exp_attention_args *,
    const lie_cuda_attn_multi_storage_binding *,
    lie_cuda_qwen4exp_attention_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_attention_multi_storage_enqueue(
    const lie_cuda_qwen4exp_attention_args *,
    const lie_cuda_attn_multi_storage_binding *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
