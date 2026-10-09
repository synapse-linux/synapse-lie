/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_STEP_H
#define LIE_CUDA_MODELOPT_STEP_H
#include "lie/cuda_modelopt_bind.h"
#include "lie/cuda_modelopt_commit.h"
#include "lie/cuda_modelopt_stage.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_STEP_ABI 1u
/* One admitted TP1 text window. PLE result ordinals match the cold-bound
 * mapped pipeline. The caller retains all State, table, buffer, scratch and
 * status loans until actual device completion. `ready=0` means the prior
 * pinned staging event has not retired; no new work was queued. Success with
 * ready=1 means queue submission, not a completed inference or valid logits.
 * Any failure after submission requires the outer owner to poison and drain. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    const lie_qwen_modelopt_text_weights *catalogue;
    const lie_cuda_modelopt_text_weights *weights;
    const lie_qwen_ple_pipeline *tables;
    const lie_qwen_ple_pipeline_result *ple;
    uint32_t ple_count;
    const int32_t *tokens;
    const lie_cuda_modelopt_serial_bind *resources;
    lie_cuda_modelopt_layer_args *layers;
    uint32_t layer_capacity;
    lie_cuda_modelopt_commit_args commit;
} lie_cuda_modelopt_step_args;
lie_status lie_cuda_modelopt_step_submit(const lie_cuda_modelopt_step_args *,
    lie_cuda_modelopt_compute_args *,uint32_t *ready,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
