/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_STEP_H
#define LIE_CUDA_MODELOPT_STEP_H
#include "lie/cuda_modelopt_bind.h"
#include "lie/cuda_modelopt_commit.h"
#include "lie/cuda_modelopt_stage.h"
#include "lie/cuda_modelopt_faults.h"
#include "lie/cuda_modelopt_kept.h"
#include "lie/cuda_modelopt_graph.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_STEP_ABI 5u
typedef enum {
    LIE_MODELOPT_FAULT_SINGLE=0,
    LIE_MODELOPT_FAULT_FIRST=1,
    LIE_MODELOPT_FAULT_MIDDLE=2,
    LIE_MODELOPT_FAULT_LAST=3
} lie_cuda_modelopt_fault_series;
/* One admitted TP1 text window. PLE result ordinals match the cold-bound
 * mapped pipeline. The caller retains all State, table, buffer, scratch and
 * status loans until actual device completion. `ready=0` means the prior
 * pinned staging event has not retired; no new work was queued. Success with
 * ready=1 means queue submission, not a completed inference or valid logits.
 * A same-queue status reduction and one pinned HOST diagnostic copy are
 * queued after compute, or after an immediate known-prefix commit. A zero
 * commit.keep is accepted only for decode: it leaves State uncommitted until
 * the caller samples/chooses the prefix and submits the separate commit.
 * The caller arms/observes completion after submission;
 * output and State candidates are publishable only if host_result is zero
 * after successful completion. Any failure after submission requires the
 * outer owner to poison and drain. */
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
    lie_cuda_modelopt_kept_point *kept; /* optional prompt kept point */
    lie_cuda_modelopt_graph *graph; /* optional decode-only numerical graph */
    lie_cuda_status_collect_args *faults;
    uint32_t fault_series; /* FIRST/MIDDLE/LAST: same-stream full-keep prompt */
} lie_cuda_modelopt_step_args;
/* Original NGram.ids(history,tokens) followed by the shared bounded reactive
 * mapped-row gather or read-ahead. `ids` is caller-owned U64[rows,heads]
 * scratch; it can be reused after the pipeline accepts the copied keys.
 * history is the State's I64 HOST n-gram history. A refused request returns
 * accepted=0 without issuing I/O. */
lie_status lie_cuda_modelopt_rows_gather(lie_qwen_ple_pipeline *,
    const lie_qwen_modelopt_text_weights *,const int64_t *history,
    const int32_t *tokens,uint32_t rows,uint64_t *ids,size_t capacity,
    lie_qwen_ple_pipeline_ticket *,uint32_t *accepted,lie_error *);
lie_status lie_cuda_modelopt_rows_prefetch(lie_qwen_ple_pipeline *,
    const lie_qwen_modelopt_text_weights *,const int64_t *history,
    const int32_t *tokens,uint32_t rows,uint64_t *ids,size_t capacity,
    uint32_t *accepted,lie_error *);
lie_status lie_cuda_modelopt_step_submit(const lie_cuda_modelopt_step_args *,
    lie_cuda_modelopt_compute_args *,uint32_t *ready,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
