/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_MODEL_H
#define LIE_CUDA_MODELOPT_MODEL_H
#include "lie/cuda_modelopt_cold.h"
#include "lie/cuda_modelopt_decode.h"
#include "lie/cuda_modelopt_prefill.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_MODEL_ABI 2u
typedef struct lie_cuda_modelopt_model lie_cuda_modelopt_model;
typedef enum {
    LIE_MODELOPT_MODEL_TABLES,LIE_MODELOPT_MODEL_INIT_GPU,
    LIE_MODELOPT_MODEL_READY,LIE_MODELOPT_MODEL_FAILED
} lie_cuda_modelopt_model_phase;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_qwen_ple_pipeline_options tables;
    lie_cuda_modelopt_cold_options cold;
    lie_cuda_modelopt_resource_options resources;
    lie_cuda_modelopt_decode_options decode;
    lie_cuda_modelopt_prefill_options prefill;
    lie_wake_options completion_wake;
    uint64_t table_startup_budget_bytes,metadata_budget_bytes;
    uint32_t lock_tables;
    uint64_t lock_budget_bytes,total_estimate_bytes;
} lie_cuda_modelopt_model_options;
typedef struct {
    lie_cuda_modelopt_model_phase phase;
    uint32_t tables,table_reads_ready,resources_ready,decode_ready,prefill_ready;
    uint32_t decode_borrowed,prefill_borrowed,failed;
} lie_cuda_modelopt_model_state;
/* C17 text-only TP1 startup owner. The client owns an independently opened
 * ModelOpt catalogue, queued CUDA memory, direct I/O queue and shared wake.
 * The owner binds each physical n-gram table, creates its deferred mapped
 * pipeline, runs the original cold weight order, and then admits serial
 * State/Buffers, prefill and decode on that same CUDA queue. Its source uses no HTTP
 * types, Python model forward or CPU neural fallback. Original MTP/vision
 * modules, capacity selection, graph warm and client policy remain separate. */
lie_status lie_cuda_modelopt_model_create(const lie_qwen_modelopt_text_weights *,
    lie_cuda_memory *,lie_io *,lie_wake *,const lie_cuda_modelopt_model_options *,
    lie_cuda_modelopt_model **,lie_error *);
/* Nonblocking table-page/GPU-init progress. Resource construction occurs once
 * after table reads retire; it may perform creator-owned cold setup but no
 * request forward. ready=1 only after queued State initialization completes. */
lie_status lie_cuda_modelopt_model_advance(lie_cuda_modelopt_model *,
    uint32_t *ready,lie_error *);
/* Checked consumer loans. A client may retain both handles, but the shared
 * resource ticket admits only one active prompt or decode window at a time.
 * Return both loans before model close. */
lie_status lie_cuda_modelopt_model_decode(lie_cuda_modelopt_model *,
    lie_cuda_modelopt_decode **,lie_error *);
lie_status lie_cuda_modelopt_model_decode_release(lie_cuda_modelopt_model *,lie_error *);
lie_status lie_cuda_modelopt_model_prefill(lie_cuda_modelopt_model *,
    lie_cuda_modelopt_prefill **,lie_error *);
lie_status lie_cuda_modelopt_model_prefill_release(lie_cuda_modelopt_model *,lie_error *);
lie_status lie_cuda_modelopt_model_snapshot(lie_cuda_modelopt_model *,
    lie_cuda_modelopt_model_state *,lie_error *);
/* Checked reverse-order teardown. An active decode or pending table read is
 * retained for retry; no foreign process, queue or model payload is touched. */
lie_status lie_cuda_modelopt_model_close(lie_cuda_modelopt_model **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
