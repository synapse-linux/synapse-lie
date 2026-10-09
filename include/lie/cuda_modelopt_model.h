/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_MODEL_H
#define LIE_CUDA_MODELOPT_MODEL_H
#include "lie/cuda_modelopt_cold.h"
#include "lie/cuda_modelopt_decode.h"
#include "lie/cuda_modelopt_prefill.h"
#include "lie/cuda_modelopt_serial.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_MODEL_ABI 10u
typedef struct lie_cuda_modelopt_model lie_cuda_modelopt_model;
typedef enum {
    LIE_MODELOPT_MODEL_TABLES,LIE_MODELOPT_MODEL_INIT_GPU,
    LIE_MODELOPT_MODEL_WARM,
    LIE_MODELOPT_MODEL_READY,LIE_MODELOPT_MODEL_FAILED
} lie_cuda_modelopt_model_phase;
typedef enum {
    LIE_MODELOPT_WARM_IDLE,LIE_MODELOPT_WARM_GRAPH,
    LIE_MODELOPT_WARM_PREFILL,
    LIE_MODELOPT_WARM_RESET,LIE_MODELOPT_WARM_DONE,
    LIE_MODELOPT_WARM_FAILED
} lie_cuda_modelopt_warm_phase;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_qwen_ple_pipeline_options tables;
    lie_cuda_modelopt_cold_options cold;
    lie_cuda_modelopt_resource_options resources;
    lie_cuda_modelopt_decode_options decode;
    lie_cuda_modelopt_prefill_options prefill;
    /* Both startup sampler profiles must match; serial requests can override. */
    lie_wake_options completion_wake;
    uint64_t table_startup_budget_bytes,metadata_budget_bytes;
    uint32_t lock_tables;
    lie_qwen_ple_storage table_storage;
    uint64_t lock_budget_bytes,total_estimate_bytes;
} lie_cuda_modelopt_model_options;
typedef struct {
    lie_cuda_modelopt_model_phase phase;
    uint32_t tables,table_reads_ready,resources_ready,decode_ready,prefill_ready;
    uint32_t serial_ready,decode_borrowed,prefill_borrowed,serial_borrowed,failed;
    lie_cuda_modelopt_warm_phase warm_phase;
    uint32_t warm_rows;
} lie_cuda_modelopt_model_state;
/* C17 text-only TP1 startup owner. The client owns an independently opened
 * ModelOpt catalogue, queued CUDA memory, direct I/O queue and shared wake.
 * The owner binds each physical n-gram table, creates its deferred mapped/SSD
 * pipeline, runs the original cold weight order, and then admits primary
 * State/Buffers, direct prefill/decode and a lazy independent serial State
 * with separate eager consumers on that queue. Its source uses no HTTP
 * types, Python model forward or CPU neural fallback. Original MTP/vision
 * modules, capacity selection and client policy remain separate. */
lie_status lie_cuda_modelopt_model_create(const lie_qwen_modelopt_text_weights *,
    lie_cuda_memory *,lie_io *,lie_wake *,const lie_cuda_modelopt_model_options *,
    lie_cuda_modelopt_model **,lie_error *);
/* Startup progresses table pages, GPU State init, both-parity decode graph
 * warm and synthetic prompt/reset. A capture may synchronously cross its
 * original CUDA barriers. ready=1 only after the final State reset retires. */
lie_status lie_cuda_modelopt_model_advance(lie_cuda_modelopt_model *,
    uint32_t *ready,lie_error *);
/* Borrowed GPU completion notice/watchdog descriptors (kind 0/1). Before
 * completion creation this returns -1; table startup is signalled on the
 * caller-owned wake passed to create. Poll both wake descriptor pairs after
 * each non-ready advance, then drain the caller's I/O wake before advancing.
 * The completion bridge drains its own wake in observe. No extra worker or
 * polling thread is introduced by this accessor. */
int lie_cuda_modelopt_model_completion_fd(const lie_cuda_modelopt_model *,unsigned kind);
/* Original startup order: Graphs.warm on each row count and both recurrent
 * parities when graphs are enabled, then decode.py::warm synthetic prompt:
 * zeros of length
 * min(prefill_rows+19,capacity), keep_at=max(1,length-1), then discard the
 * retained point and reset State. It uses the existing prefill and CUDA queue
 * and owns no additional thread or stream. A kept-point budget is required.
 * Caller must advance to DONE and release before requesting a consumer. */
lie_status lie_cuda_modelopt_model_warm_begin(lie_cuda_modelopt_model *,lie_error *);
lie_status lie_cuda_modelopt_model_warm_advance(lie_cuda_modelopt_model *,
    uint32_t *ready,lie_error *);
lie_status lie_cuda_modelopt_model_warm_release(lie_cuda_modelopt_model *,lie_error *);
/* Checked consumer loans. A client may retain direct prefill and decode
 * handles together; their shared resource ticket admits one active window.
 * The serial request loan excludes direct consumer loans. Return every loan
 * before model close. */
lie_status lie_cuda_modelopt_model_decode(lie_cuda_modelopt_model *,
    lie_cuda_modelopt_decode **,lie_error *);
lie_status lie_cuda_modelopt_model_decode_release(lie_cuda_modelopt_model *,lie_error *);
lie_status lie_cuda_modelopt_model_prefill(lie_cuda_modelopt_model *,
    lie_cuda_modelopt_prefill **,lie_error *);
lie_status lie_cuda_modelopt_model_prefill_release(lie_cuda_modelopt_model *,lie_error *);
lie_status lie_cuda_modelopt_model_serial(lie_cuda_modelopt_model *,
    lie_cuda_modelopt_serial **,lie_error *);
lie_status lie_cuda_modelopt_model_serial_release(lie_cuda_modelopt_model *,lie_error *);
lie_status lie_cuda_modelopt_model_snapshot(lie_cuda_modelopt_model *,
    lie_cuda_modelopt_model_state *,lie_error *);
/* Checked reverse-order teardown. An active decode or pending table read is
 * retained for retry; no foreign process, queue or model payload is touched. */
lie_status lie_cuda_modelopt_model_close(lie_cuda_modelopt_model **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
