/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_PREFILL_H
#define LIE_CUDA_QWEN_SERIAL_PREFILL_H
#include "lie/cuda_qwen_serial_kept.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_prefill lie_cuda_qwen_serial_prefill;
typedef enum {
    LIE_QPREF_BEGIN,LIE_QPREF_RESUME_MTP_BEGIN,LIE_QPREF_RESUME_MTP,
    LIE_QPREF_CHUNK_BEGIN,LIE_QPREF_MAIN,LIE_QPREF_CLONE,LIE_QPREF_MTP_BEGIN,
    LIE_QPREF_MTP,LIE_QPREF_COMMIT,LIE_QPREF_KEEP,LIE_QPREF_READY,
    LIE_QPREF_BORROWED,LIE_QPREF_DONE,LIE_QPREF_FAILED
} lie_cuda_qwen_serial_prefill_phase;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,mtp,has_keep_at,keep_at,stop_count,emit_kept;
    const int32_t *tokens;
    const int64_t *stops; /* Original sorted unique filtering to start<p<len. */
    lie_cuda_qwen_serial_kept *resume; /* Same State; prefix residency required. */
} lie_cuda_qwen_serial_prefill_options;
typedef struct {uint64_t logits_bytes,last_streams_bytes,device_bytes,metadata_bytes;} lie_cuda_qwen_serial_prefill_sizes;
typedef struct {
    uint32_t position,vocabulary;
    lie_cuda_span logits,last_streams,guard;
    void *stream;
    lie_cuda_qwen_serial_kept *kept; /* Borrowed final original e.kept. */
} lie_cuda_qwen_serial_prefill_output;
typedef struct {
    lie_cuda_qwen_serial_prefill_phase phase;
    uint32_t start,end,rows,point,use_mtp,stops,output_borrowed,poll_required,closing;
    uint64_t chunks,device_bytes,metadata_bytes;
} lie_cuda_qwen_serial_prefill_status;
/* Metadata only: immutable full prompt/stops and original final-logit clone,
 * plus the two-residual peak when replacing e.last_streams. Kept snapshots
 * retain separate exact family reservations; no KV clone/sampler here. */
lie_status lie_cuda_qwen_serial_prefill_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_serial_options *,uint32_t twin,uint32_t rows,uint32_t stops,lie_cuda_qwen_serial_prefill_sizes *,lie_error *);
/* Complete admission precedes State changes. Copies prompt/stops; pins resume.
 * This owner exclusively advances this family until its final output retires.
 * Partial failure retains a closable handle and its finite reservation. */
lie_status lie_cuda_qwen_serial_prefill_begin(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_prefill_options *,lie_cuda_qwen_serial_prefill **,lie_error *);
/* One bounded original control/numerical transition. Existing stage polling,
 * PLE wakes and model queue only: no per-piece HOST completion or new worker.
 * READY stops before original grammar mask/first sampler/capture/advance. */
lie_status lie_cuda_qwen_serial_prefill_step(lie_cuda_qwen_serial_prefill *,lie_error *);
/* emit_kept1 pauses at each original keep callback. Transfer the handle into
 * caller's cache before advancing. READY can transfer an internally owned
 * final e.kept when callbacks are disabled. Retained final/resume pins prevent
 * premature close; only actual prefix-cache ownership can keep KV resident. */
lie_status lie_cuda_qwen_serial_prefill_kept_take(lie_cuda_qwen_serial_prefill *,lie_cuda_qwen_serial_kept **,uint32_t *,lie_error *);
/* QUEUED DEVICE clones. Queues final guard readback before the caller's actual
 * grammar/sampler/capture frontier. Consumers use this queue and retain handle
 * through every residual/logit read; no completed numerical claim. */
lie_status lie_cuda_qwen_serial_prefill_output_get(lie_cuda_qwen_serial_prefill *,lie_cuda_qwen_serial_prefill_output *,lie_error *);
lie_status lie_cuda_qwen_serial_prefill_output_retire(lie_cuda_qwen_serial_prefill *,lie_cuda_completion_ticket,uint32_t *,lie_error *);
lie_status lie_cuda_qwen_serial_prefill_snapshot(lie_cuda_qwen_serial_prefill *,lie_cuda_qwen_serial_prefill_status *,lie_error *);
/* First abort external sampler/mask/capture borrowers; retain on own I/O/drain
 * refusal. Normal close requires DONE, and refuses any live MTP source using
 * clones. Parent close refuses this handle even after eligibility release. */
lie_status lie_cuda_qwen_serial_prefill_abort(lie_cuda_qwen_serial_prefill *,lie_error *);
lie_status lie_cuda_qwen_serial_prefill_close(lie_cuda_qwen_serial_prefill **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
