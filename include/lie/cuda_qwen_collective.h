/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_COLLECTIVE_H
#define LIE_CUDA_QWEN_COLLECTIVE_H
#include "lie/cuda_qwen_slots.h"
#include "lie/qwen_ple_pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_COLLECTIVE_ABI 1u
typedef struct lie_cuda_qwen_collective lie_cuda_qwen_collective;
typedef struct {
    uint32_t abi_version,struct_bytes,slots,depth,prefill_rows,capacity,kv_bits;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen_collective_options;
typedef struct {
    lie_cuda_qwen_slots_layout slots;
    uint64_t device_bytes,pinned_bytes,metadata_bytes,temporary_bytes;
} lie_cuda_qwen_collective_sizes;
typedef struct {
    uint32_t slot,prefill,rows,logits;
    const int32_t *tokens;
} lie_cuda_qwen_collective_window;
typedef enum {
    LIE_QCOL_IDLE,LIE_QCOL_IO,LIE_QCOL_RUNNABLE,LIE_QCOL_DEVICE,
    LIE_QCOL_READY,LIE_QCOL_COMMIT,LIE_QCOL_FAILED
} lie_cuda_qwen_collective_phase;
typedef struct {
    lie_cuda_qwen_collective_phase phase;
    uint32_t layer,decode_rows,prefill_rows,logits_rows[2];
    lie_cuda_span logits[2]; /* DECODE then PREFILL, valid only at READY. */
    uint32_t positions[16];
    uint64_t rounds,mixed_layers,moe_launches;
} lie_cuda_qwen_collective_status;
/* TensorFold's one-queue compute/compute_mixed path over the actual shared
 * Buffers, Scratch and State owners. Text/affine4/BF16-or-KV8, world1.
 * MTP and vision algorithms remain separate. No HTTP or per-request worker.
 * Planning touches metadata only. DEVICE includes original states/caches and
 * the peak exact-row prefill temporaries; it is not physical-memory evidence. */
lie_status lie_cuda_qwen_collective_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_collective_options *,lie_cuda_qwen_collective_sizes *,lie_error *);
lie_status lie_cuda_qwen_collective_create(lie_cuda_qwen_weights *,lie_cuda_memory *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_collective_options *,lie_cuda_qwen_collective **,lie_error *);
/* Copies token metadata and starts sparse PLE futures. Each slot occurs once;
 * prompt pieces total at most prefill_rows; decode at most depth+1 per slot.
 * Existing pending streams must all join the next decode cohort. Tokens and
 * caller windows may be released after return. Cache growth is queue ordered. */
lie_status lie_cuda_qwen_collective_begin(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,lie_error *);
/* Optional read-ahead for the next prompt batch. Hashes use the full current
 * AR window as the forecast accepted history; reads remain keyed and harmless
 * on cancellation. No state mutation or extra gather pool. accepted=0 means
 * the bounded future cache declined speculative I/O, not an inference error. */
lie_status lie_cuda_qwen_collective_prefetch(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,uint32_t *accepted,lie_error *);
/* Bounded progress: stage ready I/O, embed, one complete mixed decoder layer,
 * finish, or query an actual completion frontier. IO/DEVICE return immediately
 * while incomplete. Use the shared pipeline wake plus completion fd/watchdog.
 * READY exposes completed logits, not accepted state. */
lie_status lie_cuda_qwen_collective_step(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_cuda_qwen_collective_snapshot(lie_cuda_qwen_collective *,lie_cuda_qwen_collective_status *,lie_error *);
int lie_cuda_qwen_collective_fd(const lie_cuda_qwen_collective *);
/* Accepts the complete windows (AR); numerical prefixes for speculative MTP
 * are intentionally outside this entry. Commit is asynchronous. Continue step
 * until IDLE before reuse/reset/close. Failure poisons, never rolls back state. */
lie_status lie_cuda_qwen_collective_accept(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_cuda_qwen_collective_reset(lie_cuda_qwen_collective *,uint32_t slot,lie_error *);
/* Stops future submission; close performs actual retirement. Cancellation of
 * this mutable original flow abandons all contexts owned by the cohort. */
lie_status lie_cuda_qwen_collective_cancel(lie_cuda_qwen_collective *,lie_error *);
/* Idle or failed only. A failed owner drains before retiring I/O/DEVICE loans;
 * failed retirement retains the handle. External weights/pipeline/memory live
 * until checked close succeeds. No foreign stream or process is affected. */
lie_status lie_cuda_qwen_collective_close(lie_cuda_qwen_collective **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
