/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_RUNTIME_H
#define LIE_CUDA_QWEN4EXP_RUNTIME_H
#include "lie/cuda_qwen4exp_bind.h"
#include "lie/cuda_qwen4exp_graph_storage.h"
#include "lie/cuda_qwen4exp_ple_stage.h"
#include "lie/cuda_qwen4exp_state.h"
#include "lie/cuda_qwen4exp_weights.h"
#include "lie/draft.h"
#include "lie/grammar_constraint.h"
#include "lie/io.h"
#include "lie/qwen4exp_ple_pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_RUNTIME_ABI 13u
typedef struct lie_cuda_qwen4exp_runtime lie_cuda_qwen4exp_runtime;
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint32_t context_capacity,max_rows,kv_bits,qsa_tile_rows;
    /* Grouped expert decode is a phase-only candidate, opt-in until PP/TG
     * acceptance. Zero retains the qualified direct-route decode baseline. */
    uint32_t output_f32,reserve_positions,expert_decode_grouped,shared_expert_fusion;
    /* shared_expert_fusion: bit0 prefill, bit1 decode; zero retains separate
     * shared projections. Each phase needs its own performance acceptance. */
    uint64_t state_device_budget_bytes,state_pinned_budget_bytes;
    uint64_t graph_device_budget_bytes,graph_pinned_budget_bytes;
    uint64_t workspace_device_budget_bytes,host_scratch_budget_bytes;
    uint64_t metadata_budget_bytes;
    lie_cuda_gdn_launch gdn_launch;
    /* bit0 prefill, bit1 decode; zero preserves separate input projections. */
    uint32_t gdn_projection_fusion,qsa_projection_fusion;
    /* qsa_projection_fusion uses the same independent PP1/TG2 mask. */
    /* Optional depth-two SSD futures; workers counts shared row-read
     * participants, excluding the borrowed direct dispatch worker. */
    uint32_t ple_read_ahead,ple_workers;
    uint32_t reserved;
    /* Number of independently admitted request States sharing this model,
     * graph/workspace and CUDA queue. Zero preserves one slot. Multi-slot
     * admission reserves joined-decode QSA/head/PLE resources. Ordinary
     * windows remain single-request; begin_decode_cohort joins one decode row
     * per selected slot. Mixed-phase/multi-row cohort windows are unsupported. */
    uint32_t state_slots;
    /* Diagnostic SP03 candidate. Caller admits 48 lossless gate/up sidecars. */
    uint32_t packed_gate_up_prefill;
    /* Diagnostic SP04 candidate: lossless down-only sidecars in prefill. */
    uint32_t packed_down_prefill;
    /* SP06 decode selector: bit0 IQ2 gate/up, bit1 Q2 down. Sidecars are
     * admitted when either phase selects them; zero retains original decode. */
    uint32_t packed_expert_decode;
    /* Amount already deducted from workspace for optional exact FP32 storage.
     * Includes its host charge on UMA. The single runtime that borrows this
     * cache can retire it before a larger mandatory allocation. */
    uint64_t native_f32_workspace_debit;
    /* Fixed2048 shared arithmetic remains selected after optional operand
     * eviction. In that case the same operands are rebuilt in dead scratch. */
    uint64_t shared_pair_workspace_debit;
    uint32_t shared_pair_enabled;
} lie_cuda_qwen4exp_runtime_options;
typedef enum {
    LIE_QWEN4EXP_RUNTIME_IDLE,
    LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION,
    LIE_QWEN4EXP_RUNTIME_PLE_IO,
    LIE_QWEN4EXP_RUNTIME_FORWARD,
    LIE_QWEN4EXP_RUNTIME_READY,
    LIE_QWEN4EXP_RUNTIME_FAILED,
    LIE_QWEN4EXP_RUNTIME_COHORT_PLE_ADMISSION,
    LIE_QWEN4EXP_RUNTIME_COHORT_PLE_IO,
    LIE_QWEN4EXP_RUNTIME_COHORT_FORWARD,
    LIE_QWEN4EXP_RUNTIME_COHORT_ACCEPT
} lie_cuda_qwen4exp_runtime_phase;
typedef struct { uint32_t slot; int32_t physical_token_id; }
    lie_cuda_qwen4exp_runtime_cohort_item;
typedef struct {
    lie_cuda_qwen4exp_runtime_phase phase;
    lie_cuda_qwen_state_status state;
    uint32_t committed,vocabulary,output_f32,mode,active_slot,state_slots;
    uint64_t generation,workspace_bytes,ple_scratch_bytes;
    lie_status last_error;
    lie_qwen4exp_graph_profile graphs;
} lie_cuda_qwen4exp_runtime_status;

/* C17 forward/session owner shared by direct benchmark, server and other
 * clients. It borrows the validated GGUF model, loaded original-format weights,
 * PLE table, I/O queue and shared CUDA allocator; it owns dynamic hybrid state,
 * graph descriptors/storage, a parity/cache/context-keyed decode capture cache,
 * and a reusable interval-colored decoder arena. One-row decode captures the
 * compute prefix and PLE suffix separately; prefill remains direct, PLE SSD
 * gathering stays outside capture, and exact token position remains in state.
 * Tokens are physical IDs supplied by the caller. With ple_read_ahead enabled,
 * owns the fixed PLE future lane/helpers and three additional pinned outputs.
 * No tokenizer, model payload conversion or HTTP dependency is created here. */
lie_status lie_cuda_qwen4exp_runtime_create(
    const lie_qwen4exp_gguf *,lie_cuda_qwen4exp_weights *,
    lie_qwen4exp_ple_table *,lie_io *,lie_cuda_memory *,
    const lie_cuda_qwen4exp_runtime_options *,
    lie_cuda_qwen4exp_runtime **,lie_error *);
/* A failed create may leave a nonnull partial runtime handle when checked
 * device allocations or queue pins still need retirement; close that handle
 * on the same owner thread before releasing borrowed parents. */
/* Begins one prefill/decode window and admits the whole KV extent before state
 * begin. The active window proceeds asynchronously through bounded SSD PLE
 * gather, same-stream upload, full 48-layer forward and accepted-state commit.
 * `advance` is nonblocking; ready becomes true only after state commit. */
lie_status lie_cuda_qwen4exp_runtime_begin(lie_cuda_qwen4exp_runtime *,
    const int32_t *physical_token_ids,uint32_t rows,lie_error *);
/* Begin an intermediate prefill window with the same asynchronous state/PLE
 * transaction, omitting final HC readout and vocabulary projection. On READY,
 * call logits_discard to retire the committed window before the next begin.
 * logits_copy and argmax reject this window, preventing stale-logit use.
 * This mode stays outside the decode capture cache, including one-row chunks. */
lie_status lie_cuda_qwen4exp_runtime_begin_no_logits(lie_cuda_qwen4exp_runtime *,
    const int32_t *physical_token_ids,uint32_t rows,lie_error *);
/* Explicit phase for every window: LIE_CUDA_QMM_DECODE/PREFILL. logits is
 * zero only for intermediate prefill. Every prefill, including a single row
 * with logits, bypasses the decode capture cache. Preferred by model clients. */
lie_status lie_cuda_qwen4exp_runtime_begin_window(lie_cuda_qwen4exp_runtime *,
    const int32_t *physical_token_ids,uint32_t rows,uint32_t mode,
    uint32_t logits,lie_error *);
/* Select a request State while reusing the same model/workspace queue. Only
 * one window is active at once; begin_slot_window preserves normal Q2 shape
 * and transaction rules but does not batch independent slots. */
lie_status lie_cuda_qwen4exp_runtime_begin_slot_window(lie_cuda_qwen4exp_runtime *,
    uint32_t slot,const int32_t *physical_token_ids,uint32_t rows,uint32_t mode,
    uint32_t logits,lie_error *);
/* Slot-selected PREFILL variant of begin_prefetched. The optional next chunk
 * is forecast for this State before the current bounded PLE gather. */
lie_status lie_cuda_qwen4exp_runtime_begin_slot_prefetched(
    lie_cuda_qwen4exp_runtime *,uint32_t slot,
    const int32_t *physical_token_ids,uint32_t rows,uint32_t logits,
    const int32_t *next_token_ids,uint32_t next_rows,lie_error *);
/* Begin one decode row for each listed request slot and execute them as one
 * shared Q2 forward. Slots must be unique and count must be 2..state_slots.
 * Each request keeps independent State/KV/PLE/GDN parity; one joined QSA/GDN/
 * PLE forward runs on the shared stream. PLE admission and `advance` remain
 * nonblocking. On READY, cohort_logits_copy returns rows in input order.
 * The runtime queues embedding and pre-PLE layers before the SSD gather, then
 * queues the PLE-dependent suffix after the gather retires. */
lie_status lie_cuda_qwen4exp_runtime_begin_decode_cohort(
    lie_cuda_qwen4exp_runtime *,const lie_cuda_qwen4exp_runtime_cohort_item *,
    uint32_t count,lie_error *);
lie_status lie_cuda_qwen4exp_runtime_slot_snapshot(lie_cuda_qwen4exp_runtime *,
    uint32_t slot,lie_cuda_qwen_state_status *,lie_cuda_qwen_cache_status *,lie_error *);
/* IDLE only. Reset and shrink one request State to its original initial
 * capacity, preserving the other slots and shared model/workspace owners. */
lie_status lie_cuda_qwen4exp_runtime_slot_recycle(lie_cuda_qwen4exp_runtime *,
    uint32_t slot,lie_error *);
/* Prefill with a known following chunk. Forecast is submitted BEFORE the
 * current gather using the active window's raw tail; pressure may skip only
 * that optional forecast. Current read admission remains mandatory. Next
 * token storage is borrowed only during this call. Disabled read-ahead falls
 * back to the ordinary window after validating the next chunk. */
lie_status lie_cuda_qwen4exp_runtime_begin_prefetched(lie_cuda_qwen4exp_runtime *,
    const int32_t *physical_token_ids,uint32_t rows,uint32_t logits,
    const int32_t *next_token_ids,uint32_t next_rows,lie_error *);
/* Borrowed reactor FDs; drain before advance/close retry. Future/helper0 and
 * direct1; disabled future returns -1. GPU readiness is inspected separately. */
int lie_cuda_qwen4exp_runtime_io_fd(const lie_cuda_qwen4exp_runtime *,unsigned kind);
lie_status lie_cuda_qwen4exp_runtime_io_drain(lie_cuda_qwen4exp_runtime *,lie_error *);
lie_status lie_cuda_qwen4exp_runtime_ple_snapshot(lie_cuda_qwen4exp_runtime *,lie_read_ahead_state *,lie_error *);
lie_status lie_cuda_qwen4exp_runtime_advance(lie_cuda_qwen4exp_runtime *,
    uint32_t *ready,lie_error *);
/* Copies only the committed final-logit row to caller host memory. `bytes`
 * must cover vocabulary F32 or BF16 values as reported by output_f32. Reading
 * consumes READY and returns the runtime to IDLE for the next physical IDs. */
lie_status lie_cuda_qwen4exp_runtime_logits_copy(lie_cuda_qwen4exp_runtime *,
    void *host_logits,size_t bytes,uint32_t *vocabulary,uint32_t *output_f32,
    lie_error *);
/* Copies all committed cohort rows contiguously in original item order and
 * returns the matching slot IDs. A successful copy consumes READY. */
lie_status lie_cuda_qwen4exp_runtime_cohort_logits_copy(
    lie_cuda_qwen4exp_runtime *,void *host_logits,size_t bytes,uint32_t *slots,
    uint32_t slot_capacity,uint32_t *count,uint32_t *vocabulary,
    uint32_t *output_f32,lie_error *);
/* Retire a committed window without a device-to-host copy, including windows
 * begun with begin_no_logits. */
lie_status lie_cuda_qwen4exp_runtime_logits_discard(
    lie_cuda_qwen4exp_runtime *,lie_error *);
/* Selects the committed final row with the original BF16 GPU argmax and copies
 * only the winning I64 index to pinned host staging. Consumes READY on success.
 * F32-output runtimes are not supported by this sampler entry. */
lie_status lie_cuda_qwen4exp_runtime_argmax(
    lie_cuda_qwen4exp_runtime *,int32_t *physical_token_id,lie_error *);
/* Optional shared GPU sampler for a single Q2 request. The sampling profile is
 * copied at configuration; all three budgets are dedicated to this sampler
 * and its completion bridge, in addition to the already admitted runtime.
 * Positive-temperature top-k/top-p/min-p use original GPU sampling kernels.
 * Penalties, grammar and logprob require their separate binding APIs. */
typedef struct {
    lie_draft_sampling sampling;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen4exp_sampling_options;
typedef struct {
    uint32_t abi_version,struct_bytes,profile_count,reserved;
    const lie_draft_sampling *profiles; /* One immutable profile per State slot. */
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen4exp_sampling_slots_options;
#define LIE_CUDA_QWEN4EXP_SAMPLING_SLOTS_ABI 1u
lie_status lie_cuda_qwen4exp_runtime_sampling_configure(
    lie_cuda_qwen4exp_runtime *,const lie_cuda_qwen4exp_sampling_options *,lie_error *);
/* Same sampler and resource admission, with the original per-request policy
 * preserved by physical State slot. profile_count must equal runtime slots. */
lie_status lie_cuda_qwen4exp_runtime_sampling_configure_slots(
    lie_cuda_qwen4exp_runtime *,const lie_cuda_qwen4exp_sampling_slots_options *,lie_error *);
/* Begin only after committed logits are READY. Advance is nonblocking and
 * reports ready=0 without changing token. Success consumes the READY window.
 * Borrow the sampler completion FDs through sampling_fd and drain them in the
 * same reactor that advances the runtime. */
lie_status lie_cuda_qwen4exp_runtime_sampling_begin(lie_cuda_qwen4exp_runtime *,lie_error *);
/* Optional request grammar mask before sampling. HOST bits/indices are copied
 * by the existing CUDA mask owner; no logits or model forward run on CPU.
 * rows follows the current single/cohort window, not physical slot numbers.
 * Sampling advance progresses mask uploads on the same queue/completion. */
lie_status lie_cuda_qwen4exp_runtime_sampling_mask(lie_cuda_qwen4exp_runtime *,
    const lie_grammar_constraint_window *,lie_error *);
lie_status lie_cuda_qwen4exp_runtime_sampling_advance(
    lie_cuda_qwen4exp_runtime *,uint32_t *ready,int32_t *physical_token_id,lie_error *);
/* Submit one BF16 logits row per accepted decode-cohort State. Profiles and
 * absolute sampling positions are selected by physical slot; advance returns
 * tokens and their slot IDs in the original cohort order. Success consumes the
 * committed cohort. */
lie_status lie_cuda_qwen4exp_runtime_cohort_sampling_begin(
    lie_cuda_qwen4exp_runtime *,lie_error *);
lie_status lie_cuda_qwen4exp_runtime_cohort_sampling_advance(
    lie_cuda_qwen4exp_runtime *,uint32_t *ready,uint32_t *slots,
    uint32_t slot_capacity,int32_t *physical_token_ids,
    uint32_t token_capacity,uint32_t *count,lie_error *);
int lie_cuda_qwen4exp_runtime_sampling_fd(const lie_cuda_qwen4exp_runtime *,unsigned kind);
lie_status lie_cuda_qwen4exp_runtime_snapshot(
    lie_cuda_qwen4exp_runtime *,lie_cuda_qwen4exp_runtime_status *,lie_error *);
/* Completed text-prefix checkpoint bridge. Borrows the single CUDA State;
 * caller retains no view across begin/close. The non-consuming logits read
 * also supports the active slot of a multi-State runtime. It preserves BF16
 * bits through an exact F32 representation required by the shared ABI.
 * Restore remains single-State and publishes READY only after upload. */
lie_status lie_cuda_qwen4exp_runtime_checkpoint_state(
    lie_cuda_qwen4exp_runtime *,lie_cuda_qwen_state **,lie_error *);
lie_status lie_cuda_qwen4exp_runtime_checkpoint_logits_read(
    lie_cuda_qwen4exp_runtime *,float *,size_t,lie_error *);
lie_status lie_cuda_qwen4exp_runtime_checkpoint_logits_write(
    lie_cuda_qwen4exp_runtime *,const float *,size_t,lie_error *);
/* Close only after the active window has reached READY/FAILED/IDLE. Externally
 * borrowed model, weights, table, queue and memory must outlive this owner. */
lie_status lie_cuda_qwen4exp_runtime_close(
    lie_cuda_qwen4exp_runtime **,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
