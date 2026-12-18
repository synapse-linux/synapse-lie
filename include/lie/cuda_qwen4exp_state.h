/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_STATE_H
#define LIE_CUDA_QWEN4EXP_STATE_H
#include "lie/cuda_qwen4exp_compute.h"
#include "lie/cuda_gdn_cycle.h"
#include "lie/cuda_gdn_pending.h"
#include "lie/cuda_attn_multi.h"
#include "lie/cuda_qwen_state.h"
#include "lie/qwen4exp_gguf.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS 16u
#define LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS 36u
/* Stable HOST state descriptors retained by lie_cuda_gdn_cycle_begin through
 * the shared GDN candidate/acceptance frontier. Per-request State remains the
 * owner of these device banks; this adapter only selects the active bank. */
typedef struct {
    lie_cuda_gdn_pending_state pending;
    lie_cuda_span convolution[LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS];
    lie_cuda_span recurrent[LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS];
} lie_cuda_qwen4exp_gdn_cohort_state;
/* Adapts the validated Qwen4Exp autoregressive schedule to LIE's shared
 * dynamic state/cache implementation. Capacity cannot exceed model context;
 * this does not create model weights or an inference graph. */
lie_status lie_cuda_qwen4exp_state_plan(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen_state_options *,uint32_t reserve_positions,
    lie_cuda_qwen_state_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_state_create(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen_state_options *,uint32_t reserve_positions,
    lie_cuda_qwen_state **,lie_error *);
lie_status lie_cuda_qwen4exp_state_create_shared(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen_state_options *,uint32_t reserve_positions,
    lie_cuda_memory *,lie_cuda_qwen_state **,lie_error *);

/* Construct the shared TensorFold GDN pending-state table for a decode
 * cohort. Stable nonzero stream_ids identify the same request across rounds;
 * selected_banks is U32[count,model_recurrent_layers] and carries GDN's own
 * bank parity, independent of the State's cache/PLE parity. The caller retains
 * `out` through cycle completion and acceptance. Metadata only; no cycle begin
 * or State mutation. */
lie_status lie_cuda_qwen4exp_gdn_cohort_bind_states(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,const uint64_t *,const uint32_t *,uint32_t,
    lie_cuda_qwen4exp_gdn_cohort_state *,uint32_t,lie_error *);
/* Begin the matching shared GDN pending generation after all request States
 * are ACTIVE. The core must already have each stable stream ID registered.
 * `out` remains caller-owned through cycle completion/acceptance. If cycle
 * begin fails after the pending core accepts the cohort, `ticket` still names
 * that generation, the cycle is aborted, and both owners must be retired
 * rather than reused; `out` is unchanged on that failure. */
lie_status lie_cuda_qwen4exp_gdn_cohort_begin(
    lie_pending_rows *,lie_cuda_gdn_cycle *,const lie_qwen4exp_gguf *,
    lie_cuda_qwen_state *const *,const lie_cuda_qwen_state_ticket *,
    const uint64_t *,const uint32_t *,uint32_t,
    lie_cuda_qwen4exp_gdn_cohort_state *,uint32_t,
    lie_pending_rows_ticket *,lie_error *);
/* One token per stream. Read the current State banks and write the other
 * banks. Both caller-owned destination arrays use [layer][stream] order
 * and remain live through the acceptance event. */
lie_status lie_cuda_qwen4exp_gdn_cohort_begin_paired(
    lie_pending_rows *,lie_cuda_gdn_cycle *,const lie_qwen4exp_gguf *,
    lie_cuda_qwen_state *const *,const lie_cuda_qwen_state_ticket *,
    const uint64_t *,uint32_t,lie_cuda_span destination_convolution,
    lie_cuda_span destination_recurrent,lie_pending_rows_ticket *,lie_error *);
/* Attach one shared retained GDN cycle/ticket to every recurrent layer in the
 * validated 48-layer graph. The per-layer cycle ordinals and original typed
 * weights are staged first; no layer descriptor or output binding changes on
 * a preflight refusal. Caller retains bindings through forward drain. */
lie_status lie_cuda_qwen4exp_gdn_cohort_bind_layers(
    const lie_qwen4exp_gguf *,lie_cuda_gdn_cycle *,lie_pending_rows_ticket,
    lie_cuda_qwen4exp_decoder_layer *,uint32_t,
    lie_cuda_qwen4exp_gdn_multi_binding *,uint32_t,lie_error *);
/* Build the original AttnStep HOST pointer/position/capacity table and the
 * per-attention-layer multi-storage bindings from ACTIVE request States.
 * HOST table buffers are packed here; caller queues exact copies to the
 * supplied DEVICE spans on the graph stream before forward preflight. All
 * descriptor arrays remain caller-owned through completion/drain. */
lie_status lie_cuda_qwen4exp_qsa_cohort_bind_tables(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,
    lie_cuda_attn_multi_binding *,uint32_t,
    lie_cuda_attn_multi_storage_binding *,uint32_t,
    lie_row_tables_segment *,uint32_t,lie_row_pointer_loan *,uint32_t,
    lie_cuda_span *,uint32_t,uint32_t *,uint32_t,
    lie_row_tables_span,lie_row_tables_span,
    lie_cuda_span,lie_cuda_span,lie_cuda_span,
    lie_row_tables_info *,lie_error *);
/* Attach the already packed/upload-queued per-layer QSA tables to the twelve
 * attention descriptors. Validates each storage ordinal and device extent
 * before publishing any descriptor pointer. The table owner stays borrowed
 * through forward completion/drain. */
lie_status lie_cuda_qwen4exp_qsa_cohort_bind_layers(
    const lie_qwen4exp_gguf *,lie_cuda_qwen4exp_decoder_layer *,uint32_t,
    lie_cuda_attn_multi_storage_binding *,uint32_t,uint32_t,lie_error *);
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_attn_multi_binding *bindings;uint32_t binding_capacity;
    lie_cuda_attn_multi_storage_binding *storage;uint32_t storage_capacity;
    lie_row_tables_segment *segments;uint32_t segment_capacity;
    lie_row_pointer_loan *loans;uint32_t loan_capacity;
    lie_cuda_span *positions;uint32_t position_capacity;
    uint32_t *capacities;uint32_t capacity_capacity;
    lie_row_tables_span host_ints,host_pointers,host_capacities;
    lie_cuda_span device_ints,device_pointers,device_capacities;
    lie_row_tables_info layout;
} lie_cuda_qwen4exp_qsa_cohort_resources;
#define LIE_CUDA_QWEN4EXP_QSA_COHORT_RESOURCES_ABI 1u
/* Full host preparation sequence: build packed tables, validate/attach the
 * twelve attention layers, then queue all three H2D copies on their common
 * stream. On upload failure, layer pointers are restored; if any earlier copy
 * was queued, caller must drain that stream before reusing any table loan. */
lie_status lie_cuda_qwen4exp_qsa_cohort_prepare(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,
    lie_cuda_qwen4exp_decoder_layer *,uint32_t,
    lie_cuda_qwen4exp_qsa_cohort_resources *,lie_error *);
/* Queue the exact packed QSA integer, pointer and capacity tables returned by
 * the binder to their DEVICE loans on the common graph stream. The caller
 * retains HOST sources and State/cache loans through forward drain. If a later
 * copy fails, earlier copies may already be queued; drain the stream before
 * releasing or reusing any source/destination loan. */
lie_status lie_cuda_qwen4exp_qsa_cohort_upload(
    lie_row_tables_span,lie_row_tables_span,lie_row_tables_span,
    lie_cuda_span,lie_cuda_span,lie_cuda_span,
    const lie_row_tables_info *,void *,lie_error *);
/* Join ACTIVE decode/prefill token windows and their exact physical PLE row
 * IDs in slot order. `ple_row_scratch` is caller-owned staging and may be
 * modified on failure; joined outputs and counts change only on success. */
lie_status lie_cuda_qwen4exp_cohort_inputs_build(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,
    int32_t *,uint32_t,uint32_t *,uint32_t,uint32_t *,uint32_t,
    uint32_t *,uint32_t *,lie_error *);
/* Upload joined physical token IDs from a pinned HOST loan to the DEVICE
 * embedding input on the shared graph stream. Validate every token and both
 * pointer types before queueing the single bounded H2D copy. */
lie_status lie_cuda_qwen4exp_cohort_ids_upload(
    lie_cuda_span host_ids,lie_cuda_span device_ids,uint32_t rows,
    uint32_t vocabulary,void *stream,lie_error *);

/* Bind one ACTIVE Qwen state window to the already weighted 48-layer graph.
 * The ticket must identify the current ACTIVE generation. This transaction
 * connects GDN state/conv ping-pong banks, QSA KV/index caches and position,
 * and PLE tail banks, and specializes row/context extents for this window.
 * Token IDs remain in the state owner for the embedding caller to bind to its
 * `ids` span. Caller first binds weights, then state and planned scratch, and
 * retains the state/workspace owners through completion, seal and resolve. */
lie_status lie_cuda_qwen4exp_decoder_bind_state(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,
    lie_cuda_qwen4exp_decoder_layer *,uint32_t layer_count,
    lie_cuda_qwen4exp_ple_args *,lie_error *);

/* Bind an ACTIVE state window into the complete forward descriptor. In
 * addition to the decoder/cache banks, this connects IDs/row count/queue to
 * embedding, specializes decoder rows, and selects the head's all-row or
 * final-row H/PSS view. Existing model/weight ownership and output/workspace
 * spans are preserved. The operation preflights the forward aliases, then
 * commits the graph and compute descriptor together. */
lie_status lie_cuda_qwen4exp_compute_bind_state(
    lie_cuda_qwen4exp_compute_args *,lie_cuda_qwen_state *,
    lie_cuda_qwen_state_ticket,lie_cuda_qwen4exp_decoder_layer *,
    uint32_t layer_count,lie_cuda_qwen4exp_ple_args *,lie_error *);

/* Explicit request-phase binders. They preserve the phase through row
 * slicing, including one-row prefill and final-head views. Invalid phases
 * fail before descriptor mutation. Legacy binders retain their row convention. */
lie_status lie_cuda_qwen4exp_decoder_bind_state_mode(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,
    lie_cuda_qwen4exp_decoder_layer *,uint32_t layer_count,
    lie_cuda_qwen4exp_ple_args *,uint32_t mode,lie_error *);
/* Build the per-request PLE state loans for a joined row cohort. Each ticket
 * must be ACTIVE on the graph's stream; `kept` is the accepted prefix length
 * for that slot and `statuses` supplies one independent device U32 per slot.
 * Segment storage is caller-owned and must remain live through PLE enqueue.
 * The helper only binds state; decoder validation still checks all workspace,
 * alias and cohort geometry before any kernel is submitted. */
lie_status lie_cuda_qwen4exp_ple_cohort_bind_states(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,const uint32_t *,
    const lie_cuda_span *,uint32_t,lie_cuda_qwen4exp_ple_cohort_args *,
    lie_error *);
/* Verify and specialize every QSA multi-storage binding for the same ACTIVE
 * decode cohort. The prebuilt AttnStep tables must name each slot's exact
 * position, capacity and original KV/index/pooled loans. On success, QSA
 * descriptors carry the joined row count and first slot's common position;
 * decoder/kernel preflight remains responsible for device-table integrity. */
lie_status lie_cuda_qwen4exp_qsa_cohort_bind_states(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,
    lie_cuda_qwen4exp_decoder_layer *,uint32_t,uint32_t,lie_error *);
/* Transactionally bind a joined decode forward. `cohort.segments` must
 * already contain each slot's accepted count and independent device status
 * loan; the helper derives tails and validates QSA tables. `joined_ids` and
 * `joined_ple_words_host` are caller-owned contiguous buffers assembled from
 * the active windows and retained through their consumers. The graph/workspace
 * must already cover the joined rows and maximum slot cache capacity. This
 * binds and validates only; submit, completion and per-State commit stay with
 * the runtime owner. */
lie_status lie_cuda_qwen4exp_compute_bind_cohort(
    lie_cuda_qwen4exp_compute_args *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,
    lie_cuda_qwen4exp_decoder_layer *,uint32_t,
    lie_cuda_qwen4exp_ple_cohort_args *,lie_cuda_span joined_ids,
    lie_cuda_span joined_ple_words_host,uint32_t mode,lie_error *);
/* Submit an already bound joined forward, seal the shared GDN numerical
 * frontier, then seal every participating State against the same status word.
 * A failed enqueue/GDN seal aborts the cycle and seals all States cancelled. */
lie_status lie_cuda_qwen4exp_compute_submit_cohort(
    lie_cuda_qwen4exp_compute_args *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,lie_cuda_gdn_cycle *,
    lie_pending_rows_ticket,lie_error *);
/* Seal a joined forward whose prefix was already enqueued while the SSD PLE
 * gather ran and whose suffix/completion-status reduction are now queued.
 * Caller must have enqueued the complete forward on the States' shared stream. */
lie_status lie_cuda_qwen4exp_compute_seal_cohort(
    lie_cuda_qwen4exp_compute_args *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,lie_cuda_gdn_cycle *,
    lie_pending_rows_ticket,lie_error *);
/* Nonblocking joint frontier: inspect the shared GDN event and every State
 * event even if one reports an error. `ready` is true only when all retired. */
lie_status lie_cuda_qwen4exp_compute_poll_cohort(
    lie_cuda_gdn_cycle *,lie_pending_rows_ticket,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,uint32_t *ready,lie_error *);
/* Accept a READY cohort only when each complete State window is retained.
 * The explicit `kept_rows` therefore must equal each State's active row count;
 * speculative partial-prefix acceptance needs a prefix-capable State owner. */
lie_status lie_cuda_qwen4exp_compute_accept_cohort(
    lie_cuda_gdn_cycle *,lie_pending_rows_ticket,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,const int32_t *kept_rows,
    lie_cuda_span completion_status,lie_error *);
/* Nonblocking acceptance retirement checks the GDN commit frontier and every
 * State metadata commit, including already synchronous IDLE slots. */
lie_status lie_cuda_qwen4exp_compute_poll_accept_cohort(
    lie_cuda_gdn_cycle *,lie_pending_rows_ticket,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,uint32_t *ready,lie_error *);
lie_status lie_cuda_qwen4exp_compute_bind_state_mode(
    lie_cuda_qwen4exp_compute_args *,lie_cuda_qwen_state *,
    lie_cuda_qwen_state_ticket,lie_cuda_qwen4exp_decoder_layer *,
    uint32_t layer_count,lie_cuda_qwen4exp_ple_args *,uint32_t mode,lie_error *);

/* Bind and enqueue one active forward window, then seal its completion status
 * on the state queue. If binding or enqueue fails, seal an empty cancelled
 * completion so already submitted work remains fenced. In either case, the
 * caller must retain every loan and drive lie_cuda_qwen4exp_compute_poll until
 * the ticket is done. */
lie_status lie_cuda_qwen4exp_compute_submit(
    lie_cuda_qwen4exp_compute_args *,lie_cuda_qwen_state *,
    lie_cuda_qwen_state_ticket,lie_cuda_qwen4exp_decoder_layer *,
    uint32_t layer_count,lie_cuda_qwen4exp_ple_args *,lie_error *);

/* Nonblocking completion/commit step for a submitted ticket. `done` becomes
 * true after accepted metadata commits or a rejected window is discarded;
 * `committed` is true only after successful state publication. Cancellation
 * and nonzero aggregated numerical status are discarded and returned as
 * errors. The output owner may publish logits only after committed is true. */
lie_status lie_cuda_qwen4exp_compute_poll(
    lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t *done,
    uint32_t *committed,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
