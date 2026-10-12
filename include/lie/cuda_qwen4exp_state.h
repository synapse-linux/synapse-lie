/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_STATE_H
#define LIE_CUDA_QWEN4EXP_STATE_H
#include "lie/cuda_qwen4exp_compute.h"
#include "lie/cuda_gdn_cycle.h"
#include "lie/cuda_gdn_pending.h"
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
