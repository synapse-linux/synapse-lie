/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SESSION_CONTROL_H
#define LIE_QWEN_SESSION_CONTROL_H
#include "lie/session_storage.h"
#include "lie/qwen_mtp_length.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed immutable execution facts and nonthrowing selected leaves. No
 * ownership transfer, scheduling thread, kernel, extra wait or automatic retry.
 * Model/session binding guarantees stable facts through this call. Leaves may
 * mutate device/controller state; failure retains their exact partial state.
 * Only the C17 owner publishes host tokens/validity after successful forward.
 * reset_device/policy/rewind preserve the original three distinct boundaries. */
typedef struct {
    lie_status host_storage_status;
} lie_qwen_session_control_result;
typedef struct {
    lie_status (*reset_device)(void *, lie_error *);
    lie_status (*reset_policy)(void *, lie_error *);
    lie_status (*rewind)(void *, lie_error *);
    lie_status (*catch_up)(void *, int32_t, lie_error *);
    lie_status (*forward)(void *, const int32_t *, size_t, bool prefill,
        float *logits, lie_error *);
} lie_qwen_session_control_operations;
typedef struct {
    const lie_qwen_session_control_operations *operations;
    void *context;
    uint32_t context_tokens, chunk_tokens, kept_hidden_rows;
    bool mtp;
    lie_qwen_session_control_result *result; /* Optional borrowed exception detail. */
    /* Full predictor caches leave one known-successor row at each prefill
     * boundary. Consume it before the next target chunk, including after a
     * prefix restore. False preserves the decode-only predictor contract. */
    bool mtp_prefill_cache;
} lie_qwen_session_execution;
/* Caller-serialized, nonreentrant host/device root. Inputs are readable,
 * retained for the whole operation and disjoint from mutable host storage.
 * Existing error strings and validity/reset/publication order are preserved.
 * Reset preserves logits, verification, draft token and statistics, as before.
 * Append allocation failure occurs AFTER forward/hidden-base publication and
 * leaves the session invalid; the operation returns LIE_BACKEND_FAILED because
 * this is not a pre-mutation resource refusal. result records the storage
 * status for private exception projection and is reset at each Sync/Evaluate.
 * Private C++ bindings rethrow captured leaf/storage exceptions only after C
 * returns, preserving original exception identity without unwinding C frames. */
lie_status lie_qwen_session_reset(lie_qwen_session_host *,
    const lie_qwen_session_control_operations *, void *, lie_error *);
lie_status lie_qwen_session_sync(lie_qwen_session_host *,
    const lie_qwen_session_execution *, const int32_t *, size_t, lie_error *);
lie_status lie_qwen_session_evaluate(lie_qwen_session_host *,
    const lie_qwen_session_execution *, int32_t, lie_error *);
/* One decode cycle. Prepare decides whether the request has work after the
 * anchor/stop checks. Forward and finish remain nonthrowing provider leaves;
 * a leaf failure leaves the host invalid for explicit Sync recovery. */
typedef struct {
    lie_status (*prepare)(void *, bool *has_work, lie_error *);
    lie_status (*forward)(void *, lie_error *);
    lie_status (*finish)(void *, lie_error *);
} lie_qwen_session_decode_operations;
lie_status lie_qwen_session_decode(lie_qwen_session_host *,
    const lie_qwen_session_decode_operations *, void *, lie_error *);
/* Publish one verified decode cycle after its device forward/rollback. C17
 * owns host history, hidden base, draft statistics and length policy. The
 * borrowed callback preserves the existing sampler/result/device order and
 * must not unwind across this C boundary. A failed append leaves the host
 * invalid, with the same partial hidden-base/length state as the old path.
 * chain is disjoint from host storage and remains readable through callbacks. */
typedef enum {
    LIE_QWEN_DECODE_ACCEPT = 1,
    LIE_QWEN_DECODE_RESULT = 2,
    LIE_QWEN_DECODE_REWIND = 3,
    LIE_QWEN_DECODE_DEFER = 4,
    LIE_QWEN_DECODE_RESULT_APPEND = 5
} lie_qwen_decode_commit_action;
typedef struct {
    const int32_t *chain;
    size_t chain_count, keep;
    uint32_t base;
    bool speculative, stop, has_correction, correction_replayed;
    int32_t correction;
    uint32_t lookup_start, copied;
} lie_qwen_decode_commit_plan;
typedef lie_status (*lie_qwen_decode_commit_leaf)(void *,
    lie_qwen_decode_commit_action, const int32_t *, size_t, lie_error *);
lie_status lie_qwen_decode_commit(lie_qwen_session_host *,
    lie_qwen_mtp_length *, const lie_qwen_decode_commit_plan *,
    lie_qwen_decode_commit_leaf, void *, lie_error *);
/* Prepare the reached isolated/batched decode request. C17 owns validation,
 * result/stop order, MTP width and the draft-advance loop. Numerical draw,
 * stop observation, proposal sampling and device catch-up/forward remain
 * borrowed leaves. The provider's pending chain is populated by INIT/APPEND;
 * a failed leaf retains its exact partial state for outer invalidation. */
typedef enum {
    LIE_QWEN_PREPARE_RESET_RESULT = 1,
    LIE_QWEN_PREPARE_FACTS = 2,
    LIE_QWEN_PREPARE_MARK_STOP = 3,
    LIE_QWEN_PREPARE_DRAW_ANCHOR = 4,
    LIE_QWEN_PREPARE_CHECK_STOP = 5,
    LIE_QWEN_PREPARE_SAMPLE_MODE = 6,
    LIE_QWEN_PREPARE_CATCH_UP = 7,
    LIE_QWEN_PREPARE_INIT_PENDING = 8,
    LIE_QWEN_PREPARE_APPEND_DRAFT = 9,
    LIE_QWEN_PREPARE_MTP_FORWARD = 10,
    /* Lookup-only leaves. SAMPLE_MODE still binds the neural vocabulary after
     * a greedy copy miss; LOOKUP_MODE reads sampler facts without that work. */
    LIE_QWEN_PREPARE_LOOKUP_MODE = 11,
    LIE_QWEN_PREPARE_COPY_APPEND = 12,
    LIE_QWEN_PREPARE_CATCH_UP_NO_HEAD = 13,
    LIE_QWEN_PREPARE_REFRESH_DRAFT = 14,
    LIE_QWEN_PREPARE_LOOKUP_READY = 15
} lie_qwen_decode_prepare_action;
typedef struct {
    size_t max_tokens, history_tokens, context_tokens, max_speculative;
    size_t width;
    uint32_t base, batch_drafts;
    int32_t anchor;
    bool has_result, stop_at_eos, mtp_enabled, defer_head;
    bool has_batch_drafts, sampled, gpu_greedy, stop;
    int32_t copy_token;
} lie_qwen_decode_prepare_state;
typedef lie_status (*lie_qwen_decode_prepare_leaf)(void *,
    lie_qwen_decode_prepare_action, lie_qwen_decode_prepare_state *, lie_error *);
lie_status lie_qwen_decode_prepare(lie_qwen_mtp_length *,
    lie_qwen_decode_prepare_state *, lie_qwen_decode_prepare_leaf,
    void *, lie_error *);
/* Request-local borrowed binding. C17 owns the lookup cap/source/count and
 * selects every copied ID. INIT_PENDING creates exactly the anchor; APPEND
 * leaves append exactly one ID to this I32 chain. COPY_APPEND also publishes
 * a point-mass proposal in sampled mode, with no sampler draw or Accept call.
 * REFRESH_DRAFT binds the completed neural head after catch-up; LOOKUP_READY
 * projects final width/mode into pending metadata. A failed leaf preserves
 * its partial pending state for normal caller invalidation/retirement.
 * Committed history and its index stay immutable through these callbacks,
 * and committed storage is disjoint from the mutable pending chain. */
typedef struct {
    lie_qwen_prompt_lookup *owner;
    const int32_t *committed;
    size_t count;
    lie_session_buffer *chain;
    lie_qwen_prompt_lookup_stop is_stop;
    void *stop_context;
    uint32_t cap, source_start, copied;
} lie_qwen_decode_lookup;
lie_status lie_qwen_decode_prepare_lookup(lie_qwen_mtp_length *,
    lie_qwen_decode_prepare_state *, lie_qwen_decode_lookup *,
    lie_qwen_decode_prepare_leaf, void *, lie_error *);
/* Verify a prepared speculative chain before device rollback. C17 owns the
 * accept/stop/reject order and correction publication. The provider lends its
 * unchanged greedy predictions, sampled residual and deterministic verifier;
 * callbacks must not unwind across C. CHECK_STOP also records the existing
 * terminal observation. Deterministic VERIFY performs its own stop and sampler
 * acceptance, exactly once, before returning a decision. */
typedef enum {
    LIE_QWEN_VERIFY_ACCEPT_ANCHOR = 1,
    LIE_QWEN_VERIFY_GREEDY_BATCH = 2,
    LIE_QWEN_VERIFY_GREEDY_ITEM = 3,
    LIE_QWEN_VERIFY_SAMPLED_ITEM = 4,
    LIE_QWEN_VERIFY_DETERMINISTIC_ITEM = 5,
    LIE_QWEN_VERIFY_CHECK_STOP = 6,
    LIE_QWEN_VERIFY_ACCEPT_TOKEN = 7
} lie_qwen_decode_verify_action;
typedef enum {
    LIE_QWEN_VERIFY_REJECT = 0,
    LIE_QWEN_VERIFY_ACCEPT = 1,
    LIE_QWEN_VERIFY_STOP = 2
} lie_qwen_decode_verify_decision;
typedef struct {
    const int32_t *chain;
    size_t chain_count, keep;
    int32_t token, correction;
    float value;
    bool gpu_greedy, sampled, accepted, stop, has_correction;
    lie_qwen_decode_verify_decision decision;
} lie_qwen_decode_verify_state;
typedef lie_status (*lie_qwen_decode_verify_leaf)(void *,
    lie_qwen_decode_verify_action, lie_qwen_decode_verify_state *, lie_error *);
lie_status lie_qwen_decode_verify(lie_qwen_decode_verify_state *,
    lie_qwen_decode_verify_leaf, void *, lie_error *);
/* Finish one prepared decode after numerical forward. For speculative work,
 * C17 verifies, publishes the stop decision, rolls back device rows, copies
 * logits only on the non-GPU-verification route, then commits host state.
 * The provider lends these exact device/sampler operations without a new
 * allocation or synchronization. commit_attempted distinguishes a failed
 * host commit from a failed verification/device leaf for exception projection. */
typedef enum {
    LIE_QWEN_FINISH_SET_STOP = 1,
    LIE_QWEN_FINISH_ROLLBACK = 2,
    LIE_QWEN_FINISH_COPY_LOGITS = 3,
    LIE_QWEN_FINISH_REPLAY_CORRECTION = 4
} lie_qwen_decode_finish_action;
typedef struct {
    const int32_t *chain;
    size_t chain_count, keep;
    uint32_t base;
    int32_t correction;
    bool speculative, sampled, gpu_greedy, gpu_verification;
    bool stop, has_correction, eager_correction, correction_replayed;
    bool commit_attempted;
    uint32_t lookup_start, copied;
} lie_qwen_decode_finish_state;
typedef lie_status (*lie_qwen_decode_finish_leaf)(void *,
    lie_qwen_decode_finish_action, const lie_qwen_decode_finish_state *,
    lie_error *);
lie_status lie_qwen_decode_finish(lie_qwen_session_host *,
    lie_qwen_mtp_length *, lie_qwen_decode_finish_state *,
    lie_qwen_decode_verify_leaf, void *,
    lie_qwen_decode_finish_leaf, void *,
    lie_qwen_decode_commit_leaf, void *, lie_error *);
/* Build the original predictor catch-up tokens from the C17 physical history.
 * The caller lends the current device MTP position and a distinct I32 scratch
 * buffer. An up-to-date predictor leaves scratch/hidden_row untouched. After
 * an allocation failure, scratch retains its exact partial state for caller
 * retirement; no device operation has happened yet. */
lie_status lie_qwen_draft_replay(const lie_qwen_session_host *,
    uint32_t mtp_position, int32_t next_token, lie_session_buffer *scratch,
    int32_t *hidden_row, lie_error *);
/* The per-request pending chain is separate from committed host history.
 * BEGIN replaces it with the selected anchor; APPEND publishes one already
 * sampled draft token. The C17 buffer owns allocation and retirement, while
 * the provider still lends proposal sampling and numerical device work. */
lie_status lie_qwen_pending_chain_begin(lie_session_buffer *, int32_t anchor,
    lie_error *);
lie_status lie_qwen_pending_chain_append(lie_session_buffer *, int32_t draft,
    lie_error *);
/* Per-request scalar pending state accompanies the C17-owned token chain.
 * Capture the one proposal RNG word at its original point before the provider
 * constructs its borrowed draft sampler. BEGIN follows the unchanged chain
 * allocation and publishes the same fields in their original order. The
 * provider still owns proposal sampling and device-forward leaves. */
typedef struct {
    uint32_t base;
    bool speculative, sampled, gpu_greedy, gpu_verification;
    size_t width;
    uint64_t draft_rng;
    int32_t draft;
} lie_qwen_pending_decode_state;
void lie_qwen_pending_capture_rng(lie_qwen_pending_decode_state *, uint64_t);
void lie_qwen_pending_begin_plain(lie_qwen_pending_decode_state *,
    uint32_t base);
void lie_qwen_pending_begin_speculative(lie_qwen_pending_decode_state *,
    uint32_t base, size_t width, int32_t draft, bool sampled,
    bool gpu_greedy);
void lie_qwen_pending_set_draft(lie_qwen_pending_decode_state *, int32_t);
/* Before appending the sole greedy draft to an anchor. Score is the positive
 * binary32 probability encoded by the head. Below 0.60F the pending row
 * becomes a plain anchor. Failure leaves the row unchanged. */
bool lie_qwen_pending_filter_greedy(lie_qwen_pending_decode_state *,
    size_t chain_count, uint32_t score_bits);
bool lie_qwen_pending_more(const lie_qwen_pending_decode_state *,
    size_t chain_count);
/* Publish one selected batch-Evaluate token after its forward/logit selection.
 * The original batch path keeps the immediately previous position as its
 * hidden base. The outer batch finalizer owns validity and retry; allocation
 * failure leaves hidden_base advanced but the history unappended, matching the
 * selected provider's partial state before exception projection. */
lie_status lie_qwen_batch_evaluate_publish(lie_qwen_session_host *,
    int32_t token, lie_error *);
/* Commit validated snapshot host buffers after the borrowed device restore
 * has succeeded and its position/hidden-row counts match the parsed header.
 * The caller keeps the original mismatch/reset path outside this function.
 * Both staged buffers are move-only and distinct from host storage. The
 * commit preserves token move, logit move, hidden base, draft token, policy,
 * statistics and validity publication order. */
lie_status lie_qwen_snapshot_restore_commit(lie_qwen_session_host *,
    lie_qwen_mtp_length *policy, const lie_qwen_mtp_length *restored_policy,
    lie_session_buffer *staged_tokens, lie_session_buffer *staged_logits,
    uint32_t position, uint32_t hidden_rows, lie_error *);
/* Lookup-aware restore refuses missing/out-of-range state before mutation.
 * The index rebuilds lazily; the saved request boundary and resume survive.
 * The legacy restore entry point refuses a lookup-enabled host. */
lie_status lie_qwen_snapshot_restore_lookup_commit(lie_qwen_session_host *,
    lie_qwen_mtp_length *policy, const lie_qwen_mtp_length *restored_policy,
    lie_session_buffer *staged_tokens, lie_session_buffer *staged_logits,
    uint32_t position, uint32_t hidden_rows,
    const lie_qwen_prompt_lookup_state *, lie_error *);
/* Rebinding an image prompt invalidates an existing physical history only if
 * its consumed-image identity changes. The caller borrows both identities;
 * attach is a nonthrowing device leaf and publishes no C++ prompt pointer.
 * A failed attach leaves the host invalid for an explicit recovery/reset. */
lie_status lie_qwen_session_configure_vision(lie_qwen_session_host *,
    const lie_qwen_session_control_operations *, void *reset_context,
    const uint8_t *incoming, size_t incoming_bytes,
    const uint8_t *current, size_t current_bytes,
    lie_status (*attach)(void *, lie_error *), void *attach_context, lie_error *);
/* Batch admission and failure policy. The caller owns peer lifetimes and
 * evaluates mutable session facts just before each admission attempt. A model
 * anchor is published only after that peer passes cancellation. */
typedef enum {
    LIE_QWEN_BATCH_DECODE = 1,
    LIE_QWEN_BATCH_EVALUATE = 2
} lie_qwen_batch_kind;
typedef struct {
    const void *session, *model, *sampler, *result;
    bool host_valid;
    bool token_eligible;
} lie_qwen_batch_peer;
typedef enum {
    LIE_QWEN_BATCH_DONE = 0,
    LIE_QWEN_BATCH_CANCEL = 1,
    LIE_QWEN_BATCH_RETRY = 2,
    LIE_QWEN_BATCH_FAILED = 3
} lie_qwen_batch_finish;
bool lie_qwen_batch_admit(const lie_qwen_batch_peer *, size_t count,
    size_t index, lie_qwen_batch_kind, const void *accepted_model);
/* Visit each peer in request order. The caller prebinds immutable session,
 * sampler and result identities for duplicate checks. read obtains current
 * model/eligibility facts; cancellation is checked only after admission.
 * The common model anchor advances only for a selected peer. Callbacks must
 * not unwind through C; false stops without publishing later peers. */
typedef struct {
    bool (*read)(void *, size_t, lie_qwen_batch_peer *);
    bool (*reject)(void *, size_t);
    bool (*check_cancellation)(void *, size_t, bool *accepted);
    bool (*accept)(void *, size_t);
} lie_qwen_batch_collect_operations;
bool lie_qwen_batch_collect(lie_qwen_batch_peer *, size_t count,
    lie_qwen_batch_kind, const lie_qwen_batch_collect_operations *,
    void *context, size_t *selected);
/* Freeze the physical rows submitted to one batch forward. ready is the
 * provider's live cancellation result immediately before the forward;
 * tokens is the prepared chain length. Offsets are prefix counts in request
 * order, including for peers excluded from this forward. The provider owns
 * token/device pointers and rechecks cancellation after the forward. */
typedef struct {
    bool ready;
    size_t tokens;
} lie_qwen_batch_forward_row;
typedef struct {
    bool included;
    uint32_t offset;
} lie_qwen_batch_forward_position;
bool lie_qwen_batch_forward_plan(const lie_qwen_batch_forward_row *,
    size_t count, lie_qwen_batch_forward_position *, uint32_t *total_rows,
    size_t *included_count);
/* Complete each selected batch row after ForwardBatch, in request order.
 * The provider lends live error/cancellation facts, numerical logit selection
 * and the existing decode or Evaluate host finish leaf. A failed selection
 * leaves the outcome incomplete; a zero-token decode completes without a
 * selection. Callbacks retain their original per-row errors and must not
 * unwind through C. Evaluation always selects one forwarded row. */
typedef struct {
    size_t tokens;
    uint32_t offset;
} lie_qwen_batch_completion_row;
typedef struct {
    bool (*has_error)(void *, size_t, bool *);
    bool (*cancelled)(void *, size_t, bool *);
    bool (*mark_cancelled)(void *, size_t);
    bool (*select_logits)(void *, size_t, uint32_t, bool *);
    bool (*finish)(void *, size_t, bool *);
    bool (*publish)(void *, size_t, bool);
} lie_qwen_batch_completion_operations;
bool lie_qwen_batch_complete(lie_qwen_batch_kind,
    const lie_qwen_batch_completion_row *, size_t,
    const lie_qwen_batch_completion_operations *, void *);
lie_qwen_batch_finish lie_qwen_batch_finish_peer(bool completed,
    bool has_error, bool cancelled, bool same_mutation_epoch);
bool lie_qwen_batch_invalidate_failed(bool completed, bool same_mutation_epoch);
/* Finalize peers in request order after the provider's batch forward. C17
 * owns retry selection and host validity. Callbacks expose live facts, perform
 * the existing single-peer numerical retry, retain error strings and publish
 * outcomes. They must not unwind through C; a false return stops processing. */
typedef enum {
    LIE_QWEN_BATCH_ERROR_CANCELLED = 1,
    LIE_QWEN_BATCH_ERROR_EXECUTION = 2,
    LIE_QWEN_BATCH_ERROR_REQUEST = 3
} lie_qwen_batch_error_kind;
typedef struct {
    lie_qwen_session_host *host; /* Null for a rejected request. */
    bool completed, has_error, cancelled, same_mutation_epoch;
} lie_qwen_batch_state;
typedef struct {
    bool (*read)(void *, size_t, lie_qwen_batch_state *);
    bool (*retry)(void *, size_t);
    bool (*set_error)(void *, size_t, lie_qwen_batch_error_kind);
    bool (*publish)(void *, size_t, bool completed);
} lie_qwen_batch_final_operations;
bool lie_qwen_batch_finalize(size_t count,
    const lie_qwen_batch_final_operations *, void *context, bool *all_completed);

/* Drive the original batched MTP head/body rounds. The borrowed row indices
 * remain stable for each callback. Ready is checked again after heads, so a
 * cancelled peer never appends a draft or enters the next body batch. Device
 * operations and proposal sampling remain leaves supplied by the provider.
 * Callbacks return false on failure and retain their own error/exception. */
typedef struct {
    bool (*ready)(void *, size_t row, bool *is_ready);
    bool (*heads)(void *, const size_t *rows, size_t count);
    bool (*append)(void *, size_t row, bool *needs_body);
    bool (*bodies)(void *, const size_t *rows, size_t count);
} lie_qwen_mtp_round_operations;
bool lie_qwen_mtp_run_rounds(size_t rows,
    const lie_qwen_mtp_round_operations *, void *context);
#ifdef __cplusplus
}
#endif
#endif
