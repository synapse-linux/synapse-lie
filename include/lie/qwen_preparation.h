/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_PREPARATION_H
#define LIE_QWEN_PREPARATION_H
#include "lie/executor.h"
#include "lie/qwen_ngram.h"
#include "lie/row_stage.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_PREPARATION_ABI 2u
#define LIE_QWEN_PREPARATION_MAX_SEQUENCES 64u
typedef struct lie_qwen_preparation lie_qwen_preparation;
/* Owned by the inference owner, never a model/session address. Copies are
 * observations, not additional owners. A mutation must invalidate first. */
typedef struct {
    uint64_t model, sequence, generation, revision;
} lie_qwen_preparation_sequence;
typedef struct {
    uint32_t abi_version, struct_bytes, context, vocabulary, max_chunk;
    uint64_t model;
    size_t max_owned_bytes;
    lie_qwen_ngram_options ngram;
    lie_row_reader *reader;
    lie_row_stage *stage;
} lie_qwen_preparation_options;
typedef struct {
    uint32_t tickets, io_outstanding;
    size_t owned_bytes, peak_owned_bytes, staged_bytes, peak_staged_bytes;
    uint64_t submitted, bound, consumed, discarded, io_failures;
    uint64_t prepared_bytes, consumed_bytes, discarded_bytes;
    /* Submit to first observation of actual completion, summed per request;
     * includes dispatch delay. It is NOT the core phase union or GPU time. */
    uint64_t observed_wait_ns;
    uint64_t reader_active_ns, owner_resume_ns, timed_reads;
    bool timing_valid;
    uint64_t reader_owned_bytes, reader_output_bytes, read_calls, read_bytes, cache_hits;
} lie_qwen_preparation_info;
void lie_qwen_preparation_options_init(lie_qwen_preparation_options *);
/* All methods are single-owner, bounded/nonblocking except final destroy.
 * Reader/stage are borrowed, must describe the same table, and outlive this
 * owner. No model forward, GPU use or live n-gram history mutation occurs. */
lie_status lie_qwen_preparation_create(const lie_qwen_preparation_options *,
                                      lie_qwen_preparation **, lie_error *);
lie_status lie_qwen_preparation_sequence_open(lie_qwen_preparation *,
                                              lie_qwen_preparation_sequence *, lie_error *);
/* Invalidate before restore/reset or any other mutation outside a selected
 * prefill. Detaches all token/history copies immediately; issued row I/O
 * remains owned by the staging pool. restore also advances generation. */
lie_status lie_qwen_preparation_invalidate(lie_qwen_preparation *,
                                           lie_qwen_preparation_sequence *, bool restore,
                                           lie_error *);
lie_status lie_qwen_preparation_sequence_close(lie_qwen_preparation *,
                                               lie_qwen_preparation_sequence *, lie_error *);
/* tokens is exactly the next chunk, not the full prefix. The executor's
 * existing prefix policy must first validate the complete physical prefix. */
lie_status lie_qwen_preparation_submit(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t count, uint64_t *, lie_error *);
/* One optional next chunk, using the parent's expected tail/revision.
 * prefix is the FULL physical prefix through the next chunk. Validate its
 * historical prefix in the executor first; this checks the parent's exact IDs.
 * No public ticket until submit promotes the exact frontier/history/IDs after
 * parent confirmation and release. Mutation/close/nonconsumed parent release
 * invalidates the hint; pending reads retain independently owned storage.
 * RESOURCE_LIMIT declines the hint; an accepted hint's I/O errors propagate. */
lie_status lie_qwen_preparation_lookahead(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint64_t parent,
    const int32_t *prefix, size_t count, lie_error *);
lie_status lie_qwen_preparation_ready(lie_qwen_preparation *, uint64_t, bool *, lie_error *);
/* Select returns only copied keys/tickets. Exactly one selected numerical
 * consumer at a time. match checks exact physical IDs too, not only row hashes. */
lie_status lie_qwen_preparation_select(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t begin, const int32_t *history,
    size_t history_count, uint64_t, lie_row_stage_key *, lie_row_ticket *, lie_error *);
/* Internal-input continuation only: selects without imposing an I/O barrier.
 * The consumer must use the deferred stage-copy contract and wait at its first
 * data dependency. Neither selection nor lookahead commits the live history. */
lie_status lie_qwen_preparation_select_async(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t begin, const int32_t *history,
    size_t history_count, uint64_t, lie_row_stage_key *, lie_row_ticket *, lie_error *);
/* The borrowed numerical row table is bound only after select succeeds.
 * Its host binding identity lives here, not in the adapter. Mark after the
 * numerical BindPrepared call, then unbind the numerical table before clear.
 * sequence == 0 queries the bound ticket regardless of its sequence. */
lie_status lie_qwen_preparation_mark_bound(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint64_t ticket, lie_error *);
uint64_t lie_qwen_preparation_bound_ticket(const lie_qwen_preparation *, uint64_t sequence);
bool lie_qwen_preparation_clear_bound(lie_qwen_preparation *, uint64_t ticket);
bool lie_qwen_preparation_has_lookahead(const lie_qwen_preparation *,
                                       const lie_qwen_preparation_sequence *);
lie_status lie_qwen_preparation_match(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *, size_t count, lie_error *);
/* Confirm after synchronous forward: check actual frontier/history before
 * advancing revision. The row consumer must have claimed and released its
 * stage ticket. The logical ticket lives until release. */
lie_status lie_qwen_preparation_confirm(lie_qwen_preparation *,
    lie_qwen_preparation_sequence *, uint32_t end, const int32_t *history,
    size_t history_count, lie_error *);
lie_status lie_qwen_preparation_release(lie_qwen_preparation *, uint64_t, lie_error *);
/* Drains notification BEFORE polling every retained ticket and discarded I/O.
 * Reports outstanding storage even on failure; remains callable to retire it. */
lie_status lie_qwen_preparation_progress(lie_qwen_preparation *, uint32_t *, lie_error *);
lie_status lie_qwen_preparation_describe(lie_qwen_preparation *, lie_qwen_preparation_info *);
/* Releases logical tickets; caller drains outstanding stage reads separately
 * before model close (or destroys the borrowed stage, which joins its I/O). */
void lie_qwen_preparation_destroy(lie_qwen_preparation *);
#ifdef __cplusplus
}
#endif
#endif
