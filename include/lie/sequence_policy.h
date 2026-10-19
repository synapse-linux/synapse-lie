/* SPDX-License-Identifier: MIT */
#ifndef LIE_SEQUENCE_POLICY_H
#define LIE_SEQUENCE_POLICY_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Model-neutral completed-frontier control. Identity pointers are compared,
 * never dereferenced. The caller pins sequences/model on their device owner.
 * This policy owns no GPU buffers, sampler state or numerical execution. */
typedef struct {
    const void *sequence, *model;
    uint32_t position, context, vocab;
    uint32_t valid, stopped, cancelled;
    int32_t forced_token; /* -1 means no forced next token. */
} lie_sequence_frontier;

typedef struct {
    size_t count, active;
    size_t indices[LIE_DECODE_MAX_ROWS];
    uint32_t limits[LIE_DECODE_MAX_ROWS], maximum[LIE_DECODE_MAX_ROWS];
    lie_sequence_frontier rows[LIE_DECODE_MAX_ROWS];
} lie_sequence_decode_plan;

/* No allocation or mutation. Refusals precede sampler changes/GPU submission.
 * A plan is published atomically only after every row passes; a refused plan
 * is empty. Cancellation is a snapshot: recheck its latch before submission
 * and after completed work. Do not repack/reschedule after a device failure. */
lie_status lie_sequence_plan_decode(const lie_sequence_frontier *,
    const uint32_t *limits, size_t count, uint32_t capacity,
    uint32_t maximum_burst, lie_sequence_decode_plan *, lie_error *);
lie_status lie_sequence_check_prefill(const lie_sequence_frontier *,
    const int32_t *prior, size_t prior_count, const int32_t *prefix,
    size_t count, uint32_t chunk, lie_error *);
/* Confirm the completed append before publishing timing, capture or steering
 * state. Cancellation does not hide a malformed completed frontier. */
lie_status lie_sequence_check_prefill_complete(const lie_sequence_frontier *before,
    const lie_sequence_frontier *after, size_t prefix_count,
    size_t retained_count, lie_error *);

/* Validates completed numerical work before any output becomes publishable.
 * This neither completes a device ticket nor proves asynchronous execution. */
lie_status lie_sequence_check_decode(const lie_sequence_frontier *,
    uint32_t limit, const int32_t *tokens, size_t emitted,
    uint32_t stopped, uint32_t position, lie_error *);

/* The provider lends cumulative speculative counters after a completed
 * target forward. C17 validates monotonicity before the outer owner may
 * publish per-request deltas. Cancellation remains checked by the caller
 * before reading the post-forward counters. */
lie_status lie_sequence_mtp_counter_delta(uint64_t before_drafted,
    uint64_t before_accepted, uint64_t after_drafted,
    uint64_t after_accepted, uint64_t *drafted_delta,
    uint64_t *accepted_delta, lie_error *);

/* Admit the plain-AR live path before reading provider session state. */
lie_status lie_sequence_check_live_admission(bool plain_ar, bool cancelled,
    lie_error *);
/* Verify the provider's physical history before the shared core reuses an
 * idle sequence. The provider supplies borrowed facts; this C17 policy owns
 * the decision, while the caller owns poisoning on a divergent frontier. */
lie_status lie_sequence_check_live(bool valid, size_t position,
    const int32_t *physical, size_t physical_count,
    const int32_t *expected, size_t expected_count, lie_error *);

/* Borrowed host facts for pre-inference configuration. Numerical/sampler
 * mutation stays with the provider after these checks accept the request. */
typedef struct {
    size_t position;
    bool live_configuring, sampling_started, stopped, constrained;
    uint32_t prefill_chunk;
} lie_sequence_setup_state;

/* Model-neutral host sequence transitions used by the Qwen adapter entry
 * points. The provider still owns sampler history, numerical work and
 * stop-token lookup. */
typedef struct {
    bool stopped, sampling_started, live_configuring;
    bool stop_at_eos;
    int32_t forced_token;
    int32_t terminal_token; /* Provider writes the completed stop token here. */
    uint32_t prefill_chunk; /* Zero retains the model reservation. */
    unsigned char prefill_scope[32];
} lie_sequence_control;

void lie_sequence_control_init(lie_sequence_control *);
void lie_sequence_control_begin_live(lie_sequence_control *);
void lie_sequence_control_begin_prefill(lie_sequence_control *);
void lie_sequence_control_begin_sampling(lie_sequence_control *);
void lie_sequence_control_force_token(lie_sequence_control *, int32_t token);
void lie_sequence_control_set_eos(lie_sequence_control *, lie_eos_policy);
void lie_sequence_control_configure_prefill(lie_sequence_control *,
    uint32_t chunk, const unsigned char scope[32]);
uint32_t lie_sequence_control_chunk(const lie_sequence_control *,
    uint32_t model_chunk);
int32_t lie_sequence_control_terminal(const lie_sequence_control *);
/* Apply only after completed-frontier validation and provider steering.
 * Callers keep their existing cancellation and provider-call order. */
void lie_sequence_control_complete_decode(lie_sequence_control *, bool stopped);

/* Prefill input validation precedes the owner check in the existing ABI;
 * mutable state admission follows it. Keep that error precedence. */
lie_status lie_sequence_check_prefill_options(uint32_t chunk,
    uint32_t reserved, const unsigned char semantic_scope[32], lie_error *);
lie_status lie_sequence_check_prefill_setup(const lie_sequence_setup_state *,
    lie_error *);
lie_status lie_sequence_check_eos_setup(lie_eos_policy,
    const lie_sequence_setup_state *, lie_error *);
/* Shared finite/range checks for core request input and the transitional
 * provider ABI. Provider-specific sampling support remains separate. */
bool lie_generation_numeric_valid(const lie_generation_options *);
lie_status lie_sequence_check_generation_setup(const lie_sequence_setup_state *,
    const lie_generation_options *, lie_error *);

/* Keep the provider calls for grammar, stop-token lookup and state copy in
 * the adapter. These checks admit only the surrounding sequence frontiers. */
lie_status lie_sequence_check_constraint_setup(const lie_sequence_setup_state *,
    bool stop_at_eos, lie_error *);
lie_status lie_sequence_check_forced_token_range(int32_t token,
    uint32_t vocabulary, lie_error *);
lie_status lie_sequence_check_forced_token_frontier(
    const lie_sequence_frontier *, bool stop_token, lie_error *);
lie_status lie_sequence_check_source_state(const lie_sequence_setup_state *,
    bool has_source, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
