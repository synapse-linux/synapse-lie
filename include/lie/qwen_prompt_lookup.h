/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_PROMPT_LOOKUP_H
#define LIE_QWEN_PROMPT_LOOKUP_H
#include "lie/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_LOOKUP_NO_STATE UINT32_MAX
#define LIE_QWEN_LOOKUP_MIN_MATCH 12u
#define LIE_QWEN_LOOKUP_SAMPLED_MIN_MATCH 24u
#define LIE_QWEN_LOOKUP_MAX_MATCH 64u
#define LIE_QWEN_LOOKUP_MAX_CANDIDATES 16u
#define LIE_QWEN_LOOKUP_MAX_TOKENS 1048576u
typedef struct lie_qwen_prompt_lookup lie_qwen_prompt_lookup;
/* Runtime state which cannot be reconstructed from committed tokens. The index
 * is rebuilt after restore. Container/wire encoding belongs to the snapshot
 * owner; this pair is not an independently published checkpoint format. */
typedef struct { uint32_t resume, request_start; } lie_qwen_prompt_lookup_state;
typedef struct { uint32_t start, length; } lie_qwen_prompt_lookup_match;
/* One bounded allocation, admitted before publication. No allocation, RNG,
 * GPU work or retained caller pointers in Extend/Find/reset/restore. Every
 * method is serialized by its session owner. Budget charges the full index
 * reservation for the context, independently of current token count. */
bool lie_qwen_prompt_lookup_plan(uint32_t capacity, size_t *bytes);
lie_status lie_qwen_prompt_lookup_open(uint32_t capacity, size_t budget,
    lie_qwen_prompt_lookup **out, lie_error *);
void lie_qwen_prompt_lookup_close(lie_qwen_prompt_lookup **);
size_t lie_qwen_prompt_lookup_owned_bytes(const lie_qwen_prompt_lookup *);
uint32_t lie_qwen_prompt_lookup_capacity(const lie_qwen_prompt_lookup *);
uint32_t lie_qwen_prompt_lookup_indexed(const lie_qwen_prompt_lookup *);
void lie_qwen_prompt_lookup_clear(lie_qwen_prompt_lookup *);
void lie_qwen_prompt_lookup_begin_request(lie_qwen_prompt_lookup *);
/* First step publishes the request boundary and returns eligible=false. */
lie_status lie_qwen_prompt_lookup_step(lie_qwen_prompt_lookup *, uint32_t position,
    bool *eligible, lie_error *);
bool lie_qwen_prompt_lookup_state_valid(lie_qwen_prompt_lookup_state, uint32_t tokens);
lie_status lie_qwen_prompt_lookup_save(const lie_qwen_prompt_lookup *,
    lie_qwen_prompt_lookup_state *, lie_error *);
/* Invalid state/history leaves the owner unchanged. Clear/restore retain the
 * allocation. Restore does not infer or reset the request boundary. */
lie_status lie_qwen_prompt_lookup_restore(lie_qwen_prompt_lookup *,
    lie_qwen_prompt_lookup_state, uint32_t tokens, lie_error *);
/* The caller already checked source membership and target acceptance. This
 * method bounds arithmetic to capacity; it does not read or verify tokens. */
lie_status lie_qwen_prompt_lookup_observe(lie_qwen_prompt_lookup *, uint32_t start,
    uint32_t proposed, uint32_t accepted, lie_error *);
/* Committed IDs extend the previously indexed history. A shorter history or
 * changed last indexed token rebuilds the index, preserving request_start.
 * Sampled mode indexes at most the request's initial context. Valid IDs fit
 * 21 bits; non-token/sentinel input must use a qualified caller fallback.
 * Only newly indexed IDs are validated, preserving incremental scan cost.
 * Previously indexed history must remain unchanged unless the caller clears
 * the owner. Invalid new spans/IDs leave the owner unchanged. */
lie_status lie_qwen_prompt_lookup_extend(lie_qwen_prompt_lookup *,
    const int32_t *committed, size_t count, bool prompt_only, lie_error *);
/* Query is committed + uncommitted tail. Returns a source position and match
 * length, not accepted tokens. The caller must bound copies by indexed(),
 * preserve stop/tail rules and verify every proposal with the target model.
 * No source may be an uncommitted draft. Query validation examines only its
 * at-most64-token suffix. Invalid consumed input leaves out unchanged. */
lie_status lie_qwen_prompt_lookup_find(const lie_qwen_prompt_lookup *,
    const int32_t *committed, size_t count, const int32_t *tail, size_t tail_count,
    uint32_t minimum_match, lie_qwen_prompt_lookup_match *out, lie_error *);
/* Borrowed model fact; never a forward, target verification or RNG draw.
 * The binding must not throw across C. A failure leaves the plan unchanged. */
typedef lie_status (*lie_qwen_prompt_lookup_stop)(void *, int32_t, bool *, lie_error *);
typedef struct {
    uint32_t source_start, copied, width;
    bool includes_stop;
} lie_qwen_prompt_copy_plan;
/* Port of Gufo AppendLookup's host selection, before pending-chain mutation.
 * cap==0 is the first-step refusal. Copies trail existing neural proposals;
 * sampled requests use the24-token match gate. Check minimum_copies BEFORE
 * truncating at EOS, as upstream does. Positive plans refer only to indexed
 * committed history, include the first stop token, and never exceed8 rows.
 * The caller appends copied IDs (point-mass proposals when sampled), then
 * verifies every row using the existing target sampler/correction path. */
lie_status lie_qwen_prompt_lookup_copy_plan(const lie_qwen_prompt_lookup *,
    const int32_t *committed, size_t count, const int32_t *chain, size_t chain_count,
    uint32_t cap, uint32_t minimum_copies, bool sampled, bool stop_at_eos,
    lie_qwen_prompt_lookup_stop, void *, lie_qwen_prompt_copy_plan *, lie_error *);
typedef struct {
    uint32_t neural_drafted, neural_accepted, copied_accepted;
    uint32_t policy_accepted, policy_proposed;
} lie_qwen_prompt_copy_observation;
/* Copied proposals are the chain's final rows. A rejected copy does not count
 * as a failed neural proposal; stopping does not classify unverified rows as
 * failures. These are counts only: caller publication follows target rollback
 * and normal history/RNG commit. Invalid input leaves output unchanged. */
lie_status lie_qwen_prompt_lookup_observation(uint32_t chain_tokens,
    uint32_t kept_tokens, uint32_t copied, bool stopped,
    lie_qwen_prompt_copy_observation *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
