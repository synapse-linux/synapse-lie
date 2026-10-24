/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_IQ2_COMMIT_H
#define LIE_QWEN_IQ2_COMMIT_H
#include "lie/qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Accepted BN128 delivery on the measured gfx1151 ordinary-prefill envelope.
 * Phase/session semantics come from the shared executor; dimensions alone
 * cannot identify ordinary prefill. The override is internal qualification
 * control, not a user-facing optimization option. */
bool lie_qwen_iq2_commit_enabled(bool qualified_default, const char *override);
typedef struct {
    lie_qwen_routed_request routed;
    uint32_t tokens, experts, used;
    bool enabled, qualified_target, ordinary_prefill;
} lie_qwen_iq2_commit_request;
bool lie_qwen_iq2_commit_select(const lie_qwen_iq2_commit_request *);
/* Separately qualified BN64 component; private model admission remains opt-in.
 * Keep the established BN128 entry's refusal of BN64 intact. */
bool lie_qwen_iq2_narrow_commit_select(const lie_qwen_iq2_commit_request *);
/* Inclusive physical frontier after this chunk, including restored prefix.
 * Eligibility only: this structure never establishes measured admission. */
typedef struct {
    uint32_t minimum_tokens, maximum_tokens;
} lie_qwen_iq2_commit_context_scope;
bool lie_qwen_iq2_commit_context_allowed(
    const lie_qwen_iq2_commit_context_scope *, uint32_t prefix_tokens,
    uint32_t chunk_tokens, uint32_t context_capacity);
/* Borrowed original buffers and stream. No allocation/wait/transfer of lifetime.
 * Refusal submits no work and leaves the plan unchanged. Once accepted, an
 * execution failure must never retry a different producer. */
bool lie_qwen_iq2_commit_plan(const lie_qwen_routed_request *,
                             const lie_qwen_routed_bindings *, lie_qwen_routed_plan *);
bool lie_qwen_iq2_narrow_commit_plan(const lie_qwen_routed_request *,
                                    const lie_qwen_routed_bindings *, lie_qwen_routed_plan *);
bool lie_hip_qwen_routed_iq2_direct_commit(const lie_qwen_routed_request *,
                                         const lie_qwen_routed_bindings *, void *stream);
bool lie_hip_qwen_routed_iq2_narrow_commit(const lie_qwen_routed_request *,
                                         const lie_qwen_routed_bindings *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
