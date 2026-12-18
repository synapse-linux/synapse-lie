/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_IQ2_COMMIT_H
#define LIE_QWEN_IQ2_COMMIT_H
#include "lie/qwen_routed.h"
#include "lie/kernel_plan.h"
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
/* Separately qualified paired-wave BN64 component. Capability only: a private
 * model comparison still must establish performance admission. Same ordinary
 * prefill/shape contract; native BN128 is selected independently. */
bool lie_qwen_iq2_paired_wave_select(const lie_qwen_iq2_commit_request *);
bool lie_hip_qwen_iq2_paired_wave64(const lie_qwen_routed_request *,
                                  const lie_qwen_routed_bindings *, void *stream);
/* Wider-feature producer with separately qualified token widths. The normal
 * gfx1151 instance uses BN128 for measured ordinary prefill through 8K;
 * alternate widths and other contexts retain independent qualification. */
bool lie_qwen_iq2_feature_wide_select(const lie_qwen_iq2_commit_request *,
                                     uint32_t qualified_tile_rows);
/* Qualified original-byte address entry, reached only through the existing
 * shared feature-wide phase/context selector. No direct phase admission. */
bool lie_hip_qwen_iq2_weight_global32(const lie_qwen_routed_request *,
                                    const lie_qwen_routed_bindings *, void *stream);
/* Borrowed synchronous host-call metadata, never GPU arguments or retained
 * session state. A NULL scope keeps batch/draft callers on their old paths.
 * Prefix includes any restored context; the shared predicate checks overflow. */
typedef struct {
    uint32_t prefix_tokens, chunk_tokens, context_capacity;
    bool ordinary_prefill;
    bool automatic_q4_profile; /* Checked C1 geometry and original Q4 tensor types. */
} lie_qwen_iq2_prefill_scope;
bool lie_qwen_iq2_feature_wide_scope_allowed(const lie_qwen_iq2_prefill_scope *,
                                           bool diagnostic_context_range);
/* Shared qualified normal policy: ordinary 2048-token chunks through 8192.
 * R399 did not confirm normal delivery of the private full-context extension.
 * Shape, target and enablement still pass the independent producer selector.
 * NULL, non-ordinary phases, partial chunks and out-of-range frontiers refuse. */
bool lie_qwen_iq2_feature_wide_normal_scope_allowed(const lie_qwen_iq2_prefill_scope *);
/* Only the two measured complete early chunks may use the Q2 wave maximum. */
bool lie_qwen_q2_pack_wave_max_allowed(const lie_qwen_iq2_prefill_scope *);
/* Private context qualification preserves the admitted early envelope in both
 * arms, so saved early/native-late controls remain reproducible. This override
 * does not define the normal policy or establish performance admission. */
bool lie_qwen_iq2_feature_wide_context_select(const lie_qwen_iq2_prefill_scope *,
                                            bool extend_context);
bool lie_qwen_iq2_feature_wide_plan(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *, lie_qwen_routed_plan *);
bool lie_hip_qwen_iq2_feature_wide64(const lie_qwen_routed_request *,
                                   const lie_qwen_routed_bindings *, void *stream);
bool lie_hip_qwen_iq2_feature_wide128(const lie_qwen_routed_request *,
                                    const lie_qwen_routed_bindings *, void *stream);
/* Inclusive physical frontier after this chunk, including restored prefix.
 * Eligibility only: this structure never establishes measured admission. */
typedef lie_kernel_context_scope lie_qwen_iq2_commit_context_scope;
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
