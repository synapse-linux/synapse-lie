/* SPDX-License-Identifier: MIT */
#include "lie/hip_qwen_iq2_header_reuse_model.h"

bool lie_qwen_iq2_header_reuse_model_submit(
    const lie_qwen_iq2_commit_request *choice,
    const lie_qwen_iq2_prefill_scope *scope,
    const lie_qwen_routed_bindings *binding, bool candidate, void *stream) {
    if (!choice)
        return false;
    if (!lie_qwen_iq2_feature_wide_select(choice, 128) ||
        !lie_qwen_iq2_feature_wide_normal_scope_allowed(scope))
        return lie_hip_qwen_iq2_feature_wide128(&choice->routed, binding, stream);
    lie_qwen_routed_plan plan;
    if (!lie_qwen_iq2_feature_wide_plan(&choice->routed, binding, &plan) ||
        !lie_hip_qwen_iq2_header_reuse_resident())
        return false;
    return candidate
        ? lie_qualify_iq2_feature_header_reuse(&choice->routed, binding, stream)
        : lie_hip_qwen_iq2_feature_wide128(&choice->routed, binding, stream);
}
