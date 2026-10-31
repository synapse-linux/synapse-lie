/* SPDX-License-Identifier: MIT */
#include "lie/hip_qwen_q2_reuse4_model.h"
#include "lie/hip_qwen_routed.h"

bool lie_qwen_q2_reuse4_model_submit(const lie_qwen_routed_request *request,
    const lie_qwen_routed_bindings *binding, uint32_t rows,
    bool ordinary_prefill, bool candidate, void *stream) {
    /* Reuse the existing ordinary-2048-row policy; a shape cannot infer the
     * phase, MTP, vision or concurrent-session semantics of its caller. */
    if (!lie_qwen_routed_live_act_eligible(request, rows, ordinary_prefill))
        return lie_hip_qwen_routed(request, binding, stream);
    if (!lie_qwen_routed_bindings_valid(request, binding))
        return false;
    if (!lie_hip_qwen_q2_reuse4_resident())
        return false;
    return candidate ? lie_qualify_q2_reuse4(request, binding, stream)
                     : lie_hip_qwen_routed(request, binding, stream);
}
