// SPDX-License-Identifier: MIT
// Reuse the shared C17 exact-shape and borrowed-binding contract. The private
// numerical probe introduces no alternate policy, allocation or retry path.
template<class Enqueue>
bool lie_q2_grid4_entry(const lie_qwen_routed_request *request,
                       const lie_qwen_routed_bindings *bindings,
                       void *stream, Enqueue enqueue) {
    lie_qwen_routed_plan plan{};
    if (!lie_qwen_routed_q2_down_diagnostic_eligible(request) ||
        !lie_qwen_routed_plan_make(request, &plan) ||
        !lie_qwen_routed_bindings_valid(request, bindings))
        return false;
    return enqueue(*request, *bindings, plan, stream);
}
