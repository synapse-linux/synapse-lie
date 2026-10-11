/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_q2_experts.h"
#include <stdio.h>

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}

/* CUDA continuation entry: same validation and math as the public clearing
 * entry, but keep faults from the immediately preceding gate/up projection. */
extern lie_status lie_cuda_qwen4exp_expert_enqueue_sticky(
    const lie_cuda_qwen4exp_expert_args *, lie_error *);

lie_status lie_cuda_qwen4exp_expert_enqueue_view(
    const lie_cuda_qwen4exp_tensor_view *weight,
    const lie_cuda_qwen4exp_expert_args *args, lie_error *e) {
    if (!weight || !args || !weight->encoded.data || weight->rank != 3 ||
        (weight->type != LIE_GGUF_IQ2_XXS && weight->type != LIE_GGUF_Q2_K))
        return invalid(e, "Qwen4Exp expert kernel requires an original IQ2_XXS or Q2_K tensor view");
    if (weight->dimensions[0] != args->physical_k ||
        weight->dimensions[1] != args->output_rows ||
        weight->dimensions[2] != args->experts)
        return invalid(e, "Qwen4Exp expert view dimensions differ from the routed projection");
    if (args->weights.data && args->weights.data != weight->encoded.data)
        return invalid(e, "Qwen4Exp expert byte span differs from its typed tensor view");
    lie_cuda_qwen4exp_expert_args bound = *args;
    bound.weights = weight->encoded;
    bound.weight_type = weight->type;
    return lie_cuda_qwen4exp_expert_enqueue(&bound, e);
}

lie_status lie_cuda_qwen4exp_expert_enqueue_view_sticky(
    const lie_cuda_qwen4exp_tensor_view *weight,
    const lie_cuda_qwen4exp_expert_args *args, lie_error *e) {
    if (!weight || !args || !weight->encoded.data || weight->rank != 3 ||
        (weight->type != LIE_GGUF_IQ2_XXS && weight->type != LIE_GGUF_Q2_K))
        return invalid(e, "Qwen4Exp sticky expert continuation requires an original IQ2_XXS or Q2_K tensor view");
    if (weight->dimensions[0] != args->physical_k ||
        weight->dimensions[1] != args->output_rows ||
        weight->dimensions[2] != args->experts)
        return invalid(e, "Qwen4Exp sticky expert view dimensions differ from the routed projection");
    if (args->weights.data && args->weights.data != weight->encoded.data)
        return invalid(e, "Qwen4Exp sticky expert byte span differs from its typed tensor view");
    lie_cuda_qwen4exp_expert_args bound = *args;
    bound.weights = weight->encoded;
    bound.weight_type = weight->type;
    return lie_cuda_qwen4exp_expert_enqueue_sticky(&bound, e);
}

lie_status lie_cuda_qwen4exp_gate_up_enqueue_views(
    const lie_cuda_qwen4exp_tensor_view *gate,
    const lie_cuda_qwen4exp_tensor_view *up,
    const lie_cuda_qwen4exp_gate_up_args *args, lie_error *e) {
    if (!gate || !up || !args || !gate->encoded.data || !up->encoded.data ||
        gate->rank != 3 || up->rank != 3 ||
        gate->type != LIE_GGUF_IQ2_XXS || up->type != LIE_GGUF_IQ2_XXS ||
        gate->dimensions[0] != args->physical_k ||
        up->dimensions[0] != args->physical_k ||
        gate->dimensions[1] != args->output_rows ||
        up->dimensions[1] != args->output_rows ||
        gate->dimensions[2] != args->experts ||
        up->dimensions[2] != args->experts)
        return invalid(e, "Qwen4Exp fused gate/up requires matching original IQ2_XXS views");
    if ((args->gate_weights.data && args->gate_weights.data != gate->encoded.data) ||
        (args->up_weights.data && args->up_weights.data != up->encoded.data))
        return invalid(e, "Qwen4Exp fused gate/up spans differ from typed tensor views");
    lie_cuda_qwen4exp_gate_up_args bound = *args;
    bound.gate_weights = gate->encoded;
    bound.up_weights = up->encoded;
    return lie_cuda_qwen4exp_gate_up_enqueue(&bound, e);
}
