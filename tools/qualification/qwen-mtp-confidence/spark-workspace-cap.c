/* SPDX-License-Identifier: MIT */
/* Private linker probe. Restrict the admitted transient workspace only.
 * Never allocate filler, increase the owner's budget or change the device. */
#include "lie/cuda_qwen4exp_runtime.h"
#include "cuda_qwen4exp_decode_plan.h"
#include <inttypes.h>
#include <stdio.h>

lie_status __real_lie_cuda_qwen4exp_runtime_create(
    const lie_qwen4exp_gguf *, lie_cuda_qwen4exp_weights *,
    lie_qwen4exp_ple_table *, lie_io *, lie_cuda_memory *,
    const lie_cuda_qwen4exp_runtime_options *,
    lie_cuda_qwen4exp_runtime **, lie_error *);

lie_status __wrap_lie_cuda_qwen4exp_runtime_create(
    const lie_qwen4exp_gguf *model, lie_cuda_qwen4exp_weights *weights,
    lie_qwen4exp_ple_table *table, lie_io *io, lie_cuda_memory *memory,
    const lie_cuda_qwen4exp_runtime_options *options,
    lie_cuda_qwen4exp_runtime **runtime, lie_error *error) {
    const uint64_t cap = UINT64_C(750000000);
    if (!model || !options || options->state_slots != 8 || options->context_capacity != 262144 ||
        options->kv_bits != 8 || options->max_rows != 2048) return LIE_INVALID;
    const lie_qwen4exp_config *cfg = lie_qwen4exp_gguf_config(model);
    if (!cfg) return LIE_INVALID;
    lie_qwen4exp_decode_plan cohort;
    lie_status status = lie_qwen4exp_plan_decode_cohort(options->state_slots,
        cfg->recurrent_layers, cfg->full_attention_layers, options->metadata_budget_bytes,
        &cohort, error);
    if (status != LIE_OK) return status;
    lie_cuda_qwen4exp_runtime_options bounded = *options;
    if (cohort.device_bytes >= options->workspace_device_budget_bytes ||
        options->workspace_device_budget_bytes - cohort.device_bytes <= cap)
        return LIE_RESOURCE_LIMIT;
    bounded.workspace_device_budget_bytes = cohort.device_bytes + cap;
    fprintf(stderr, "G01_BUDGET %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
            options->workspace_device_budget_bytes, cohort.device_bytes, cap);
    return __real_lie_cuda_qwen4exp_runtime_create(model, weights, table, io, memory,
                                                   &bounded, runtime, error);
}
