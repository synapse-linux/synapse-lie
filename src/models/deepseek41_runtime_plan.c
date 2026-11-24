/* SPDX-License-Identifier: MIT */
#include "deepseek41_runtime.h"
#include "lie/sampling.h"
#include <pthread.h>
#include <stdio.h>

#define MIB UINT64_C(1048576)

static lie_status refuse(lie_error *e, lie_status code, const char *message) {
    if (e)
        snprintf(e->message, sizeof(e->message), "%s", message);
    return code;
}

static bool reserve(uint64_t *total, uint64_t bytes) {
    if (bytes > UINT64_MAX - *total)
        return false;
    *total += bytes;
    return true;
}

lie_status lie_deepseek41_runtime_plan_make(const lie_deepseek41_config *config,
    const lie_deepseek41_resident_plan *fixed, uint32_t context, uint32_t chunk,
    lie_deepseek41_runtime_plan *out, lie_error *e) {
    if (!config || !fixed || !out || !context || !chunk)
        return refuse(e, LIE_INVALID, "Invalid DeepSeek V4.1 runtime geometry");

    const uint32_t rows = chunk < context ? chunk : context;
    const uint32_t window_rows = rows < 16u ? rows : 16u;
    const uint32_t routes = window_rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    lie_deepseek41_runtime_plan plan = {0};
    if (!lie_deepseek41_session_layout_make(config, context, rows, 1u, routes, &plan.session))
        return refuse(e, LIE_UNSUPPORTED, "Unsupported DeepSeek V4.1 context or prefill capacity");
    plan.fixed_bytes = lie_deepseek41_resident_plan_sizes(fixed).arena_bytes;
    plan.transfer_bytes = lie_deepseek41_forward_host_bytes(rows, routes);
    plan.blas_workspace_bytes = 256u * MIB;

    lie_row_reader_options_init(&plan.engram);
    plan.engram.readers = 4u;
    plan.engram.requests = 1u;
    plan.engram.max_rows = (size_t)rows * LIE_DEEPSEEK41_ENGRAM_COLUMNS;
    plan.engram.max_output_bytes = plan.engram.max_rows * LIE_DEEPSEEK41_ENGRAM_WIDTH * sizeof(float);

    pthread_attr_t attr;
    if (pthread_attr_init(&attr))
        return refuse(e, LIE_BACKEND_FAILED, "Cannot observe the Engram reader stack limit");
    size_t stack = 0;
    const int rc = pthread_attr_getstacksize(&attr, &stack);
    (void)pthread_attr_destroy(&attr);
    const uint32_t workers = LIE_DEEPSEEK41_ENGRAM_COUNT * plan.engram.readers;
    const uint64_t owned_rows = LIE_DEEPSEEK41_ENGRAM_COUNT * (uint64_t)plan.engram.max_owned_bytes;

    /* The existing core adds its input/flow budget and expert cache staging.
     * Price the sequence with all dense sampling buffers enabled. */
    const uint64_t sequence_bytes = (uint64_t)context * sizeof(int32_t) +
        (uint64_t)LIE_DEEPSEEK41_VOCABULARY * (2u * sizeof(float) + sizeof(uint32_t) + sizeof(uint8_t) +
            sizeof(lie_sampling_penalty) + sizeof(lie_sampling_probability));
    uint64_t bytes = 0;
    if (rc || !stack || stack > UINT64_MAX / workers || !plan.fixed_bytes || !plan.transfer_bytes ||
        !reserve(&bytes, plan.fixed_bytes) || !reserve(&bytes, plan.session.kv_bytes) ||
        !reserve(&bytes, plan.session.scratch_bytes) || !reserve(&bytes, plan.transfer_bytes) ||
        !reserve(&bytes, plan.blas_workspace_bytes) || !reserve(&bytes, LIE_DEEPSEEK41_RESIDENT_TRANSFER_BYTES) ||
        !reserve(&bytes, owned_rows) || !reserve(&bytes, (uint64_t)stack * workers) ||
        !reserve(&bytes, sequence_bytes))
        return refuse(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 runtime budget is not representable");
    plan.reserved_bytes = bytes;
    *out = plan;
    return LIE_OK;
}
