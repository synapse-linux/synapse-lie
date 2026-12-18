/* SPDX-License-Identifier: MIT */
#include "cuda_qwen4exp_decode_plan.h"
#include "lie/cuda_qwen4exp_state.h"
#include <stdio.h>

static lie_status fail(lie_error *e, lie_status s, const char *why) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", why);
    return s;
}

lie_status lie_qwen4exp_plan_decode_cohort(uint32_t slots, uint32_t recurrent,
    uint32_t attention, uint64_t metadata_budget, lie_qwen4exp_decode_plan *out, lie_error *e) {
    lie_qwen4exp_decode_plan plan = {0};
    if (!out || !slots || slots > LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS)
        return fail(e, LIE_INVALID, "Invalid Qwen4Exp decode cohort slot count or destination");
    if (slots == 1u) {
        *out = plan;
        return LIE_OK;
    }
    if (recurrent != LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS || !attention || attention > 12u)
        return fail(e, LIE_UNSUPPORTED, "Unsupported Qwen4Exp decode cohort layer geometry");

    /* begin_decode_cohort submits one token for each distinct slot.
     * gdn_bind_states also rejects paired tickets with more than one row.
     * Even with a one-row prefill chunk, all slots must fit together. */
    plan.pending = (lie_pending_rows_options){
        .max_streams=slots, .max_rows=slots, .layers=recurrent};
    size_t core;
    lie_status s = lie_pending_rows_plan(&plan.pending, &core, e);
    if (s != LIE_OK) return s;
    plan.pending.memory_budget_bytes = core;
    s = lie_cuda_gdn_cycle_plan(&plan.pending, 16u, 48u, &plan.gdn, e);
    if (s != LIE_OK) return s;

    if (plan.gdn.metadata_bytes > metadata_budget)
        return fail(e, LIE_RESOURCE_LIMIT, "Qwen4Exp shared GDN owner exceeds metadata budget");

    lie_row_pointer_loan loans[12u*6u] = {{0}};
    lie_row_tables_segment segments[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS] = {{0}};
    for (uint32_t i=0; i<slots; ++i)
        segments[i] = (lie_row_tables_segment){.first=i, .rows=1u,
            .pointers={loans, (uint64_t)attention*6u*sizeof(*loans)}};
    lie_row_tables_args args = {.abi_version=LIE_ROW_TABLES_ABI, .struct_bytes=sizeof(args),
        .streams=slots, .layers=attention, .pointer_fields=6u, .pointer_alignment=16u,
        .segments={segments, (uint64_t)slots*sizeof(*segments)}};
    s = lie_row_tables_layout(&args, &plan.qsa, e);
    if (s != LIE_OK) return s;

    /* Both sides own the two row tables, capacities and joined IDs.
     * The device also owns statuses. Host staging has a second ID plane. */
    const uint64_t arrays = (uint64_t)slots*(2u*sizeof(uint32_t)+sizeof(int32_t));
    if (plan.qsa.i32_bytes > SIZE_MAX-arrays ||
        plan.qsa.i64_bytes > SIZE_MAX-arrays-plan.qsa.i32_bytes)
        return fail(e, LIE_RESOURCE_LIMIT, "Qwen4Exp QSA cohort tables overflow");
    const uint64_t qsa = plan.qsa.i32_bytes + plan.qsa.i64_bytes + arrays;
    if (plan.gdn.device_bytes > UINT64_MAX-qsa)
        return fail(e, LIE_RESOURCE_LIMIT, "Qwen4Exp decode cohort storage overflows");
    plan.device_bytes = plan.gdn.device_bytes + qsa;
    plan.qsa_host_bytes = qsa;
    *out = plan;
    return LIE_OK;
}
