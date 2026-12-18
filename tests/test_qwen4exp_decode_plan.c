/* SPDX-License-Identifier: MIT */
#include "cuda_qwen4exp_decode_plan.h"
#include "lie/cuda_qwen4exp_state.h"
#include "lie/qwen4exp_memory_admission.h"
#include <assert.h>

static void check_join(uint32_t slots) {
    lie_error error = {0};
    lie_qwen4exp_decode_plan plan;
    assert(lie_qwen4exp_plan_decode_cohort(slots, 36, 12, SIZE_MAX, &plan, &error) == LIE_OK);
    assert(plan.pending.max_streams == slots && plan.pending.max_rows == slots);
    assert(plan.qsa_host_bytes == plan.qsa.i32_bytes + plan.qsa.i64_bytes +
           slots * (sizeof(uint32_t) + 2 * sizeof(int32_t)));
    assert(plan.device_bytes == plan.gdn.device_bytes + plan.qsa_host_bytes);
    assert(plan.pending.memory_budget_bytes > 0);
    assert(lie_qwen4exp_plan_decode_cohort(slots, 36, 12, plan.gdn.metadata_bytes - 1,
                                          &plan, &error) == LIE_RESOURCE_LIMIT);
    assert(plan.pending.max_rows == slots);

    /* Each active state contributes one row, regardless of prefill chunk size. */
    lie_pending_rows *core = NULL;
    lie_pending_rows_input inputs[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    lie_pending_rows_ticket ticket;
    lie_pending_rows_view view;
    assert(lie_pending_rows_create(&plan.pending, &core, &error) == LIE_OK);
    for (uint32_t slot = 0; slot < slots; ++slot) {
        inputs[slot] = (lie_pending_rows_input){slot + 1u, 1u};
        assert(lie_pending_rows_add(core, slot + 1u, &error) == LIE_OK);
    }
    inputs[0].rows = 2;
    assert(lie_pending_rows_begin(core, inputs, slots, &ticket, &error) == LIE_INVALID);
    inputs[0].rows = 1;
    assert(lie_pending_rows_begin(core, inputs, slots, &ticket, &error) == LIE_OK);
    assert(lie_pending_rows_borrow(core, ticket, &view, &error) == LIE_OK);
    assert(view.rows == slots && view.streams == slots);
    for (uint32_t i = 0; i < slots; ++i)
        assert(view.segments[i].rows == 1 && view.segments[i].base == i);
    assert(lie_pending_rows_cancel(core, ticket, &error) == LIE_OK);
    assert(lie_pending_rows_seal(core, ticket, &error) == LIE_OK);
    assert(lie_pending_rows_complete(core, ticket, LIE_PENDING_SUPPRESSED, &error) == LIE_OK);
    assert(lie_pending_rows_discard(core, ticket, &error) == LIE_OK);
    assert(lie_pending_rows_close(&core, &error) == LIE_OK && !core);
}

int main(void) {
    lie_error error = {0};
    lie_qwen4exp_decode_plan plan;
    assert(lie_qwen4exp_plan_decode_cohort(0, 36, 12, SIZE_MAX, &plan, &error) == LIE_INVALID);
    assert(lie_qwen4exp_plan_decode_cohort(17, 36, 12, SIZE_MAX, &plan, &error) == LIE_INVALID);
    assert(lie_qwen4exp_plan_decode_cohort(8, 35, 12, SIZE_MAX, &plan, &error) == LIE_UNSUPPORTED);
    assert(lie_qwen4exp_plan_decode_cohort(8, 36, 13, SIZE_MAX, &plan, &error) == LIE_UNSUPPORTED);
    assert(lie_qwen4exp_plan_decode_cohort(1, 36, 12, 0, &plan, &error) == LIE_OK);
    assert(!plan.device_bytes && !plan.pending.max_rows && !plan.qsa_host_bytes);
    for (uint32_t slots = 2; slots <= LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS; ++slots)
        check_join(slots);

    assert(lie_qwen4exp_plan_decode_cohort(8, 36, 12, SIZE_MAX, &plan, &error) == LIE_OK);
    lie_pending_rows_options old = plan.pending;
    old.max_rows = 2048;
    old.memory_budget_bytes = SIZE_MAX;
    lie_cuda_gdn_cycle_sizes prior;
    assert(lie_cuda_gdn_cycle_plan(&old, 16, 48, &prior, &error) == LIE_OK);
    assert(plan.gdn.device_bytes * 200 < prior.device_bytes);

    /* A mandatory loan fits once. Optional weight views cannot consume the last byte. */
    lie_qwen4exp_memory_admission a = {.integrated=1, .device_bytes=plan.device_bytes,
        .host_bytes=plan.qsa_host_bytes + plan.gdn.pinned_bytes + plan.gdn.metadata_bytes};
    a.host_budget_bytes = a.host_bytes + 1;
    a.device_budget_bytes = a.device_bytes + a.host_bytes + 1;
    uint64_t selected, total;
    assert(lie_qwen4exp_memory_admission_optional_device(&a, 1, &selected, &total, &error) == LIE_OK);
    assert(!selected && total + 1 == a.device_budget_bytes);
    a.device_bytes += prior.device_bytes - plan.gdn.device_bytes;
    assert(lie_qwen4exp_memory_admission_check(&a, &total, &error) == LIE_RESOURCE_LIMIT);
    return 0;
}
