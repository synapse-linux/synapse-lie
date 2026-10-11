/* SPDX-License-Identifier: MIT */
#include "lie/qwen4exp_memory_admission.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    lie_error error={0};
    uint64_t combined=0;
    lie_qwen4exp_memory_admission plan={
        .device_bytes=80,.host_bytes=20,.device_budget_bytes=90,
        .host_budget_bytes=20,.integrated=0};
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_OK);
    assert(combined==100);

    plan.integrated=1;
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_RESOURCE_LIMIT);
    assert(combined==100);
    plan.host_bytes=10;plan.host_budget_bytes=12;
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_OK);
    assert(combined==90);
    plan.device_bytes=81;
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_RESOURCE_LIMIT);
    assert(combined==90);

    plan.device_bytes=80;plan.host_bytes=13;
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_RESOURCE_LIMIT);
    plan.host_bytes=10;plan.device_bytes=91;
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_RESOURCE_LIMIT);

    plan.device_bytes=UINT64_MAX;plan.host_bytes=1;
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_RESOURCE_LIMIT);
    plan.device_bytes=1;plan.host_bytes=1;plan.integrated=2;
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_INVALID);
    plan.integrated=0;plan.device_budget_bytes=0;
    assert(lie_qwen4exp_memory_admission_check(&plan,&combined,&error)==LIE_INVALID);

    puts("Qwen4Exp discrete and shared physical-memory admission PASS");
    return 0;
}
