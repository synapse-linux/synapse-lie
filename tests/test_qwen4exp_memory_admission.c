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

    uint64_t selected=UINT64_MAX;
    plan=(lie_qwen4exp_memory_admission){
        .device_bytes=80,.host_bytes=20,.device_budget_bytes=110,.host_budget_bytes=20};
    assert(lie_qwen4exp_memory_admission_optional_device(&plan,29,&selected,&combined,&error)==LIE_OK);
    assert(selected==29&&combined==129);
    assert(lie_qwen4exp_memory_admission_optional_device(&plan,30,&selected,&combined,&error)==LIE_OK);
    assert(selected==0&&combined==100);
    plan.integrated=1;
    assert(lie_qwen4exp_memory_admission_optional_device(&plan,9,&selected,&combined,&error)==LIE_OK);
    assert(selected==9&&combined==109);
    assert(lie_qwen4exp_memory_admission_optional_device(&plan,10,&selected,&combined,&error)==LIE_OK);
    assert(selected==0&&combined==100);
    assert(lie_qwen4exp_memory_admission_optional_device(&plan,UINT64_MAX,&selected,&combined,&error)==LIE_OK);
    assert(selected==0&&combined==100);
    plan.host_budget_bytes=19;
    selected=42;
    assert(lie_qwen4exp_memory_admission_optional_device(&plan,1,&selected,&combined,&error)==LIE_RESOURCE_LIMIT);
    assert(selected==42&&combined==100);
    plan=(lie_qwen4exp_memory_admission){
        .device_bytes=UINT64_MAX-32,.host_bytes=24,
        .device_budget_bytes=UINT64_MAX,.host_budget_bytes=24};
    assert(lie_qwen4exp_memory_admission_optional_device(&plan,9,&selected,&combined,&error)==LIE_OK);
    assert(selected==0&&combined==UINT64_MAX-8);

    puts("Qwen4Exp discrete and shared physical-memory admission PASS");
    return 0;
}
