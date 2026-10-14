/* SPDX-License-Identifier: MIT */
#include "lie/cuda_modelopt_prefill8w.h"
#include <assert.h>
#include <stdint.h>

static void planning_and_validation(void) {
    lie_error error={0};
    lie_cuda_q8_0_stage_fp8_args a={
        .abi_version=1,.struct_bytes=sizeof(a),.n=130,.npad=256,.k=128,
        .stream=(void *)(uintptr_t)1,
        .q8_0={(void *)(uintptr_t)0x100000,17680},
        .fp8={(void *)(uintptr_t)0x200000,32768},
        .group_scale={(void *)(uintptr_t)0x300000,1024}};
    lie_cuda_q8_0_stage_fp8_sizes z;
    assert(lie_cuda_q8_0_stage_fp8_plan(&a,&z,&error)==LIE_OK);
    assert(z.q8_0_bytes==17680&&z.fp8_bytes==32768&&z.group_scale_bytes==1024);
    assert(lie_cuda_q8_0_stage_fp8_validate(&a,&z,&error)==LIE_OK);
    a.k=96;
    assert(lie_cuda_q8_0_stage_fp8_plan(&a,&z,&error)==LIE_INVALID);
    a.k=128;a.npad=192;
    assert(lie_cuda_q8_0_stage_fp8_plan(&a,&z,&error)==LIE_INVALID);
    a.npad=256;a.fp8.data=(void *)(uintptr_t)0x100000;
    assert(lie_cuda_q8_0_stage_fp8_validate(&a,&z,&error)==LIE_INVALID);
}

int main(void) {planning_and_validation();return 0;}
