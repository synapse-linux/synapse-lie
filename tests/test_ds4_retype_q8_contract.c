/* SPDX-License-Identifier: MIT */
#include "lie/cuda_ds4_retype_q8.h"
#include <assert.h>
#include <stdint.h>
int main(void) {
    lie_cuda_ds4_retype_q8_args a={.abi_version=LIE_CUDA_DS4_RETYPE_Q8_ABI,
        .struct_bytes=sizeof(a),.rows=320,.columns=10240,.stream=(void *)1,
        .f16={(void *)(uintptr_t)0x10000000,6553600},
        .q8={(void *)(uintptr_t)0x20000000,3481600},
        .fault={(void *)(uintptr_t)0x30000000,4}};
    lie_cuda_ds4_retype_q8_sizes z;
    assert(lie_cuda_ds4_retype_q8_validate(&a,&z,0)==LIE_OK);
    assert(z.source_bytes==6553600&&z.output_bytes==3481600&&z.blocks==102400);
    const lie_cuda_ds4_retype_q8_args saved=a;
    a.columns=31;assert(lie_cuda_ds4_retype_q8_plan(&a,&z,0)==LIE_INVALID);
    a=saved;a.rows=UINT32_MAX;a.columns=UINT32_MAX-31u;
    assert(lie_cuda_ds4_retype_q8_plan(&a,&z,0)==LIE_INVALID);
    a=saved;a.q8.bytes--;assert(lie_cuda_ds4_retype_q8_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.q8.data=a.f16.data;assert(lie_cuda_ds4_retype_q8_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.fault.data=(char *)a.q8.data+32;
    assert(lie_cuda_ds4_retype_q8_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.f16.data=(void *)(UINTPTR_MAX-1u);
    assert(lie_cuda_ds4_retype_q8_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.q8.data=(void *)(uintptr_t)0x20000001;
    assert(lie_cuda_ds4_retype_q8_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.stream=0;assert(lie_cuda_ds4_retype_q8_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.abi_version++;assert(lie_cuda_ds4_retype_q8_plan(&a,&z,0)==LIE_INVALID);
    assert(lie_cuda_ds4_retype_q8_validate(0,&z,0)==LIE_INVALID);
    assert(lie_cuda_ds4_retype_q8_validate(&saved,0,0)==LIE_INVALID);
    return 0;
}
