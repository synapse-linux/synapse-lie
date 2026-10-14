/* SPDX-License-Identifier: MIT */
/* Host admission only: no original model, GPU execution or speed evidence. */
#include "lie/cuda_ds4_q4_decode.h"
#include <assert.h>
#include <stdint.h>
int main(void) {
    lie_cuda_ds4_q4_decode_args a={.abi_version=LIE_CUDA_DS4_Q4_DECODE_ABI,
        .struct_bytes=sizeof(a),.m=8,.n=248320,.k=2560,.input_stride=2564,
        .output_f32=1,.stream=(void *)1,
        .x={(void *)(uintptr_t)0x10000000,41016},
        .weights={(void *)(uintptr_t)0x20000000,357580800},
        .output={(void *)(uintptr_t)0x40000000,7946240},
        .guard={(void *)(uintptr_t)0x50000000,4}};
    lie_cuda_ds4_q4_decode_sizes z={0};
    assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_OK);
    assert(z.weight_bytes==357580800&&z.input_bytes==41016&&z.output_bytes==7946240);
    const lie_cuda_ds4_q4_decode_args saved=a;
    a.x.data=(void *)(uintptr_t)0x10000002;a.input_stride=2563;
    assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_OK);
    a=saved;
    for(unsigned rows=1;rows<=8;++rows){a.m=rows;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_OK);}
    a=saved;a.output_f32=0;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_OK&&z.output_bytes==3973120);
    a=saved;a.m=9;assert(lie_cuda_ds4_q4_decode_plan(&a,&z,0)==LIE_INVALID);
    a=saved;a.k=2559;assert(lie_cuda_ds4_q4_decode_plan(&a,&z,0)==LIE_INVALID);
    a=saved;a.input_stride=1;assert(lie_cuda_ds4_q4_decode_plan(&a,&z,0)==LIE_INVALID);
    a=saved;a.weights.bytes--;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.x.bytes--;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.output.bytes--;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.output.data=a.x.data;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.guard.data=a.weights.data;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.weights.data=(void *)(UINTPTR_MAX-1u);assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.weights.data=(void *)(uintptr_t)0x20000001;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.guard=(lie_cuda_span){0};assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_OK);
    a.guard.bytes=4;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.stream=0;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    a=saved;a.abi_version++;assert(lie_cuda_ds4_q4_decode_validate(&a,&z,0)==LIE_INVALID);
    assert(lie_cuda_ds4_q4_decode_validate(0,&z,0)==LIE_INVALID);
    assert(lie_cuda_ds4_q4_decode_validate(&saved,0,0)==LIE_INVALID);
    return 0;
}
