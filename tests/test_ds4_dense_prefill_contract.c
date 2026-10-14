/* SPDX-License-Identifier: MIT */
/* CPU fixture: ownership/extent admission only; no CPU model arithmetic. */
#include "lie/cuda_ds4_dense_prefill.h"
#include <assert.h>
#include <limits.h>
#include <string.h>

static lie_cuda_ds4_dense_args descriptor(uint32_t type,uint32_t precision) {
    lie_cuda_ds4_dense_sizes z;
    assert(lie_cuda_ds4_dense_plan(2048,16384,2560,type,precision,&z,NULL)==LIE_OK);
    return (lie_cuda_ds4_dense_args){.abi_version=LIE_CUDA_DS4_DENSE_ABI,
        .struct_bytes=sizeof(lie_cuda_ds4_dense_args),.m=2048,.n=16384,.k=2560,
        .input_stride=2560,.weight_type=type,.precision=precision,.output_f32=1,
        .stream=(void *)(uintptr_t)1,.handle=(void *)(uintptr_t)2,
        .x={(void *)(uintptr_t)UINT64_C(0x100000000),z.x_bytes},
        .weights={(void *)(uintptr_t)UINT64_C(0x200000000),z.weight_bytes},
        .output={(void *)(uintptr_t)UINT64_C(0x300000000),z.output_bytes},
        .scratch={(void *)(uintptr_t)UINT64_C(0x400000000),z.scratch_bytes}};
}
int main(void) {
    lie_cuda_ds4_dense_sizes z,unchanged;
    const uint32_t types[]={LIE_GGUF_F16,LIE_GGUF_Q8_0,LIE_GGUF_F32,LIE_GGUF_BF16,LIE_GGUF_Q4_0};
    for(size_t i=0;i<sizeof(types)/sizeof(types[0]);++i)for(uint32_t precision=0;precision<2;++precision) {
        lie_cuda_ds4_dense_args a=descriptor(types[i],precision);
        assert(lie_cuda_ds4_dense_validate(&a,&z,NULL)==LIE_OK);
        if(types[i]==LIE_GGUF_Q4_0) {
            assert(z.kind==LIE_DS4_DENSE_F32_PRODUCT);
            assert(z.weight_bytes==(uint64_t)16384*(2560/32)*18);
        }
        assert(z.scratch_bytes>=z.result+(uint64_t)2048*16384*4);
        assert(z.x_hi>=LIE_CUDA_DS4_BLAS_WORKSPACE_BYTES&&z.result%256u==0u);
        if(z.kind==LIE_DS4_DENSE_Q8_COMPONENTS) {
            assert(z.weight_tile<16384u&&z.weight_tile%64u==0u);
            assert((uint64_t)z.weight_tile*2560u*4u<=32u*1048576u);
        }
        if(z.kind==LIE_DS4_DENSE_F32_PRODUCT)
            assert((uint64_t)z.weight_tile*2560u*4u<=64u*1048576u);
        a.input_stride+=32u;
        assert(lie_cuda_ds4_dense_validate(&a,&z,NULL)==LIE_INVALID);
        a.x.bytes+=(uint64_t)(a.m-1u)*32u*2u;
        assert(lie_cuda_ds4_dense_validate(&a,&z,NULL)==LIE_OK);
        unchanged=z;a.scratch.bytes--;
        lie_error error={0};
        assert(lie_cuda_ds4_dense_validate(&a,&z,&error)==LIE_INVALID);
        assert(strstr(error.message,"scratch loan invalid: m=2048 n=16384 k=2560"));
        assert(strstr(error.message,"have=")&&strstr(error.message,"need="));
        assert(memcmp(&z,&unchanged,sizeof(z))==0);a.scratch.bytes++;
        a.guard=(lie_cuda_span){(void *)(uintptr_t)UINT64_C(0x500000000),4};
        assert(lie_cuda_ds4_dense_validate(&a,&z,NULL)==LIE_OK);
        a.guard.data=a.output.data;
        assert(lie_cuda_ds4_dense_validate(&a,&z,NULL)==LIE_INVALID);
        a.guard=(lie_cuda_span){0};a.scratch.data=a.weights.data;
        assert(lie_cuda_ds4_dense_validate(&a,&z,NULL)==LIE_INVALID);
    }
    memset(&z,0xa5,sizeof(z));unchanged=z;
    assert(lie_cuda_ds4_dense_plan(31,64,256,LIE_GGUF_F16,0,&z,NULL)==LIE_INVALID);
    assert(lie_cuda_ds4_dense_plan(32,64,255,LIE_GGUF_Q8_0,0,&z,NULL)==LIE_INVALID);
    assert(lie_cuda_ds4_dense_plan(32,64,255,LIE_GGUF_Q4_0,0,&z,NULL)==LIE_INVALID);
    assert(lie_cuda_ds4_dense_plan(32,64,256,LIE_GGUF_Q2_K,0,&z,NULL)==LIE_INVALID);
    assert(lie_cuda_ds4_dense_plan(INT_MAX,INT_MAX,INT_MAX,LIE_GGUF_F32,0,&z,NULL)==LIE_RESOURCE_LIMIT);
    assert(memcmp(&z,&unchanged,sizeof(z))==0);
    lie_cuda_ds4_dense_args a=descriptor(LIE_GGUF_Q8_0,0);
    a.scratch.data=(void *)(UINTPTR_MAX&~(uintptr_t)255);
    assert(lie_cuda_ds4_dense_validate(&a,&z,NULL)==LIE_INVALID);
    a=descriptor(LIE_GGUF_Q8_0,0);a.handle=NULL;
    assert(lie_cuda_ds4_dense_validate(&a,&z,NULL)==LIE_INVALID);
    return 0;
}
