/* SPDX-License-Identifier: MIT */
/* Exact full-array oracles for the prepared original-Q8 GDN geometries. */
#include "cuda_q8_gdn_prefill.h"
#include "lie/cuda_ds4_dense_prefill.h"
#include <assert.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t bf16(float value) {
    uint32_t bits;
    memcpy(&bits,&value,sizeof(bits));
    return (uint16_t)((bits+0x7fffu+((bits>>16u)&1u))>>16u);
}

static void *device(uint64_t bytes) {
    void *result=NULL;
    assert(cudaMalloc(&result,bytes)==cudaSuccess);
    return result;
}

static void check_shape(uint32_t n,uint32_t k) {
    const uint32_t m=LIE_Q8_GDN_PREFILL_M;
    const uint64_t xb=(uint64_t)m*k*2u,yb=(uint64_t)m*n*2u;
    const uint64_t wb=lie_cuda_q8_gdn_raw_bytes(n,k),ob=lie_cuda_q8_gdn_operand_bytes(n,k);
    const uint64_t sb=LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES;
    unsigned char *weights=calloc(1,wb);
    uint16_t *x=malloc(xb),*y=malloc(yb);
    assert(weights&&x&&y);
    for(uint32_t row=0;row<m;++row)
        for(uint32_t col=0;col<k;++col)
            x[(uint64_t)row*k+col]=bf16((float)((int)((row*17u+col*13u)%31u)-15)*0.25f);
    for(uint32_t row=0;row<n;++row) {
        const uint32_t col=row*73u%k;
        unsigned char *block=weights+((uint64_t)row*(k/32u)+col/32u)*34u;
        const uint16_t scale=0x3800u;
        memcpy(block,&scale,sizeof(scale));
        ((int8_t *)block)[2u+col%32u]=(int8_t)((int)(row%15u)-7);
    }
    cudaStream_t stream=NULL;
    assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    void *dx=device(xb),*dw=device(wb),*dy=device(yb),*operands=device(ob),*scratch=device(sb);
    assert(cudaMemcpyAsync(dx,x,xb,cudaMemcpyHostToDevice,stream)==cudaSuccess);
    assert(cudaMemcpyAsync(dw,weights,wb,cudaMemcpyHostToDevice,stream)==cudaSuccess);
    lie_error error={0};
    assert(lie_cuda_q8_gdn_prefill_prepare((lie_cuda_span){dw,wb-1u},
        (lie_cuda_span){operands,ob},n,k,stream,&error)==LIE_INVALID);
    assert(lie_cuda_q8_gdn_prefill_prepare((lie_cuda_span){dw,wb},
        (lie_cuda_span){operands,ob},n,k,stream,&error)==LIE_OK);
    lie_cuda_q8_0_mm_args args={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(args),
        .m=m,.n=n,.k=k,.input_stride=k,.mode=LIE_CUDA_QMM_PREFILL,.stream=stream,
        .x={dx,xb},.weights={dw,wb},.output={dy,yb}};
    void *handle=NULL;
    assert(lie_cuda_ds4_dense_handle_create(&handle,&error)==LIE_OK);
    lie_cuda_q8_0_mm_args short_args=args;
    --short_args.m;
    assert(lie_cuda_q8_gdn_prefill_enqueue(&short_args,handle,
        (lie_cuda_span){operands,ob},(lie_cuda_span){scratch,sb},&error)==LIE_INVALID);
    assert(lie_cuda_q8_gdn_prefill_enqueue(&args,handle,
        (lie_cuda_span){operands,ob},(lie_cuda_span){scratch,sb},&error)==LIE_OK);
    assert(cudaMemcpyAsync(y,dy,yb,cudaMemcpyDeviceToHost,stream)==cudaSuccess);
    assert(cudaStreamSynchronize(stream)==cudaSuccess);
    for(uint32_t row=0;row<m;++row) {
        for(uint32_t col=0;col<n;++col) {
            const uint32_t input=col*73u%k;
            const int activation=(int)((row*17u+input*13u)%31u)-15;
            const int code=(int)(col%15u)-7;
            const uint16_t expected=bf16((float)(activation*code)*0.125f);
            assert(y[(uint64_t)row*n+col]==expected);
        }
    }
    assert(lie_cuda_ds4_dense_handle_close(&handle,&error)==LIE_OK);
    assert(cudaStreamDestroy(stream)==cudaSuccess);
    assert(cudaFree(scratch)==cudaSuccess);
    assert(cudaFree(operands)==cudaSuccess);
    assert(cudaFree(dy)==cudaSuccess);
    assert(cudaFree(dw)==cudaSuccess);
    assert(cudaFree(dx)==cudaSuccess);
    free(y);
    free(x);
    free(weights);
    printf("prepared original-Q8 GDN prefill N%u/K%u: all %u output entries exact\n",n,k,m*n);
}

int main(void) {
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
    check_shape(LIE_Q8_GDN_PREFILL_N,LIE_Q8_GDN_PREFILL_K);
    check_shape(LIE_Q8_GDN_OUTPUT_N,LIE_Q8_GDN_OUTPUT_K);
    return 0;
}
