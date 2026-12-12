/* SPDX-License-Identifier: MIT */
/* Original F16 synthetic inputs from LIE 7382bac210's HC gate fixture. */
#include "cuda_spark_hc_complete.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ROWS=LIE_SPARK_HC_COMPLETE_ROWS, LOW=320, WIDE=10240, HIDDEN=2560 };
enum { WEIGHTS, X, NORMED, PROJECTED, MIXED, SCRATCH, REF_PROJECTED, REF_MIXED, BUFFER_COUNT };

static uint16_t bf16(float value) {
    uint32_t bits;
    memcpy(&bits,&value,sizeof(bits));
    return (uint16_t)((bits+0x7fffu+((bits>>16u)&1u))>>16u);
}

int main(void) {
    const size_t words[]={
        WIDE*LOW, ROWS*LOW, ROWS*WIDE, ROWS*WIDE, ROWS*HIDDEN, ROWS*642,
        ROWS*WIDE, ROWS*HIDDEN
    };
    lie_cuda_span buffers[BUFFER_COUNT]={0};
    cudaStream_t stream=NULL;
    lie_error error={0};
    unsigned long mismatches[2]={0};
    uint16_t *input=malloc(ROWS*WIDE*2u),*oracle=malloc(ROWS*WIDE*2u);
    int result=1;
#define REQUIRE(test) do { if(!(test)) { fprintf(stderr,"Failed: %s\n",#test); goto cleanup; } } while(0)
#define CUDA(call) do { cudaError_t code=(call); if(code!=cudaSuccess) { \
    fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(code)); goto cleanup; } } while(0)
    REQUIRE(input&&oracle);
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(unsigned i=0;i<BUFFER_COUNT;++i) {
        buffers[i].bytes=words[i]*2u;
        CUDA(cudaMalloc(&buffers[i].data,buffers[i].bytes+32u));
        CUDA(cudaMemsetAsync(buffers[i].data,0xa5,buffers[i].bytes+32u,stream));
    }
    CUDA(cudaStreamSynchronize(stream));
    for(unsigned n=0;n<WIDE;++n)
        for(unsigned k=0;k<LOW;++k)
            input[(size_t)n*LOW+k]=(uint16_t)(0x3400u|((n*79u+k*17u)%1024u)|
                ((n+k)%3u==0u?0x8000u:0u));
    CUDA(cudaMemcpy(buffers[WEIGHTS].data,input,buffers[WEIGHTS].bytes,cudaMemcpyHostToDevice));
    for(size_t i=0;i<words[X];++i)input[i]=bf16((float)((int)(i%9u)-4)*0.125f);
    for(size_t i=3;i<words[X];i+=67u)input[i]=0x3581u;
    CUDA(cudaMemcpy(buffers[X].data,input,buffers[X].bytes,cudaMemcpyHostToDevice));
    for(size_t i=0;i<words[NORMED];++i)input[i]=bf16((float)((int)(i%23u)-11)*0.0625f);
    CUDA(cudaMemcpy(buffers[NORMED].data,input,buffers[NORMED].bytes,cudaMemcpyHostToDevice));
    lie_cuda_qwen4exp_hc_readout_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,.struct_bytes=sizeof(a),
        .rows=ROWS,.mode=LIE_CUDA_QMM_PREFILL,.stream=stream,
        .up={.type=LIE_GGUF_F16,.rank=2u,.dimensions={LOW,WIDE},.encoded=buffers[WEIGHTS]},
        .activations=buffers[X],.normed=buffers[NORMED],.q8_partials=buffers[SCRATCH],
        .up_output=buffers[PROJECTED],.mixed=buffers[MIXED]
    };
    REQUIRE(lie_cuda_hc_complete_eligible(&a));
    --a.rows;
    REQUIRE(!lie_cuda_hc_complete_eligible(&a));
    ++a.rows;
    a.mode=LIE_CUDA_QMM_DECODE;
    REQUIRE(!lie_cuda_hc_complete_eligible(&a));
    a.mode=LIE_CUDA_QMM_PREFILL;
    --a.q8_partials.bytes;
    REQUIRE(!lie_cuda_hc_complete_eligible(&a));
    ++a.q8_partials.bytes;
    REQUIRE(lie_cuda_hc_complete_prepare(&error)==LIE_OK);
    REQUIRE(lie_cuda_hc_complete_enqueue_validated(&a,&error)==LIE_OK);
    a.up_output=buffers[REF_PROJECTED];
    a.mixed=buffers[REF_MIXED];
    REQUIRE(lie_cuda_qwen4exp_hc_ds4_prefill_kernel(&a,&error)==LIE_OK);
    CUDA(cudaStreamSynchronize(stream));
    for(unsigned i=0;i<2u;++i) {
        const unsigned output=i?MIXED:PROJECTED, reference=i?REF_MIXED:REF_PROJECTED;
        CUDA(cudaMemcpy(input,buffers[output].data,buffers[output].bytes,cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(oracle,buffers[reference].data,buffers[reference].bytes,cudaMemcpyDeviceToHost));
        for(size_t j=0;j<words[output];++j)mismatches[i]+=input[j]!=oracle[j];
    }
    printf("{\"projected_words\":%zu,\"mixed_words\":%zu,"
           "\"projected_mismatches\":%lu,\"mixed_mismatches\":%lu}\n",
           words[PROJECTED],words[MIXED],mismatches[0],mismatches[1]);
    for(unsigned i=0;i<BUFFER_COUNT;++i) {
        unsigned char guard[32];
        CUDA(cudaMemcpy(guard,(unsigned char *)buffers[i].data+buffers[i].bytes,
                        sizeof(guard),cudaMemcpyDeviceToHost));
        for(unsigned j=0;j<sizeof(guard);++j)REQUIRE(guard[j]==0xa5u);
    }
    REQUIRE(!mismatches[0]&&!mismatches[1]);
    result=0;
cleanup:
    if(error.message[0])fprintf(stderr,"%s\n",error.message);
    if(stream)cudaStreamSynchronize(stream);
    for(unsigned i=0;i<BUFFER_COUNT;++i)
        if(buffers[i].data)cudaFree(buffers[i].data);
    if(stream)cudaStreamDestroy(stream);
    free(input);
    free(oracle);
    return result;
#undef CUDA
#undef REQUIRE
}
