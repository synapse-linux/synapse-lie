/* SPDX-License-Identifier: MIT */
#include "lie/cuda_sampling.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned checks;
static void cu(cudaError_t r) { if(r!=cudaSuccess)fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(r));assert(r==cudaSuccess); }
static void ok(lie_status r,lie_error *e) { if(r!=LIE_OK)fprintf(stderr,"Sampling: %s\n",e->message);assert(r==LIE_OK); }
static uint16_t bits(float v) { uint32_t x;memcpy(&x,&v,4);return (uint16_t)(x>>16); }
static void run(unsigned vocab,unsigned pattern) {
    uint16_t *row=malloc(vocab*2);assert(row);uint32_t rng=1234567;
    for(unsigned i=0;i<vocab;++i) { rng=rng*1664525u+1013904223u;float v=pattern==1?1.0f:((int)(rng>>16)-32768)/512.0f;row[i]=bits(v); }
    if(pattern==2)for(unsigned i=0;i<vocab;++i)row[i]=0xff80;
    if(pattern==3)row[vocab-1]=0x7fc1;
    if(pattern==4)row[vocab-1]=0x7f80;
    lie_error e={0};lie_cuda_sampling_sizes z;ok(lie_cuda_sampling_plan(vocab,&z,&e),&e);
    cudaStream_t stream;cu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));void *logits=NULL,*scratch=NULL,*output=NULL;
    cu(cudaMalloc(&logits,vocab*2));cu(cudaMalloc(&scratch,z.scratch_bytes));cu(cudaMalloc(&output,8));cu(cudaMemcpy(logits,row,vocab*2,cudaMemcpyHostToDevice));
    const unsigned ks[]={1,20,64,0};const double ts[]={0,1,.001};
    for(unsigned ik=0;ik<4;++ik)for(unsigned it=0;it<3;++it)for(unsigned seed=0;seed<8;++seed) {
        lie_sampling s={(uint64_t)seed*UINT64_C(0xc45e12a7800fabc7),ts[it],seed%3==0?0:seed%3==1?.95:1,ks[ik]};
        uint32_t selected;ok(lie_cuda_sampling_supported(vocab,&s,&selected,&e),&e);if(!selected)continue;
        lie_cuda_sampling_args a={.abi_version=1,.struct_bytes=sizeof(a),.vocab=vocab,.position=UINT64_C(131072)+seed,
            .sampling=s,.stream=stream,.logits={logits,vocab*2},.scratch={scratch,z.scratch_bytes},.output={output,8}};
        ok(lie_cuda_sampling_enqueue(&a,&e),&e);lie_cuda_sampling_result result;cu(cudaMemcpyAsync(&result,output,8,cudaMemcpyDeviceToHost,stream));cu(cudaStreamSynchronize(stream));
        lie_sampler *host=NULL;size_t bytes;ok(lie_sampler_plan(vocab,&s,&bytes,&e),&e);ok(lie_sampler_create(vocab,&s,bytes,&host,&e),&e);
        int32_t expected=-7;lie_status r=lie_sampler_bf16(host,row,vocab,a.position,&expected,&e);lie_sampler_destroy(&host);
        if(r!=LIE_OK)assert(result.status==1 && result.token==-1);
        else if(result.status || result.token!=expected) { fprintf(stderr,"Mismatch vocab=%u pattern=%u k=%u temp=%g seed=%u expected=%d got=%d/%u\n",vocab,pattern,s.top_k,s.temperature,seed,expected,result.token,result.status);assert(0); }
        ++checks;
    }
    cu(cudaFree(output));cu(cudaFree(scratch));cu(cudaFree(logits));cu(cudaStreamDestroy(stream));free(row);
}
int main(void) {
    const unsigned sizes[]={1,64,129,2049,248320};
    for(unsigned i=0;i<5;++i)for(unsigned pattern=0;pattern<5;++pattern)run(sizes[i],pattern);
    printf("CUDA BF16 keyed sampling: %u host-rule token/error comparisons PASS (SYNTHETIC GPU ONLY)\n",checks);return 0;
}
