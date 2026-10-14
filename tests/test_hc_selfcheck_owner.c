/* SPDX-License-Identifier: MIT */
/* Private RNG/draw/compare/retirement ownership only: NO CPU model forward. */
#include "../src/cuda_hc_selfcheck_internal.h"
#include "lie/cuda_hc_check_rng.h"
#include "lie/cuda_hc_prefill.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned calls,fail_at,draws,rows,compares,drain_failure,mismatch_bits;
static uint64_t offset;
static uint32_t *dma_destination;
static void *scratch;
static uint64_t scratch_bytes;
static const unsigned kinds[]={LIE_HC_CHECK_WORDS,LIE_HC_CHECK_SCALE_BF16,LIE_HC_CHECK_BIAS_BF16,
    LIE_HC_CHECK_NORMAL_BF16,LIE_HC_CHECK_NORMAL_BF16,LIE_HC_CHECK_NORMAL_BF16,LIE_HC_CHECK_NORMAL_BF16};
static const uint64_t counts[]={409600,102400,102400,5440,174080,10240,327680};
static int fault(void) { return ++calls==fail_at; }
static void reset(void) { calls=fail_at=draws=rows=compares=drain_failure=mismatch_bits=0;offset=0;dma_destination=NULL; }
static void borrowed(lie_cuda_span a,uint64_t bytes) {
    uintptr_t p=(uintptr_t)a.data,b=(uintptr_t)scratch;
    assert(p>=b && bytes<=a.bytes && p-b<=scratch_bytes && bytes<=scratch_bytes-(p-b));
}
const char *cudaGetErrorString(cudaError_t c) { (void)c;return "Injected private HC qualification failure"; }
cudaError_t cudaMemsetAsync(void *p,int value,size_t n,cudaStream_t stream) {
    assert(stream==(void*)1 && n==4 && !value);borrowed((lie_cuda_span){p,n},n);
    if(fault())return cudaErrorUnknown;
    memset(p,value,n);return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void *out,const void *in,size_t n,int kind,cudaStream_t stream) {
    assert(stream==(void*)1 && n==4 && kind==cudaMemcpyDeviceToHost);borrowed((lie_cuda_span){(void*)in,n},n);
    if(fault())return cudaErrorUnknown;
    dma_destination=out;memcpy(out,in,n);return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) { assert(stream==(void*)1);return fault() || drain_failure?cudaErrorUnknown:cudaSuccess; }
lie_status lie_cuda_hc_check_rng_enqueue(const lie_cuda_hc_check_rng_args *a,lie_error *e) {
    assert(draws<7 && a->seed==2639 && a->offset==offset && a->kind==kinds[draws] && a->count==counts[draws]);
    lie_cuda_hc_check_rng_plan p;assert(lie_cuda_hc_check_rng_validate(a,&p,e)==LIE_OK);borrowed(a->output,p.output_bytes);
    if(fault())return LIE_BACKEND_FAILED;
    offset=p.next_offset;++draws;return LIE_OK;
}
lie_status lie_cuda_hc_check_pack_enqueue(const lie_cuda_hc_check_pack_args *a,lie_error *e) {
    assert(draws==3 && lie_cuda_hc_check_pack_validate(a,e)==LIE_OK);
    for(unsigned i=0;i<9;++i)borrowed(a->buffers[i],i%3?204800:1638400);
    return fault()?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_qmm_sizes p;assert(lie_cuda_qmm_validate(a,&p,e)==LIE_OK && lie_cuda_qmm_guard_validate(a,guard,e)==LIE_OK);
    assert((a->m==17 && draws==5) || (a->m==32 && draws==7));assert(a->mode==1 && a->n==10240 && a->k==320);
    borrowed(a->output,p.output_bytes);rows=a->m;return fault()?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_hc_mix_guard(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    (void)e;assert(a->rows==rows && a->dims==2560 && a->streams==4 && a->prefill==1);
    borrowed(guard,4);borrowed(a->buffers[LIE_HC_UP],(uint64_t)rows*10240*2);
    borrowed(a->buffers[LIE_HC_NORMED],(uint64_t)rows*10240*2);
    borrowed(a->buffers[LIE_HC_MIXED],(uint64_t)rows*2560*2);borrowed(a->buffers[LIE_HC_MIX_SUMS],(uint64_t)rows*80*4);
    return fault()?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_hc_prefill_upmix_guard_enqueue(const lie_cuda_hc_prefill_upmix_args *a,lie_cuda_span guard,lie_error *e) {
    assert(lie_cuda_hc_prefill_upmix_validate(a,guard,e)==LIE_OK && a->rows==rows && a->store_up==(compares%2==0));
    assert(a->store_up || (!a->buffers[LIE_HC_PREFILL_UP].data && !a->buffers[LIE_HC_PREFILL_UP].bytes));
    return fault()?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_hc_compare_bytes(const lie_cuda_span expected[3],const lie_cuda_span actual[3],const uint64_t n[3],lie_cuda_span flag,void *stream,lie_error *e) {
    (void)e;assert(stream==(void*)1 && n[0]==(compares%2?0:(uint64_t)rows*10240*2) && n[1]==(uint64_t)rows*2560*2 && n[2]==(uint64_t)rows*80*4);
    for(unsigned i=0;i<3;++i)if(n[i]) { borrowed(expected[i],n[i]);borrowed(actual[i],n[i]);assert(expected[i].data!=actual[i].data); }
    borrowed(flag,4);if(fault())return LIE_BACKEND_FAILED;
    *(uint32_t*)flag.data|=mismatch_bits;++compares;return LIE_OK;
}
static lie_error error;
static lie_cuda_hc_upmix_qualification qualify(int device,lie_status expected) {
    lie_cuda_hc_upmix_qualification q={0};
    assert(lie_cuda_hc_upmix_prepare(device,12,1,48,1536,(void*)1,(lie_cuda_span){scratch,scratch_bytes},&q,&error)==expected);return q;
}
static void *first_caller(void *unused) {
    (void)unused;lie_cuda_hc_upmix_qualification q=qualify(1000,LIE_OK);assert(q.passed && q.checked && !q.mismatch && !q.backend_failed);return (void*)(uintptr_t)q.cached;
}
int main(void) {
    scratch_bytes=lie_cuda_hc_upmix_scratch_bytes();assert(scratch_bytes>8*1024*1024 && scratch_bytes<9*1024*1024);
    scratch=malloc((size_t)scratch_bytes);assert(scratch && !((uintptr_t)scratch%16));
    lie_cuda_hc_upmix_qualification q={9,8,7,6,5},saved=q;
    assert(lie_cuda_hc_upmix_prepare(0,12,1,48,1536,NULL,(lie_cuda_span){scratch,scratch_bytes},&q,&error)==LIE_INVALID && !memcmp(&q,&saved,sizeof(q)));
    assert(lie_cuda_hc_upmix_prepare(0,12,1,48,1536,(void*)1,(lie_cuda_span){scratch,scratch_bytes-1},&q,&error)==LIE_INVALID && !calls);
    assert(lie_cuda_hc_upmix_prepare(0,12,1,0,1536,(void*)1,(lie_cuda_span){scratch,scratch_bytes},&q,&error)==LIE_INVALID && !calls);
    assert(lie_cuda_hc_upmix_prepare(90,12,0,0,0,NULL,(lie_cuda_span){0},&q,&error)==LIE_OK && !q.passed && !q.checked && !q.cached && !calls);
    q=qualify(0,LIE_OK);assert(q.passed && q.checked && !q.cached && !q.mismatch && !q.backend_failed && draws==7 && compares==4);
    unsigned total=calls;q=qualify(0,LIE_OK);assert(q.passed && q.cached && calls==total);
    /* Every possible enqueue/copy/sync fault is cached as a released fallback.
     * A successful second drain permits retirement; no random-state retry. */
    for(unsigned failure=1;failure<=total;++failure) {
        reset();fail_at=failure;q=qualify((int)failure,LIE_OK);
        assert(!q.passed && q.checked && !q.cached && q.backend_failed && !q.mismatch);
        unsigned before=calls;q=qualify((int)failure,LIE_OK);assert(q.cached && !q.passed && calls==before);
    }
    reset();mismatch_bits=6;q=qualify(500,LIE_OK);assert(q.checked && !q.passed && q.mismatch==6 && !q.backend_failed && compares==1 && draws==5);
    reset();fail_at=1;drain_failure=1;q=qualify(501,LIE_BACKEND_FAILED);assert(q.checked && !q.passed && q.backend_failed);
    unsigned before=calls;q=qualify(501,LIE_BACKEND_FAILED);assert(q.cached && !q.passed && calls==before);
    /* Delayed DMA after a failed drain cannot mutate the published decision.
     * Its separately retained private destination remains valid. */
    reset();drain_failure=1;q=qualify(502,LIE_BACKEND_FAILED);assert(dma_destination && !q.mismatch);
    *dma_destination=7;before=calls;q=qualify(502,LIE_BACKEND_FAILED);
    assert(q.cached && !q.mismatch && calls==before);
    /* Simultaneous first callers share exactly one preparation. */
    reset();pthread_t threads[4];
    for(unsigned i=0;i<4;++i)assert(!pthread_create(&threads[i],NULL,first_caller,NULL));
    unsigned cached=0;for(unsigned i=0;i<4;++i) { void *out;assert(!pthread_join(threads[i],&out));cached+=(unsigned)(uintptr_t)out; }
    assert(cached==3 && calls==total && draws==7 && compares==4);
    free(scratch);
    printf("Private HC preparation: %u fault boundaries, mismatch, failed drain and concurrent per-device cache: PASS (CPU STUB ONLY)\n",total);return 0;
}
