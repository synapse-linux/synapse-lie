/* SPDX-License-Identifier: MIT */
/* Draw/loan/copy/compare/device-decision lifetimes only; NO CPU forward. */
#include "lie/cuda_hc_write_norm.h"
#include "lie/cuda_hc_check_rng.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned calls,fail_at,draws,comparisons,copies,mismatch_bits,drain_failed,mode;
static uint64_t offset;static uint32_t *pending_dma;
static lie_cuda_span scratch;
static int fault(void) { return ++calls==fail_at; }
static void reset(void) { calls=fail_at=draws=comparisons=copies=mismatch_bits=drain_failed=mode=0;offset=0;pending_dma=NULL; }
static void loan(lie_cuda_span s,uint64_t n) {
    uintptr_t p=(uintptr_t)s.data,b=(uintptr_t)scratch.data;
    assert(p>=b && n<=s.bytes && p-b<=scratch.bytes && n<=scratch.bytes-(p-b));
}
const char *cudaGetErrorString(cudaError_t e) { (void)e;return "Injected private write/norm failure"; }
cudaError_t cudaMemsetAsync(void *p,int value,size_t n,cudaStream_t stream) {
    assert(stream==(void*)1 && n==4 && !value);loan((lie_cuda_span){p,n},n);
    if(fault())return cudaErrorUnknown;
    memset(p,value,n);return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t n,int kind,cudaStream_t stream) {
    assert(stream==(void*)1);loan((lie_cuda_span){(void*)src,n},n);
    if(kind==cudaMemcpyDeviceToDevice) { assert(n==143360 && draws==7);loan((lie_cuda_span){dst,n},n);if(fault())return cudaErrorUnknown;++copies; }
    else { assert(kind==cudaMemcpyDeviceToHost && n==4);if(fault())return cudaErrorUnknown;pending_dma=dst; }
    memcpy(dst,src,n);return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) { assert(stream==(void*)1);return fault() || drain_failed?cudaErrorUnknown:cudaSuccess; }
lie_status lie_cuda_hc_check_rng_enqueue(const lie_cuda_hc_check_rng_args *a,lie_error *e) {
    const unsigned kinds[]={2,1,2,2,1,2,1};const uint64_t counts[]={71680,10240,28,17920,53760,161280,63};
    assert(draws<7 && a->seed==1927 && a->offset==offset && a->kind==kinds[draws] && a->count==counts[draws]);
    lie_cuda_hc_check_rng_plan p;assert(lie_cuda_hc_check_rng_validate(a,&p,e)==LIE_OK);loan(a->output,p.output_bytes);
    if(fault())return LIE_BACKEND_FAILED;
    memset(a->output.data,0,(size_t)p.output_bytes);offset=p.next_offset;++draws;return LIE_OK;
}
lie_status lie_cuda_hc_write_norm_released_guard_enqueue(const lie_cuda_hc_write_norm_args *a,lie_cuda_span guard,lie_error *e) {
    assert(lie_cuda_hc_write_norm_validate(a,guard,e)==LIE_OK && a->writeback.rows==7 && a->writeback.dims==2560 && a->writeback.streams==4);
    assert(a->writeback.mode==mode && copies==2*(mode+1) && a->writeback.h.data==a->writeback.hout.data);
    assert(mode!=2 || (a->writeback.slots==9 && !a->writeback.y_f32));assert(mode<3 || a->writeback.parts==3);
    return fault()?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_hc_write_norm_guard_enqueue(const lie_cuda_hc_write_norm_args *a,lie_cuda_span guard,lie_error *e) {
    assert(lie_cuda_hc_write_norm_validate(a,guard,e)==LIE_OK && a->writeback.mode==mode);
    return fault()?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_hc_compare_bytes(const lie_cuda_span expected[3],const lie_cuda_span actual[3],const uint64_t n[3],lie_cuda_span flag,void *stream,lie_error *e) {
    (void)e;assert(stream==(void*)1);
    if(comparisons%2) { assert(n[0]==8960 && !n[1] && !n[2]);++mode; }
    else assert(n[0]==143360 && n[1]==1120 && n[2]==143360);
    for(unsigned i=0;i<3;++i)if(n[i]) { loan(expected[i],n[i]);loan(actual[i],n[i]);assert(expected[i].data!=actual[i].data); }
    loan(flag,4);if(fault())return LIE_BACKEND_FAILED;*(uint32_t*)flag.data|=mismatch_bits;++comparisons;return LIE_OK;
}
static lie_cuda_hc_write_norm_qualification prepare(int device,lie_status status) {
    lie_cuda_hc_write_norm_qualification q={0};lie_error e;
    assert(lie_cuda_hc_write_norm_prepare(device,12,1,48,1536,(void*)1,scratch,&q,&e)==status);return q;
}
static void *caller(void *unused) { (void)unused;lie_cuda_hc_write_norm_qualification q=prepare(9000,LIE_OK);assert(q.passed && q.checked && !q.backend_failed && !q.mismatch);return (void*)(uintptr_t)q.cached; }
int main(void) {
    scratch.bytes=lie_cuda_hc_write_norm_scratch_bytes();scratch.data=malloc((size_t)scratch.bytes);assert(scratch.data && !((uintptr_t)scratch.data%16));
    reset();lie_cuda_hc_write_norm_qualification q=prepare(1,LIE_OK);unsigned boundaries=calls;
    assert(q.passed && q.checked && !q.cached && draws==7 && comparisons==10 && mode==5 && copies==10);
    unsigned done=calls;q=prepare(1,LIE_OK);assert(q.cached && q.passed && calls==done);
    for(unsigned at=1;at<=boundaries;++at) {
        reset();fail_at=at;q=prepare(10+(int)at,LIE_OK);assert(q.checked && !q.passed && q.backend_failed);
        done=calls;q=prepare(10+(int)at,LIE_OK);assert(q.cached && !q.passed && q.backend_failed && calls==done);
    }
    reset();mismatch_bits=4;q=prepare(1000,LIE_OK);assert(q.checked && !q.passed && q.mismatch==4 && !q.backend_failed && comparisons==1);
    done=calls;q=prepare(1000,LIE_OK);assert(q.cached && calls==done);
    reset();drain_failed=1;q=prepare(2000,LIE_BACKEND_FAILED);assert(q.checked && !q.passed && q.backend_failed && pending_dma);
    lie_cuda_hc_write_norm_qualification published=q;*pending_dma=UINT32_MAX;done=calls;
    q=prepare(2000,LIE_BACKEND_FAILED);assert(q.cached && q.backend_failed && q.mismatch==published.mismatch && calls==done);
    reset();pthread_t threads[4];for(unsigned i=0;i<4;++i)assert(!pthread_create(&threads[i],NULL,caller,NULL));
    unsigned cached=0;for(unsigned i=0;i<4;++i) { void *result;assert(!pthread_join(threads[i],&result));cached+=(unsigned)(uintptr_t)result; }
    assert(cached==3 && draws==7 && comparisons==10 && copies==10);
    reset();lie_error e;memset(&q,0,sizeof(q));
    assert(lie_cuda_hc_write_norm_prepare(3000,11,0,0,0,NULL,(lie_cuda_span){0},&q,&e)==LIE_OK && !q.checked && !q.passed && !calls);
    assert(lie_cuda_hc_write_norm_prepare(3001,12,1,48,1536,NULL,scratch,&q,&e)==LIE_INVALID && !calls);
    lie_cuda_span short_scratch=scratch;--short_scratch.bytes;
    assert(lie_cuda_hc_write_norm_prepare(3001,12,1,48,1536,(void*)1,short_scratch,&q,&e)==LIE_INVALID && !calls);
    free(scratch.data);printf("Private write/norm owner: %u fault boundaries, all5 modes, fallback/fatal cache/delayed DMA/concurrent first callers: PASS (CPU STUB ONLY)\n",boundaries);return 0;
}
