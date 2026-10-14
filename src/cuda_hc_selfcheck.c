/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original private seed2639/upmix self-check from TensorFold hc_check.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; retain upstream LICENSE/NOTICE.
 * C17 ownership/cache/admission and selected CUDA composition: Synapse (MIT). */
#include "cuda_hc_selfcheck_internal.h"
#include "cuda_hc_internal.h"
#include "lie/cuda_hc_check_rng.h"
#include "lie/cuda_hc_prefill.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
enum { ACT=9,NORMED,OLD_UP,OLD_MIX,OLD_SUM,NEW_UP,NEW_MIX,NEW_SUM,GUARD,MISMATCH,COUNT };
static const uint64_t lengths[COUNT]={1638400,204800,204800,1638400,204800,204800,1638400,204800,204800,
    20480,655360,655360,163840,10240,655360,163840,10240,4,4};
typedef struct cache {
    int device,completion_failed;
    lie_cuda_hc_upmix_qualification result;
    /* DMA may outlive a failed drain. Keep its destination separate from the
     * immutable published decision and alive for the process lifetime. */
    uint32_t pending_mismatch;
    struct cache *next;
} cache;
/* Process-lifetime device decisions only; never retains GPU/stream/model loans. */
static cache *decisions;
static pthread_mutex_t mutex=PTHREAD_MUTEX_INITIALIZER;
static lie_status bad(lie_error *e,lie_status code,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return code;
}
static lie_status cu(cudaError_t c,lie_error *e) {
    if(c==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA HC preparation failed: %s; retain scratch",cudaGetErrorString(c));
    return LIE_BACKEND_FAILED;
}
static lie_status draw(unsigned kind,uint64_t count,uint32_t sms,uint32_t threads,uint64_t *offset,
                       void *stream,lie_cuda_span out,lie_error *e) {
    lie_cuda_hc_check_rng_args a={.abi_version=1,.struct_bytes=sizeof(a),.kind=kind,.multiprocessors=sms,
        .max_threads_per_multiprocessor=threads,.count=count,.seed=2639,.offset=*offset,.stream=stream,.output=out};
    lie_cuda_hc_check_rng_plan p;lie_status s=lie_cuda_hc_check_rng_layout(&a,&p,e);if(s!=LIE_OK)return s;
    s=lie_cuda_hc_check_rng_enqueue(&a,e);if(s==LIE_OK)*offset=p.next_offset;return s;
}
static lie_status same(const lie_cuda_span expected[3],const lie_cuda_span actual[3],const uint64_t n[3],
                       lie_cuda_span flag,void *stream,uint32_t *mismatch,lie_error *e) {
    lie_status s=lie_cuda_hc_compare_bytes(expected,actual,n,flag,stream,e);if(s!=LIE_OK)return s;
    s=cu(cudaMemcpyAsync(mismatch,flag.data,4,cudaMemcpyDeviceToHost,stream),e);if(s!=LIE_OK)return s;
    return cu(cudaStreamSynchronize(stream),e);
}
#define TRY(x) do { lie_status r_=(x);if(r_!=LIE_OK)return r_; } while(0)
static lie_status run(uint32_t sms,uint32_t threads,void *stream,lie_cuda_span scratch,lie_cuda_hc_upmix_qualification *q,uint32_t *pending,lie_error *e) {
    lie_cuda_span b[COUNT];uint64_t at=0,offset=0;
    for(unsigned i=0;i<COUNT;++i) { at=(at+15)&~UINT64_C(15);b[i]=(lie_cuda_span){(char*)scratch.data+at,lengths[i]};at+=lengths[i]; }
    TRY(cu(cudaMemsetAsync(b[GUARD].data,0,4,stream),e));TRY(cu(cudaMemsetAsync(b[MISMATCH].data,0,4,stream),e));
    TRY(draw(LIE_HC_CHECK_WORDS,409600,sms,threads,&offset,stream,b[0],e));
    TRY(draw(LIE_HC_CHECK_SCALE_BF16,102400,sms,threads,&offset,stream,b[1],e));
    TRY(draw(LIE_HC_CHECK_BIAS_BF16,102400,sms,threads,&offset,stream,b[2],e));
    lie_cuda_hc_check_pack_args pack={.abi_version=1,.struct_bytes=sizeof(pack),.stream=stream};
    for(unsigned i=0;i<9;++i)pack.buffers[i]=b[i];
    TRY(lie_cuda_hc_check_pack_enqueue(&pack,e));
    const unsigned rows[2]={17,32};
    for(unsigned index=0;index<2;++index) {
        unsigned r=rows[index];TRY(draw(LIE_HC_CHECK_NORMAL_BF16,(uint64_t)r*320,sms,threads,&offset,stream,b[ACT],e));
        TRY(draw(LIE_HC_CHECK_NORMAL_BF16,(uint64_t)r*10240,sms,threads,&offset,stream,b[NORMED],e));
        lie_cuda_qmm_args old={.abi_version=1,.struct_bytes=sizeof(old),.m=r,.n=10240,.k=320,.input_stride=320,.mode=1,.stream=stream,
            .x=b[ACT],.words=b[6],.scales=b[7],.biases=b[8],.output=b[OLD_UP]};
        TRY(lie_cuda_qmm_guarded_enqueue_summed(&old,b[GUARD],e));
        lie_cuda_hc_args mix={.abi_version=1,.struct_bytes=sizeof(mix),.rows=r,.dims=2560,.streams=4,.low=320,.prefill=1,.stream=stream};
        mix.buffers[LIE_HC_UP]=b[OLD_UP];mix.buffers[LIE_HC_NORMED]=b[NORMED];mix.buffers[LIE_HC_MIXED]=b[OLD_MIX];mix.buffers[LIE_HC_MIX_SUMS]=b[OLD_SUM];
        TRY(lie_cuda_hc_mix_guard(&mix,b[GUARD],e));
        lie_cuda_hc_prefill_upmix_args f={.abi_version=1,.struct_bytes=sizeof(f),.rows=r,.dims=2560,.streams=4,.low=320,.store_up=1,.stream=stream};
        const unsigned buffers[8]={ACT,3,4,5,NORMED,NEW_UP,NEW_MIX,NEW_SUM};
        for(unsigned i=0;i<8;++i)f.buffers[i]=b[buffers[i]];
        TRY(lie_cuda_hc_prefill_upmix_guard_enqueue(&f,b[GUARD],e));
        lie_cuda_span expected[3]={b[OLD_UP],b[OLD_MIX],b[OLD_SUM]},actual[3]={b[NEW_UP],b[NEW_MIX],b[NEW_SUM]};
        uint64_t n[3]={(uint64_t)r*10240*2,(uint64_t)r*2560*2,(uint64_t)r*80*4};
        TRY(same(expected,actual,n,b[MISMATCH],stream,pending,e));q->mismatch=*pending;if(q->mismatch)return LIE_OK;
        f.store_up=0;f.buffers[LIE_HC_PREFILL_UP]=(lie_cuda_span){0};TRY(lie_cuda_hc_prefill_upmix_guard_enqueue(&f,b[GUARD],e));
        n[0]=0;TRY(same(expected,actual,n,b[MISMATCH],stream,pending,e));q->mismatch=*pending;if(q->mismatch)return LIE_OK;
    }
    q->passed=1;return LIE_OK;
}
lie_status lie_cuda_hc_upmix_prepare(int device,int major,int minor,uint32_t sms,uint32_t threads,void *stream,
                                   lie_cuda_span scratch,lie_cuda_hc_upmix_qualification *out,lie_error *e) {
    if(device<0 || !out)return bad(e,LIE_INVALID,"Invalid HC qualification destination/device");
    int eligible=major==12 && minor==1;
    if(eligible) {
        uintptr_t p=(uintptr_t)scratch.data;uint64_t n=lie_cuda_hc_upmix_scratch_bytes();
        lie_cuda_hc_check_rng_args a={.abi_version=1,.struct_bytes=sizeof(a),.kind=1,.count=1,
            .multiprocessors=sms,.max_threads_per_multiprocessor=threads};lie_cuda_hc_check_rng_plan plan;
        if(!stream || !p || p%16 || scratch.bytes<n || n>UINTPTR_MAX-p || lie_cuda_hc_check_rng_layout(&a,&plan,e)!=LIE_OK)
            return bad(e,LIE_INVALID,"Invalid admitted HC qualification scratch/geometry");
    }
    if(pthread_mutex_lock(&mutex))return bad(e,LIE_BACKEND_FAILED,"Cannot acquire HC qualification owner");
    for(cache *v=decisions;v;v=v->next)if(v->device==device) {
        *out=v->result;out->cached=1;int failed=v->completion_failed;
        pthread_mutex_unlock(&mutex);
        return failed?bad(e,LIE_BACKEND_FAILED,"HC device qualification has an undrained failure"):LIE_OK;
    }
    cache *v=calloc(1,sizeof(*v));if(!v) { pthread_mutex_unlock(&mutex);return bad(e,LIE_RESOURCE_LIMIT,"Cannot allocate HC device decision"); }
    v->device=device;v->next=decisions;decisions=v;lie_status s=LIE_OK;
    if(eligible) {
        v->result.checked=1;s=run(sms,threads,stream,scratch,&v->result,&v->pending_mismatch,e);
        if(s!=LIE_OK) {
            v->result.passed=0;v->result.backend_failed=1;
            /* Original catches self-check exceptions and caches released
             * fallback. A failed drain retains the caller's poisoned owner. */
            s=cu(cudaStreamSynchronize(stream),e);
            v->completion_failed=s!=LIE_OK;
        }
    }
    *out=v->result;pthread_mutex_unlock(&mutex);return s;
}
