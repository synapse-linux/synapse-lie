/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Complete original private write/norm check, hc_check.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; retain LICENSE/NOTICE.
 * Checked C17 admission/device decisions/retirement: Synapse (MIT). */
#include "lie/cuda_hc_write_norm.h"
#include "lie/cuda_hc_check_rng.h"
#include "cuda_hc_selfcheck_internal.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
enum { SOURCE,SCALE,INJECT,BRANCH,PARTIAL,Y,WEIGHTS,OLD_H,OLD_PSS,OLD_NORM,OLD_SUM,
       NEW_H,NEW_PSS,NEW_NORM,NEW_SUM,GUARD,FLAG,COUNT };
static const uint64_t lengths[COUNT]={143360,40960,56,35840,215040,322560,252,
    143360,1120,143360,8960,143360,1120,143360,8960,4,4};
typedef struct decision {
    int device,completion_failed;
    lie_cuda_hc_write_norm_qualification result;
    uint32_t pending_mismatch;
    struct decision *next;
} decision;
static decision *decisions;
static pthread_mutex_t mutex=PTHREAD_MUTEX_INITIALIZER;
static lie_status bad(lie_error *e,lie_status code,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return code; }
static lie_status cu(cudaError_t c,lie_error *e) {
    if(c==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA HC write/norm preparation failed: %s; retain scratch",cudaGetErrorString(c));
    return LIE_BACKEND_FAILED;
}
#define TRY(x) do { lie_status r_=(x);if(r_!=LIE_OK)return r_; } while(0)
static lie_status run(uint32_t sms,uint32_t threads,void *stream,lie_cuda_span scratch,
                      lie_cuda_hc_write_norm_qualification *q,uint32_t *pending,lie_error *e) {
    lie_cuda_span b[COUNT];uint64_t at=0,offset=0;
    for(unsigned i=0;i<COUNT;++i) { at=(at+15)&~UINT64_C(15);b[i]=(lie_cuda_span){(char*)scratch.data+at,lengths[i]};at+=lengths[i]; }
    TRY(cu(cudaMemsetAsync(b[GUARD].data,0,4,stream),e));TRY(cu(cudaMemsetAsync(b[FLAG].data,0,4,stream),e));
    const unsigned kinds[]={2,1,2,2,1,2,1};const uint64_t counts[]={71680,10240,28,17920,53760,161280,63};
    for(unsigned i=0;i<7;++i) {
        lie_cuda_hc_check_rng_args a={.abi_version=1,.struct_bytes=sizeof(a),.kind=kinds[i],.multiprocessors=sms,
            .max_threads_per_multiprocessor=threads,.count=counts[i],.seed=1927,.offset=offset,.stream=stream,.output=b[i]};
        lie_cuda_hc_check_rng_plan p;TRY(lie_cuda_hc_check_rng_layout(&a,&p,e));TRY(lie_cuda_hc_check_rng_enqueue(&a,e));offset=p.next_offset;
    }
    for(unsigned mode=0;mode<5;++mode) {
        TRY(cu(cudaMemcpyAsync(b[OLD_H].data,b[SOURCE].data,143360,cudaMemcpyDeviceToDevice,stream),e));
        TRY(cu(cudaMemcpyAsync(b[NEW_H].data,b[SOURCE].data,143360,cudaMemcpyDeviceToDevice,stream),e));
        lie_cuda_hc_write_norm_args a={.abi_version=1,.struct_bytes=sizeof(a),.epsilon=1e-6f,.scale=b[SCALE],.normed=b[OLD_NORM],.sums=b[OLD_SUM]};
        a.writeback=(lie_cuda_hc_writeback_args){.abi_version=1,.struct_bytes=sizeof(a.writeback),.rows=7,.dims=2560,.streams=4,
            .mode=mode,.stream=stream,.h=b[OLD_H],.hout=b[OLD_H],.pss=b[OLD_PSS]};
        if(mode)a.writeback.inject=b[INJECT];
        if(mode==1)a.writeback.branch=b[BRANCH];
        if(mode==2) { a.writeback.slots=9;a.writeback.y=b[Y];a.writeback.weights=b[WEIGHTS]; }
        if(mode==3 || mode==4) { a.writeback.parts=3;a.writeback.branch=b[PARTIAL]; }
        TRY(lie_cuda_hc_write_norm_released_guard_enqueue(&a,b[GUARD],e));
        a.writeback.h=a.writeback.hout=b[NEW_H];a.writeback.pss=b[NEW_PSS];a.normed=b[NEW_NORM];a.sums=b[NEW_SUM];
        TRY(lie_cuda_hc_write_norm_guard_enqueue(&a,b[GUARD],e));
        const lie_cuda_span expected[3]={b[OLD_H],b[OLD_PSS],b[OLD_NORM]},actual[3]={b[NEW_H],b[NEW_PSS],b[NEW_NORM]};
        const uint64_t n[3]={143360,1120,143360};
        TRY(lie_cuda_hc_compare_bytes(expected,actual,n,b[FLAG],stream,e));
        TRY(cu(cudaMemcpyAsync(pending,b[FLAG].data,4,cudaMemcpyDeviceToHost,stream),e));TRY(cu(cudaStreamSynchronize(stream),e));
        q->mismatch=*pending;if(q->mismatch)return LIE_OK;
        const lie_cuda_span sum_expected[3]={b[OLD_SUM],{0},{0}},sum_actual[3]={b[NEW_SUM],{0},{0}};const uint64_t sums[3]={8960,0,0};
        TRY(lie_cuda_hc_compare_bytes(sum_expected,sum_actual,sums,b[FLAG],stream,e));
        TRY(cu(cudaMemcpyAsync(pending,b[FLAG].data,4,cudaMemcpyDeviceToHost,stream),e));TRY(cu(cudaStreamSynchronize(stream),e));
        q->mismatch=*pending;if(q->mismatch)return LIE_OK;
    }
    q->passed=1;return LIE_OK;
}
lie_status lie_cuda_hc_write_norm_prepare(int device,int major,int minor,uint32_t sms,uint32_t threads,void *stream,
                                        lie_cuda_span scratch,lie_cuda_hc_write_norm_qualification *out,lie_error *e) {
    if(device<0 || !out)return bad(e,LIE_INVALID,"Invalid HC write/norm qualification device/output");
    int eligible=major==12 && minor==1;
    if(eligible) {
        uintptr_t p=(uintptr_t)scratch.data;uint64_t n=lie_cuda_hc_write_norm_scratch_bytes();
        lie_cuda_hc_check_rng_args a={.abi_version=1,.struct_bytes=sizeof(a),.kind=1,.count=1,.multiprocessors=sms,.max_threads_per_multiprocessor=threads};
        lie_cuda_hc_check_rng_plan plan;
        if(!stream || !p || p%16 || scratch.bytes<n || n>UINTPTR_MAX-p || lie_cuda_hc_check_rng_layout(&a,&plan,e)!=LIE_OK)
            return bad(e,LIE_INVALID,"Invalid admitted HC write/norm scratch/geometry");
    }
    if(pthread_mutex_lock(&mutex))return bad(e,LIE_BACKEND_FAILED,"Cannot acquire HC write/norm preparation owner");
    for(decision *v=decisions;v;v=v->next)if(v->device==device) {
        *out=v->result;out->cached=1;int failed=v->completion_failed;pthread_mutex_unlock(&mutex);
        return failed?bad(e,LIE_BACKEND_FAILED,"HC write/norm device has an undrained preparation failure"):LIE_OK;
    }
    decision *v=calloc(1,sizeof(*v));if(!v) { pthread_mutex_unlock(&mutex);return bad(e,LIE_RESOURCE_LIMIT,"Cannot allocate HC write/norm device decision"); }
    v->device=device;v->next=decisions;decisions=v;lie_status s=LIE_OK;
    if(eligible) {
        v->result.checked=1;s=run(sms,threads,stream,scratch,&v->result,&v->pending_mismatch,e);
        if(s!=LIE_OK) { v->result.passed=0;v->result.backend_failed=1;s=cu(cudaStreamSynchronize(stream),e);v->completion_failed=s!=LIE_OK; }
    }
    *out=v->result;pthread_mutex_unlock(&mutex);return s;
}
