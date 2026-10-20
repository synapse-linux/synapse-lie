/* SPDX-License-Identifier: MIT */
/* CPU fake device: history packing and asynchronous resource lifetime only. */
#include "lie/gpu_penalty_batch.h"
#include "lie/sampling_storage.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
typedef struct {
    void *p[32];lie_gpu_resource_kind kind[32];size_t n,allocs,releases,drains;
    bool queued,fail_drain;size_t fail_allocate;bool partial;
} backend;
static lie_status allocate(void *p,const lie_gpu_resource_request *q,void **out,lie_error *e) {
    (void)e;backend*b=p;++b->allocs;bool fail=b->allocs==b->fail_allocate;
    if(!fail||b->partial){assert(b->n<32);*out=malloc(q->bytes);assert(*out);b->p[b->n]=*out;b->kind[b->n++]=q->kind;}
    return fail?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status zero(void*p,lie_gpu_resource_kind k,void*a,size_t n,void*s,bool async,lie_error*e){(void)p;(void)k;(void)a;(void)n;(void)s;(void)async;(void)e;return LIE_OK;}
static lie_status release(void*p,lie_gpu_resource_kind k,void*a,lie_error*e){(void)e;backend*b=p;assert(!b->queued);size_t i=0;while(i<b->n&&b->p[i]!=a)++i;assert(i<b->n&&b->kind[i]==k);free(a);b->p[i]=b->p[--b->n];b->kind[i]=b->kind[b->n];++b->releases;return LIE_OK;}
static lie_status drain(void*p,void*s,lie_error*e){(void)s;backend*b=p;++b->drains;if(b->fail_drain){if(e)strcpy(e->message,"injected drain failure");return LIE_BACKEND_FAILED;}b->queued=false;return LIE_OK;}
static lie_gpu_resources *open_root(backend*b){lie_gpu_resources*r=NULL;lie_gpu_resource_operations ops={b,allocate,zero,release,drain};lie_gpu_resource_options o={.abi_version=LIE_GPU_RESOURCES_ABI,.struct_bytes=sizeof(o)};assert(lie_gpu_resources_open(0,NULL,&ops,&o,&r,NULL)==LIE_OK);return r;}
typedef struct {
    backend*b;lie_sampling_history_storage history;lie_gpu_resources*root;
    lie_gpu_penalty_workspace*w;size_t reads,advances,submits;
    bool fail_submit,invalid_order,fail_advance,reenter,empty;
    lie_sampling_penalty captured[256];uint32_t offsets[8];size_t count;
} fixture;
static void init(fixture*f,backend*b,lie_gpu_resources*r,lie_gpu_penalty_workspace*w){
    memset(f,0,sizeof(*f));f->b=b;f->root=r;f->w=w;
    assert(lie_sampling_history_storage_init(&f->history,NULL)==LIE_HISTORY_OK);
    lie_sampling_history_options o;lie_sampling_history_options_init(&o);o.repeat_last_n=2;o.generated=true;o.repetition=true;
    uint32_t prompt[]={9,1,9},response[]={2,1};
    assert(lie_sampling_history_storage_reset(&f->history,&o,prompt,3)==LIE_HISTORY_OK);
    assert(lie_sampling_history_storage_accept(&f->history,response,2)==LIE_HISTORY_OK);
}
static lie_status history(void*v,const lie_sampling_penalty**p,size_t*n,lie_error*e){(void)e;fixture*f=v;++f->reads;*p=f->history.state.penalties;*n=f->empty?0:f->history.state.penalty_count;if(f->invalid_order){static const lie_sampling_penalty bad[]={{2,0,1},{1,0,1}};*p=bad;*n=2;}return LIE_OK;}
static lie_status advance(void*v,uint32_t t,lie_error*e){(void)e;fixture*f=v;++f->advances;if(f->fail_advance)return LIE_CANCELLED;return lie_sampling_history_storage_accept(&f->history,&t,1)==LIE_HISTORY_OK?LIE_OK:LIE_BACKEND_FAILED;}
static const lie_gpu_penalty_batch_operations ops;
static lie_status submit(void*v,const lie_sampling_penalty*h,size_t n,lie_gpu_greedy_penalty_rows batch,uint32_t rows,lie_error*e){fixture*f=v;++f->submits;assert(rows<=7&&n<=256);f->count=n;memcpy(f->offsets,batch.offsets,sizeof(f->offsets));if(n){assert(h&&batch.penalties);memcpy(f->captured,h,n*sizeof(*h));memcpy((void*)batch.penalties,h,n*sizeof(*h));}if(f->reenter){uint32_t d=1;assert(lie_gpu_penalty_batch_run(f->root,f->w,1,10,0,&d,&ops,f,NULL)==LIE_INVALID);}f->b->queued=true;if(f->fail_submit){if(e)strcpy(e->message,"injected submit failure");return LIE_BACKEND_FAILED;}return LIE_OK;}
static const lie_gpu_penalty_batch_operations ops={history,advance,submit};
static void finish(fixture*f,backend*b,lie_gpu_resources**r){lie_sampling_history_storage_release(&f->history);b->fail_drain=false;assert(lie_gpu_resources_close(r,NULL)==LIE_OK);assert(!b->n&&b->allocs==b->releases);}
static void normal(void){backend b={0};lie_gpu_resources*r=open_root(&b);lie_gpu_penalty_workspace w={0};fixture f;init(&f,&b,r,&w);f.reenter=true;uint32_t d[]={3,1,4};
    assert(lie_gpu_penalty_batch_run(r,&w,3,10,f.history.state.penalty_count,d,&ops,&f,NULL)==LIE_OK);
    assert(f.reads==3&&f.advances==2&&f.submits==1&&b.drains==1&&!w.busy);
    const uint32_t offsets[]={0,2,5,8,0,0,0,0};assert(!memcmp(offsets,f.offsets,sizeof(offsets)));
    const lie_sampling_penalty expected[]={{1,1,1},{2,1,1},{1,1,1},{2,1,0},{3,1,1},{1,2,1},{2,1,0},{3,1,1}};
    assert(f.count==8&&!memcmp(expected,f.captured,sizeof(expected)));
    size_t allocations=b.allocs;
    assert(lie_gpu_penalty_batch_run(r,&w,1,10,f.history.state.penalty_count,d,&ops,&f,NULL)==LIE_OK);assert(b.allocs==allocations);
    /* Wider history request grows registered buffers, draining before retirement. */
    assert(lie_gpu_penalty_batch_run(r,&w,7,10,f.history.state.penalty_count,(uint32_t[]){1,2,3,4,5,6,7},&ops,&f,NULL)==LIE_OK);assert(b.allocs>allocations);
    finish(&f,&b,&r);
}
static void failures(void){for(unsigned scenario=0;scenario<6;++scenario){backend b={0};lie_gpu_resources*r=open_root(&b);lie_gpu_penalty_workspace w={0};fixture f;init(&f,&b,r,&w);uint32_t d[]={1,2};lie_error e={{0}};
    if(scenario==0)f.fail_submit=true;
    if(scenario==1){f.fail_submit=true;b.fail_drain=true;}
    if(scenario==2)f.invalid_order=true;
    if(scenario==3)f.fail_advance=true;
    if(scenario==4){b.fail_allocate=2;b.partial=false;}
    if(scenario==5){b.fail_allocate=2;b.partial=true;}
    lie_status s=lie_gpu_penalty_batch_run(r,&w,2,10,f.history.state.penalty_count,d,&ops,&f,&e);assert(s!=LIE_OK);
    if(scenario<=1){assert(f.submits==1&&b.drains==1&&w.submit_status==LIE_BACKEND_FAILED);assert(w.busy==(scenario==1));if(scenario==1){assert(w.drain_status==LIE_BACKEND_FAILED&&strstr(e.message,"submit=")&&strstr(e.message,"drain="));}}
    else assert(!f.submits&&!b.queued);
    /* Failed root owns partial allocations; terminal retry retires them all. */
    size_t successful=b.allocs;if(scenario==4)--successful;
    lie_sampling_history_storage_release(&f.history);b.fail_drain=false;assert(lie_gpu_resources_close(&r,NULL)==LIE_OK);assert(!b.n&&successful==b.releases);
}}
static void refusals(void){backend b={0};lie_gpu_resources*r=open_root(&b);lie_gpu_penalty_workspace w={0};fixture f;init(&f,&b,r,&w);uint32_t d[]={1,2,3,4,5,6,7,8};
    assert(lie_gpu_penalty_batch_run(r,&w,8,10,0,d,&ops,&f,NULL)==LIE_INVALID);
    assert(lie_gpu_penalty_batch_run(r,&w,7,10,SIZE_MAX,d,&ops,&f,NULL)==LIE_RESOURCE_LIMIT);
    assert(lie_gpu_penalty_batch_run(r,&w,1,1,0,d,&ops,&f,NULL)==LIE_INVALID);assert(!b.allocs&&!f.reads&&!f.submits);
    f.empty=true;assert(lie_gpu_penalty_batch_run(r,&w,1,10,0,d,&ops,&f,NULL)==LIE_OK);assert(!b.allocs&&f.count==0&&b.drains==1);
    finish(&f,&b,&r);
}
int main(void){normal();failures();refusals();puts("CPU penalty packet/history/resource checks passed; no GPU or model inference.");}
