/* SPDX-License-Identifier: MIT */
/* CPU fake-resource state machine, never model arithmetic/inference. */
#include "lie/matrix_runtime.h"
#include "lie/qwen_blas.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"Matrix runtime failed at %d: %s\n",__LINE__,#x);return 1;}}while(0)
typedef struct {size_t live,allocations,fail_at;unsigned contexts,plans,executes;uint32_t fail_close_n;bool fail_open,fail_plan,fail_plan_close,fail_close;lie_matrix_runtime *runtime;} harness;
typedef struct {harness *h;unsigned live;} context;
typedef struct {unsigned live;lie_matrix_plan key;} plan;
static void *allocate(void *p,size_t n){harness *h=p;if(++h->allocations==h->fail_at)return NULL;void *v=malloc(n);if(v)++h->live;return v;}
static void release(void *p,void *v){harness *h=p;if(v){--h->live;free(v);}}
static lie_status open_context(void *p,void *stream,lie_error *e){(void)e;context *c=p;c->h=stream;c->live=1;++c->h->contexts;return c->h->fail_open?LIE_BACKEND_FAILED:LIE_OK;}
static lie_status make_plan(void *p,void *v,const lie_matrix_plan *key,lie_error *e){(void)e;context *c=p;plan *q=v;q->live=1;q->key=*key;++c->h->plans;return c->h->fail_plan?LIE_BACKEND_FAILED:LIE_OK;}
static lie_status execute(void *p,void *v,const lie_matrix_plan *key,const void *w,const void *x,float *y,lie_error *e){
    (void)w;(void)x;context *c=p;if(!c->live)return LIE_BACKEND_FAILED;
    if(key->cached&&(!v||!((plan*)v)->live||((plan*)v)->key.n!=key->n))return LIE_BACKEND_FAILED;
    if(c->h->runtime){lie_matrix_runtime_info i; if(lie_matrix_runtime_inspect(c->h->runtime,&i,e)!=LIE_BACKEND_FAILED)return LIE_INVALID;}
    ++c->h->executes;*y=(float)key->n;return LIE_OK;
}
static lie_status close_plan(void *p,void *v,lie_error *e){(void)e;context *c=p;plan *q=v;if(c->h->fail_plan_close||c->h->fail_close_n==q->key.n)return LIE_BACKEND_FAILED;if(q->live){q->live=0;--c->h->plans;}return LIE_OK;}
static lie_status close_context(void *p,lie_error *e){(void)e;context *c=p;if(c->h->fail_close)return LIE_BACKEND_FAILED;if(c->h->plans)return LIE_BACKEND_FAILED;if(c->live){c->live=0;--c->h->contexts;}return LIE_OK;}
static const lie_matrix_operations ops={sizeof(context),sizeof(plan),_Alignof(context),_Alignof(plan),open_context,make_plan,execute,close_plan,close_context};
static lie_matrix_runtime_options options(harness *h){lie_matrix_runtime_options o={LIE_MATRIX_RUNTIME_ABI,sizeof(o),0,{h,allocate,release}};return o;}
static void *wrong_owner(void *v){lie_matrix_runtime_info i;return (void*)(uintptr_t)lie_matrix_runtime_inspect(v,&i,NULL);}
int main(void){
    lie_error e={0};harness h={0};lie_matrix_runtime *r=NULL;lie_matrix_runtime_options o=options(&h);
    /* Options are mandatory at the real C17 boundary, including callers which
     * want the default allocator and unbounded metadata budget. */
    CHECK(lie_matrix_runtime_open(&ops,&h,NULL,&r,&e)==LIE_INVALID&&!r&&!h.allocations);
    lie_matrix_runtime_options malformed=o;malformed.struct_bytes=0;
    CHECK(lie_matrix_runtime_open(&ops,&h,&malformed,&r,&e)==LIE_INVALID&&!r&&!h.allocations);
    CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_OK);h.runtime=r;
    float x=1,y=0;lie_matrix_plan key={2,1,16,1,32,true};
    for(unsigned i=1;i<=1024;++i){key.n=i;CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);CHECK(y==i);}
    for(unsigned i=1024;i>0;--i){key.n=i;CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);}
    lie_matrix_runtime_info info;CHECK(lie_matrix_runtime_inspect(r,&info,&e)==LIE_OK);
    CHECK(info.nodes==1024&&info.ready_plans==1024&&info.hits==1024&&info.misses==1024&&info.submissions==2048);
    key.storage=30;CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);
    key.variant=9;CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);
    key.cached=false;CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);
    CHECK(h.plans==1026);
    pthread_t thread;void *result;CHECK(!pthread_create(&thread,NULL,wrong_owner,r));CHECK(!pthread_join(thread,&result));CHECK((uintptr_t)result==LIE_WRONG_OWNER);
    h.fail_plan_close=true;CHECK(lie_matrix_runtime_close(&r,&e)==LIE_BACKEND_FAILED&&r);
    CHECK(lie_matrix_runtime_inspect(r,&info,&e)==LIE_OK&&info.closing&&info.ready_plans==1026);
    CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_BACKEND_FAILED);
    h.fail_plan_close=false;h.fail_close=true;CHECK(lie_matrix_runtime_close(&r,&e)==LIE_BACKEND_FAILED&&r);
    CHECK(h.plans==0&&h.contexts==1);h.fail_close=false;CHECK(lie_matrix_runtime_close(&r,&e)==LIE_OK&&!r&&h.live==0&&h.contexts==0);
    for(size_t at=1;at<=4;++at){
        h=(harness){.fail_at=at};o=options(&h);r=NULL;
        lie_status rc=lie_matrix_runtime_open(&ops,&h,&o,&r,&e);
        if(at<=2){CHECK(rc==LIE_RESOURCE_LIMIT&&!r&&h.live==0);continue;}
        CHECK(rc==LIE_OK);key=(lie_matrix_plan){2,1,16,8,32,true};
        CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_RESOURCE_LIMIT);
        h.fail_at=0;CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);
        CHECK(lie_matrix_runtime_close(&r,&e)==LIE_OK&&h.live==0);
    }
    h=(harness){.fail_open=true};o=options(&h);CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_BACKEND_FAILED&&r);
    CHECK(lie_matrix_runtime_close(&r,&e)==LIE_OK&&!r&&h.live==0);
    h=(harness){.fail_plan=true};o=options(&h);CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_OK);
    key=(lie_matrix_plan){2,1,16,8,32,true};CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_BACKEND_FAILED&&h.plans==0);
    h.fail_plan=false;CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);
    CHECK(lie_matrix_runtime_close(&r,&e)==LIE_OK&&h.live==0);
    h=(harness){.fail_plan=true,.fail_plan_close=true};o=options(&h);CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_OK);
    CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_BACKEND_FAILED&&h.plans==1);
    CHECK(lie_matrix_runtime_close(&r,&e)==LIE_BACKEND_FAILED&&r);h.fail_plan_close=false;
    CHECK(lie_matrix_runtime_close(&r,&e)==LIE_OK&&h.live==0);
    /* Reverse and shuffled insertion exercise both AVL rotations; a single
     * failing child must retain its ancestry without re-closing other plans. */
    for(unsigned mode=0;mode<2;++mode){
        h=(harness){0};o=options(&h);CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_OK);
        for(unsigned i=0;i<257;++i){key=(lie_matrix_plan){2,1,16,mode?(i*73)%257+1:257-i,32,true};CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);}
        h.fail_close_n=128;CHECK(lie_matrix_runtime_close(&r,&e)==LIE_BACKEND_FAILED&&r&&h.plans==1);
        CHECK(lie_matrix_runtime_inspect(r,&info,&e)==LIE_OK&&info.ready_plans==1&&info.nodes>=1);
        h.fail_close_n=0;CHECK(lie_matrix_runtime_close(&r,&e)==LIE_OK&&h.live==0&&h.plans==0);
    }
    h=(harness){0};o=options(&h);CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_OK);
    CHECK(lie_matrix_runtime_inspect(r,&info,&e)==LIE_OK);size_t budget=info.metadata_bytes;
    CHECK(lie_matrix_runtime_close(&r,&e)==LIE_OK);
    h=(harness){0};o=options(&h);o.metadata_budget=budget;CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_OK);
    key=(lie_matrix_plan){2,1,16,8,32,true};CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_RESOURCE_LIMIT);
    CHECK(lie_matrix_runtime_inspect(r,&info,&e)==LIE_OK&&info.metadata_bytes==budget&&info.nodes==0);
    key.cached=false;CHECK(lie_matrix_runtime_execute(r,&key,&x,&x,&y,&e)==LIE_OK);
    CHECK(lie_matrix_runtime_close(&r,&e)==LIE_OK&&h.live==0);
    /* Explicit old-destructor compatibility is distinct from checked close. */
    h=(harness){.fail_close=true};o=options(&h);CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_OK);
    CHECK(lie_matrix_runtime_release_legacy(&r,&e)==LIE_BACKEND_FAILED&&!r&&h.live==0&&h.contexts==1);
    h=(harness){0};o=options(&h);o.metadata_budget=1;r=NULL;CHECK(lie_matrix_runtime_open(&ops,&h,&o,&r,&e)==LIE_RESOURCE_LIMIT&&!r&&!h.live);
    const uint32_t ns[]={1,95,96,129,2048,2049,8192};
    for(unsigned i=0;i<7;++i){lie_matrix_plan p;CHECK(lie_qwen_blas_plan_make(1,320,ns[i],10240,&p,&e)==LIE_OK);
        CHECK(p.variant==(ns[i]<96?LIE_QWEN_BLAS_LT:ns[i]<=2048?LIE_QWEN_BLAS_HC_BK256:LIE_QWEN_BLAS_HALF));}
    lie_matrix_plan p;CHECK(lie_qwen_blas_plan_make(1,96,1,2560,&p,&e)==LIE_OK&&p.variant==LIE_QWEN_BLAS_HALF);
    CHECK(lie_qwen_blas_plan_make(30,320,96,10240,&p,&e)==LIE_OK&&p.variant==LIE_QWEN_BLAS_LT);
    CHECK(lie_qwen_blas_plan_make(0,320,96,10240,&p,&e)==LIE_OK&&!p.cached&&p.variant==LIE_QWEN_BLAS_F32);
    lie_matrix_plan saved=p;CHECK(lie_qwen_blas_plan_make(12,320,96,10240,&p,&e)==LIE_UNSUPPORTED&&!memcmp(&p,&saved,sizeof(p)));
    CHECK(lie_qwen_blas_plan_make(1,0,96,10240,&p,&e)==LIE_INVALID&&!memcmp(&p,&saved,sizeof(p)));
    puts("Matrix C17 exact-shape owner, failure/retry and policy fixtures passed");return 0;
}
