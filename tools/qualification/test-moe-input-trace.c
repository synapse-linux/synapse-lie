/* SPDX-License-Identifier: MIT */
/* HOST transport-only controls. Synthetic addresses are never dereferenced. */
#include "moe_input_trace.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qual_mi_trace p;
static unsigned cases,copies,drains,writes,fail_copy,fail_drain,fail_write,reenter,native_calls;
static bool native_ok;
static void *stream;
static lie_matrix_plan plan;
static void *addr(unsigned n){return (void *)(uintptr_t)((size_t)(n+1)*0x10000000);}
extern bool __wrap_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind,const void *,const void *,const void *,const float *,float *,void *,void *,float *,uint32_t,uint32_t,uint32_t,void *);
extern lie_status __wrap_lie_matrix_runtime_execute(lie_matrix_runtime *,const lie_matrix_plan *,const void *,const void *,float *,lie_error *);
extern bool __wrap_lie_hip_qwen_router(const float *,uint32_t,int32_t *,float *,uint32_t,uint32_t,uint32_t,void *);
extern bool __wrap_lie_hip_qwen_shared_q8_pair_half(const void *,const void *,const void *,void *,uint32_t,size_t,size_t,void *);
extern bool __wrap_lie_hip_qwen_dense_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
static void reentry(void){
    assert(!lie_qual_mi_retire(&p)&&!lie_qual_mi_destroy(&p));
    assert(!lie_qual_mi_matrix(&p,&plan,addr(3),addr(1),addr(4),LIE_OK));
}
static uint32_t copy(void *ctx,void *to,const void *from,size_t n,void *s){
    (void)ctx;unsigned r=copies++;
    unsigned bases[]={0,1,2,3,plan.storage==0?0:1,4,5,6,7,8,2,9,10,9,11};
    size_t offsets[]={2032u*2560u*4u,2032u*2560u*2u,127u*80u*576u,0,
        2032u*2560u*(plan.storage==0?4u:2u),2032u*513u*4u,
        2032u*10u*4u,2032u*10u*4u,0,0,127u*80u*576u,2032u*640u*2u,0,2032u*640u*2u,2032u*2560u*4u};
    assert(r<15&&to==p.scratch&&s==stream&&n==lie_qual_mi_bytes(&p,(enum lie_qual_mi_role)r));
    assert((uintptr_t)from==(uintptr_t)addr(bases[r])+offsets[r]);
    assert(native_calls==(r<3?1u:r<6?2u:r<8?3u:r<12?4u:5u));
    unsigned char *v=to;v[0]=v[n-1]=(unsigned char)(r+1);
    if(reenter==1)reentry();
    return fail_copy==r+1;
}
static uint32_t drain(void *ctx,void *s){
    (void)ctx;assert(s==stream);++drains;if(reenter==2)reentry();return fail_drain==drains;
}
static bool write(void *ctx,enum lie_qual_mi_role r,const void *data,size_t n){
    (void)ctx;const unsigned char *v=data;
    assert((unsigned)r==writes++&&copies==drains&&drains==writes);
    assert(n==lie_qual_mi_bytes(&p,r)&&v[0]==(unsigned)r+1&&v[n-1]==(unsigned)r+1);
    if(reenter==3)reentry();
    return fail_write!=(unsigned)r+1;
}
uint32_t hipMemcpyDtoHAsync(void *to,void *from,size_t n,void *s){return copy(NULL,to,from,n,s);}
uint32_t hipStreamSynchronize(void *s){return drain(NULL,s);}
bool __real_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,const void *up,const void *low,const void *xn,const float *w,
    float *x,void *half,void *q8,float *inject,uint32_t n,uint32_t h,uint32_t rank,void *s){
    (void)kind;(void)up;(void)low;(void)xn;(void)w;(void)inject;
    assert(x==addr(0)&&half==addr(1)&&q8==addr(2)&&n==2048&&h==2560&&rank==320&&s==stream);
    ++native_calls;return native_ok;
}
lie_status __real_lie_matrix_runtime_execute(lie_matrix_runtime *rt,const lie_matrix_plan *v,const void *w,const void *x,float *out,lie_error *e){
    (void)rt;assert(v==&plan&&w==addr(3)&&x==addr(plan.storage==0?0:1)&&out==addr(4));
    ++native_calls;if(e)strcpy(e->message,"native retained");return native_ok?LIE_OK:LIE_UNSUPPORTED;
}
bool __real_lie_hip_qwen_router(const float *logits,uint32_t stride,int32_t *ids,float *weights,uint32_t n,uint32_t experts,uint32_t used,void *s){
    assert(logits==addr(4)&&stride==513&&ids==addr(5)&&weights==addr(6)&&n==2048&&experts==512&&used==10&&s==stream);
    ++native_calls;return native_ok;
}
bool __real_lie_hip_qwen_shared_q8_pair_half(const void *g,const void *u,const void *x,void *y,uint32_t n,size_t m,size_t k,void *s){
    assert(g==addr(7)&&u==addr(8)&&x==addr(2)&&y==addr(9)&&n==2048&&m==640&&k==2560&&s==stream);
    ++native_calls;return native_ok;
}
bool __real_lie_hip_qwen_dense_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    assert(w==addr(10)&&x==addr(9)&&y==addr(11)&&n==2048&&m==2560&&k==640&&s==stream);
    ++native_calls;return native_ok;
}
static bool step(unsigned i){
    if(i==0)return __wrap_lie_hip_qwen_f16_hc_mix(LIE_QWEN_F16_HC_MIX_RAW_Q8,NULL,NULL,NULL,NULL,addr(0),addr(1),addr(2),NULL,2048,2560,320,stream);
    if(i==1){lie_error e={0};lie_status st=__wrap_lie_matrix_runtime_execute(NULL,&plan,addr(3),addr(plan.storage==0?0:1),addr(4),&e);assert(!strcmp(e.message,"native retained"));return st==LIE_OK;}
    if(i==2)return __wrap_lie_hip_qwen_router(addr(4),513,addr(5),addr(6),2048,512,10,stream);
    if(i==3)return __wrap_lie_hip_qwen_shared_q8_pair_half(addr(7),addr(8),addr(2),addr(9),2048,640,2560,stream);
    return __wrap_lie_hip_qwen_dense_f16(addr(10),addr(9),addr(11),2048,2560,640,stream);
}
static void init(void){
    memset(&p,0,sizeof p);copies=drains=writes=fail_copy=fail_drain=fail_write=reenter=native_calls=0;native_ok=true;stream=NULL;
    plan=(lie_matrix_plan){.storage=1,.m=513,.n=2048,.k=2560};
    assert(lie_qual_mi_init(&p,copy,drain,write,NULL));assert(!lie_qual_mi_init(&p,copy,drain,write,NULL));
    lie_qual_mi_wrap_bind(&p);++cases;
}
static void finish(void){
    if(p.pending){assert(!lie_qual_mi_destroy(&p));fail_drain=0;assert(lie_qual_mi_retire(&p));}
    assert(lie_qual_mi_destroy(&p));lie_qual_mi_wrap_bind(NULL);
}
int main(void){
    for(unsigned t=0;t<3;++t){init();plan.storage=t==2?30:t;for(unsigned i=0;i<5;++i)assert(step(i));
        assert(p.sealed&&!p.failed&&p.records==15&&p.used==10);for(unsigned i=0;i<5;++i)assert(step(i));assert(copies==15);finish();}
    for(unsigned r=1;r<=15;++r)for(unsigned kind=0;kind<3;++kind){
        init();if(kind==0)fail_copy=r;else if(kind==1)fail_drain=r;else fail_write=r;
        for(unsigned i=0;i<5;++i)assert(step(i));
        assert(p.failed&&!p.sealed&&native_calls==5&&copies==r);finish();
    }
    for(unsigned r=1;r<=3;++r){init();reenter=r;for(unsigned i=0;i<5;++i)assert(step(i));assert(p.failed&&!p.sealed);finish();}
    for(unsigned fail=0;fail<5;++fail){init();for(unsigned i=0;i<fail;++i)assert(step(i));native_ok=false;assert(!step(fail)&&p.failed);finish();}
    init();lie_qual_mi_wrap_bind(NULL);for(unsigned i=0;i<5;++i)assert(step(i));assert(copies==0&&native_calls==5);finish();
    init();stream=addr(20);for(unsigned i=0;i<5;++i)assert(step(i));assert(p.sealed);finish();
    for(unsigned j=0;j<8;++j){init();assert(step(0));lie_matrix_plan bad=plan;
        if(j==0)bad.n--;
        if(j==1)bad.m--;
        if(j==2)bad.k--;
        if(j==3)bad.storage=12;
        assert(!lie_qual_mi_matrix(&p,j==4?NULL:&bad,j==5?NULL:addr(3),j==6?addr(0):addr(1),j==7?NULL:addr(4),LIE_OK)&&p.failed);finish();}
    init();assert(step(0)&&step(1));assert(!lie_qual_mi_topk(&p,addr(4),513,addr(5),addr(6),2048,512,33,stream,true)&&p.failed);finish();
    init();assert(step(0)&&step(1)&&step(2));assert(!lie_qual_mi_pair(&p,addr(7),addr(8),addr(0),addr(9),2048,640,2560,stream,true)&&p.failed);finish();
    init();for(unsigned i=0;i<4;++i)assert(step(i));assert(!lie_qual_mi_down(&p,addr(10),addr(9),addr(11),2048,2560,640,addr(20),true)&&p.failed);finish();
    init();assert(!lie_qual_mi_mix(&p,LIE_QWEN_F16_HC_MIX_RAW_Q8,(float *)(UINTPTR_MAX-8),addr(1),addr(2),2048,2560,320,stream,true)&&p.failed);finish();
    init();assert(!lie_qual_mi_mix(&p,LIE_QWEN_F16_HC_MIX_RAW_Q8,addr(0),addr(1),NULL,2048,2560,320,stream,true)&&p.failed);finish();
    init();assert(lie_qual_mi_mix(&p,LIE_QWEN_F16_HC_MIX_RAW,addr(0),addr(1),NULL,2048,2560,320,stream,true)&&!copies&&!p.phase);finish();
    printf("HOST-only transport/lifetime controls: %u passed; no GPU/model arithmetic\n",cases);return 0;
}
