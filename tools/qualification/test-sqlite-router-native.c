/* SPDX-License-Identifier: MIT */
#include "sqlite_router_native.c"
#undef NDEBUG
#include <assert.h>
#include <string.h>

struct sqlite_route_row route_row;
static float x[ROUTE_BATCH][ROUTE_WIDTH], y[ROUTE_BATCH][ROUTE_EXPERTS+1];
static int32_t ids[ROUTE_BATCH][ROUTE_USED];
static float weights[ROUTE_BATCH][ROUTE_USED];
static unsigned reads,drains;
uint32_t hipMemcpyDtoHAsync(void *dst,void *src,size_t n,void *s) {
    assert(s==x); memcpy(dst,src,n); ++reads; return 0;
}
uint32_t hipStreamSynchronize(void *s) { assert(s==x); ++drains; return 0; }
bool __real_lie_qual_activation_add(lie_qual_activation_trace *t,uint32_t l,enum lie_qual_activation_component c,
    uint64_t p,const float *v,size_t n) {(void)t;(void)l;(void)c;(void)p;(void)v;(void)n;return true;}
lie_status __real_lie_matrix_runtime_execute(lie_matrix_runtime *rt,const lie_matrix_plan *p,const void *w,
    const void *in,float *out,lie_error *e){(void)rt;(void)p;(void)w;(void)in;(void)out;(void)e;return LIE_OK;}
bool __real_lie_hip_qwen_router(const float *s,uint32_t stride,int32_t *i,float *w,uint32_t r,uint32_t e,uint32_t k,void *st) {
    (void)s;(void)stride;(void)i;(void)w;(void)r;(void)e;(void)k;(void)st;return true;
}
int main(void) {
    lie_matrix_plan plan={.n=1080,.m=513,.k=2560};
    x[1079][2559]=7; y[1079][511]=9; y[1079][512]=23; ids[1079][8]=241;weights[1079][8]=0.125f;
    assert(__wrap_lie_qual_activation_add(NULL,16,LIE_QUAL_ATTN,5175,NULL,0));
    assert(__wrap_lie_hip_qwen_router(y[0],513,ids[0],weights[0],1080,512,10,x) && reads==0);
    assert(__wrap_lie_qual_activation_add(NULL,17,LIE_QUAL_ATTN,5175,NULL,0));
    assert(__wrap_lie_matrix_runtime_execute(NULL,&plan,NULL,x,y[0],NULL)==LIE_OK);
    assert(__wrap_lie_hip_qwen_router(y[0],513,ids[0],weights[0],1080,512,10,x));
    assert(__wrap_lie_qual_activation_add(NULL,17,LIE_QUAL_FFN,5175,NULL,0));
    assert(!route_row.failed && route_row.projected && route_row.selected && route_row.weighted && reads==4 && drains==2);
    assert(route_row.input[2559]==7 && route_row.logits[511]==9 && route_row.ids[8]==241 && route_row.weights[8]==0.125f);
    assert(__wrap_lie_qual_activation_add(NULL,17,LIE_QUAL_ATTN,5175,NULL,0) && route_row.failed);
    assert(__wrap_lie_hip_qwen_router(y[0],513,ids[0],weights[0],1080,512,10,x) && reads==4);
    return 0;
}
