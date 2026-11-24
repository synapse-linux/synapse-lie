/* SPDX-License-Identifier: MIT */
/* HOST transport/lifetime only: fake device addresses are never dereferenced. */
#include "hc_ffn_trace.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qual_ffn_trace p;
static unsigned cases,copies,drains,writes,fail_copy,fail_drain,fail_write,reenter,native_calls;
static bool native_ok;
static void *stream;
static void *addr(unsigned n){return (void *)(uintptr_t)((size_t)(n+1)*0x10000000);}
extern bool __wrap_lie_hip_qwen_hc_down_bk256_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
extern bool __wrap_lie_hip_qwen_silu_scale(float *,float,size_t,void *);
extern bool __wrap_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind,const void *,const void *,const void *,const float *,float *,void *,void *,float *,uint32_t,uint32_t,uint32_t,void *);
static bool before(void){return lie_qual_ffn_before(&p,LIE_QWEN_F16_HC_MIX_RAW_Q8,
    addr(1),addr(2),addr(3),addr(4),addr(5),addr(6),addr(7),addr(8),2048,2560,320,stream);}
static void reentry(void){assert(!lie_qual_ffn_retire(&p)&&!lie_qual_ffn_destroy(&p));assert(!before());}
static uint32_t copy(void *ctx,void *to,const void *from,size_t n,void *s){
    (void)ctx;unsigned r=copies++;
    const unsigned bases[]={0,6,9,9,2,1,3,4,5,6,7,8};
    const size_t offsets[]={0,2032u*10240u*2u,2032u*320u*4u,2032u*320u*4u,
        2032u*320u*2u,0,2032u*10240u*4u,0,2032u*2560u*4u,
        2032u*2560u*2u,127u*80u*576u,2032u*12u*4u};
    assert(r<12&&s==stream&&to==p.scratch&&n==lie_qual_ffn_bytes((enum lie_qual_ffn_role)r));
    assert((uintptr_t)from==(uintptr_t)addr(bases[r])+offsets[r]);
    assert(native_calls==(r<3?1u:r<8?2u:3u));
    unsigned char *v=to;v[0]=v[n-1]=(unsigned char)(r+1);
    if(reenter==1)reentry();
    return fail_copy==r+1;
}
static uint32_t drain(void *ctx,void *s){
    (void)ctx;assert(s==stream);++drains;if(reenter==2)reentry();return fail_drain==drains;
}
static bool write(void *ctx,enum lie_qual_ffn_role r,const void *data,size_t n){
    (void)ctx;const unsigned char *v=data;
    assert((unsigned)r==writes++&&copies==drains&&drains==writes);
    assert(n==lie_qual_ffn_bytes(r)&&v[0]==(unsigned)r+1&&v[n-1]==(unsigned)r+1);
    if(reenter==3)reentry();
    return fail_write!=(unsigned)r+1;
}
static bool base_write(void *ctx,enum lie_qual_hc_role r,const void *data,size_t n){
    (void)ctx;(void)r;(void)data;(void)n;assert(0);return false;
}
uint32_t hipMemcpyDtoHAsync(void *to,void *from,size_t n,void *s){return copy(NULL,to,from,n,s);}
uint32_t hipStreamSynchronize(void *s){return drain(NULL,s);}
bool __real_lie_hip_qwen_hc_down_bk256_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    assert(w==addr(0)&&x==addr(6)&&y==addr(9)&&n==2048&&m==320&&k==10240&&s==stream);++native_calls;return native_ok;
}
bool __real_lie_hip_qwen_unquantized_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    return __real_lie_hip_qwen_hc_down_bk256_f16(w,x,y,n,m,k,s);
}
bool __real_lie_hip_qwen_silu_scale(float *x,float scale,size_t n,void *s){
    assert(x==addr(9)&&scale==.25f&&n==2048u*320u&&s==stream);++native_calls;return native_ok;
}
bool __real_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,const void *up,const void *low,const void *xn,
    const float *w,float *mixed,void *half,void *q8,float *inject,uint32_t n,uint32_t hidden,uint32_t rank,void *s){
    assert(kind==LIE_QWEN_F16_HC_MIX_RAW_Q8&&up==addr(1)&&low==addr(2)&&xn==addr(3)&&w==addr(4));
    assert(mixed==addr(5)&&half==addr(6)&&q8==addr(7)&&inject==addr(8)&&n==2048&&hidden==2560&&rank==320&&s==stream);
    ++native_calls;return native_ok;
}
/* Unused native stubs only satisfy the passive anchor wrapper's link. */
bool __real_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *b,uint32_t n,uint32_t kh,uint32_t vh,uint32_t d,uint32_t t,bool split,bool conv,void *s){
    (void)b;(void)n;(void)kh;(void)vh;(void)d;(void)t;(void)split;(void)conv;(void)s;assert(0);return false;
}
bool __real_lie_hip_qwen_dense_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    (void)w;(void)x;(void)y;(void)n;(void)m;(void)k;(void)s;assert(0);return false;
}
bool __real_lie_hip_qwen_dense_f16_output_variant(bool v,const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    (void)v;return __real_lie_hip_qwen_dense_f16(w,x,y,n,m,k,s);
}
bool __real_lie_hip_qwen_hc_combine_f32_half(float *r,const float *b,const float *in,uint32_t parts,const float *g,float *norm,void *half,uint32_t n,uint32_t h,uint32_t streams,float eps,void *s){
    (void)r;(void)b;(void)in;(void)parts;(void)g;(void)norm;(void)half;(void)n;(void)h;(void)streams;(void)eps;(void)s;assert(0);return false;
}
static bool down(void){return __wrap_lie_hip_qwen_hc_down_bk256_f16(addr(0),addr(6),addr(9),2048,320,10240,stream);}
static bool silu(void){return __wrap_lie_hip_qwen_silu_scale(addr(9),.25f,2048u*320u,stream);}
static bool mix(void){return __wrap_lie_hip_qwen_f16_hc_mix(LIE_QWEN_F16_HC_MIX_RAW_Q8,addr(1),addr(2),addr(3),addr(4),addr(5),addr(6),addr(7),addr(8),2048,2560,320,stream);}
static void init(void){
    memset(&p,0,sizeof p);copies=drains=writes=fail_copy=fail_drain=fail_write=reenter=native_calls=0;native_ok=true;stream=NULL;
    assert(lie_qual_ffn_init(&p,copy,drain,base_write,write,NULL));
    assert(!lie_qual_ffn_init(&p,copy,drain,base_write,write,NULL));
    p.anchor.sealed=true;lie_qual_ffn_wrap_bind(&p);++cases;
}
static void arm(void){assert(lie_qual_ffn_arm(&p,addr(3),addr(6),stream,true));}
static void finish(void){
    if(p.pending){assert(!lie_qual_ffn_destroy(&p));fail_drain=0;assert(lie_qual_ffn_retire(&p));}
    assert(lie_qual_ffn_destroy(&p));lie_qual_ffn_wrap_bind(NULL);
}
int main(void){
    init();arm();assert(down()&&silu()&&mix()&&p.sealed&&!p.failed&&p.records==12&&p.down_source==2);
    assert(down()&&silu()&&mix()&&copies==12);finish();
    for(unsigned r=1;r<=12;++r)for(unsigned kind=0;kind<3;++kind){
        init();arm();if(kind==0)fail_copy=r;else if(kind==1)fail_drain=r;else fail_write=r;
        assert(down()&&silu()&&mix()&&p.failed&&!p.sealed&&native_calls==3&&copies==r);finish();
    }
    for(unsigned i=1;i<=3;++i){init();arm();reenter=i;assert(down()&&silu()&&mix()&&p.failed&&native_calls==3);finish();}
    init();assert(down()&&silu()&&mix()&&copies==0);finish();
    init();arm();lie_qual_ffn_wrap_bind(NULL);assert(down()&&silu()&&mix()&&copies==0);finish();
    init();stream=addr(10);arm();assert(down()&&silu()&&mix()&&p.sealed);finish();
    for(unsigned i=0;i<3;++i){init();arm();if(i>0)assert(down());if(i>1)assert(silu());native_ok=false;
        assert(!(i==0?down():i==1?silu():mix())&&p.failed&&!p.sealed);finish();}
    init();p.anchor.sealed=false;assert(!lie_qual_ffn_arm(&p,addr(3),addr(6),stream,true));finish();
    init();arm();assert(silu()&&p.failed&&copies==0);finish();
    init();arm();assert(mix()&&p.failed&&copies==0);finish();
    init();arm();assert(down()&&down()&&p.failed);finish();
    for(unsigned i=0;i<7;++i){init();arm();assert(!lie_qual_ffn_down(&p,i==0?3:2,i==1?NULL:addr(0),i==2?addr(7):addr(6),i==3?(void *)(UINTPTR_MAX-2):addr(9),i==4?1:2048,i==5?1:320,10240,i==6?addr(10):stream,true));assert(copies==0&&p.failed);finish();}
    for(unsigned i=0;i<8;++i){init();arm();assert(down()&&silu());
        assert(!lie_qual_ffn_before(&p,i==0?LIE_QWEN_F16_HC_MIX_RAW:LIE_QWEN_F16_HC_MIX_RAW_Q8,addr(1),i==1?NULL:addr(2),i==2?addr(10):addr(3),addr(4),addr(5),i==3?NULL:addr(6),i==4?NULL:addr(7),addr(8),2048,i==5?1:2560,i==6?1:320,i==7?addr(10):stream));assert(copies==4&&p.failed);finish();}
    init();arm();p.anchor.failed=true;assert(down()&&p.failed&&copies==0);finish();
    assert(!lie_qual_ffn_bytes((enum lie_qual_ffn_role)12)&&!lie_qual_ffn_filename((enum lie_qual_ffn_role)12));
    printf("HOST HC FFN transport/lifetime: %u cases PASS; NOT INFERENCE\n",cases);return 0;
}
