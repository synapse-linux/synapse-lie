/* SPDX-License-Identifier: MIT */
/* Device-free transport/lifetime controls, never numerical GPU qualification. */
#include "ssm_projection_trace.h"
#include "lie/hip_qwen_f16_projection.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    lie_qual_ssm_projection *sink;
    size_t copies,drains,writes;
    unsigned fail_copy,fail_drain,fail_write;
    unsigned reenter;bool native_ok;
} fixture;
static fixture *live;
static size_t native_calls,native_mix_calls;
static const uintptr_t address[]={UINT64_C(0x10000000),UINT64_C(0x20000000),
    UINT64_C(0x30000000),UINT64_C(0x40000000),UINT64_C(0x50000000),UINT64_C(0x60000000)};
static const size_t offset[]={0,(2048u-4u)*2560u*2u,0,
    (2048u-3u)*16384u*4u,(2048u-1u)*10240u*4u,(2048u-4u)*2560u*4u};
static void *ptr(unsigned i){return (void *)address[i];}
static bool capture(lie_qual_ssm_projection *p) {
    if(!p->mixed&&!p->sealed&&!p->failed&&
       !lie_qual_ssm_mixed(p,ptr(5),ptr(1),2048,2560,NULL))return false;
    return lie_qual_ssm_capture(p,false,ptr(0),ptr(1),ptr(2),ptr(3),ptr(4),
        2048,16384,2560,10240,4,NULL);
}
static uint32_t copy(void *ctx,void *to,const void *from,size_t n,void *stream) {
    fixture *f=ctx;unsigned role=(unsigned)f->copies++;
    assert(role<LIE_QUAL_SSM_ROLES&&n==lie_qual_ssm_bytes(role));
    assert((uintptr_t)from==address[role]+offset[role]&&stream==NULL);
    if(f->reenter==1){assert(!capture(f->sink));assert(!lie_qual_ssm_destroy(f->sink));}
    memset(to,0x35+(int)role,n);
    if(f->fail_copy==role+1)return 1;
    return 0;
}
static uint32_t drain(void *ctx,void *stream) {
    fixture *f=ctx;++f->drains;assert(stream==NULL);
    if(f->reenter==2){assert(!capture(f->sink));assert(!lie_qual_ssm_retire(f->sink));assert(!lie_qual_ssm_destroy(f->sink));}
    return f->fail_drain==f->drains?1u:0u;
}
static bool write(void *ctx,enum lie_qual_ssm_role role,const void *data,size_t n) {
    fixture *f=ctx;assert(role==(enum lie_qual_ssm_role)f->writes++);
    assert(n==lie_qual_ssm_bytes(role)&&data==f->sink->scratch);
    assert(f->copies==f->drains&&f->drains==f->writes);
    const unsigned char *p=data;
    for(size_t i=0;i<n;++i)assert(p[i]==0x35+(unsigned)role);
    if(f->reenter==3){assert(!capture(f->sink));assert(!lie_qual_ssm_destroy(f->sink));}
    return f->fail_write!=(unsigned)role+1;
}
static void init(fixture *f,lie_qual_ssm_projection *p) {
    memset(p,0,sizeof(*p));memset(f,0,sizeof(*f));f->sink=p;f->native_ok=true;
    assert(lie_qual_ssm_init(p,copy,drain,write,f));
    assert(p->scratch_bytes==44564480);
    assert(!lie_qual_ssm_init(p,copy,drain,write,f));
}
/* Fakes implement the declared transfer/entry ABI; no HIP SDK or GPU links. */
uint32_t hipMemcpyDtoHAsync(void *to,void *from,size_t n,void *s) {
    return copy(live,to,from,n,s);
}
uint32_t hipStreamSynchronize(void *s){return drain(live,s);}
bool __real_lie_hip_qwen_f16_ssm_variant(bool tile,const void *w,const void *x,
    const float *c,const float *h,float *q,float *v,uint32_t n,uint32_t m,
    uint32_t k,uint32_t channels,uint32_t taps,void *s) {
    ++native_calls;assert(!tile&&w==ptr(0)&&x==ptr(1)&&c==ptr(2)&&h==ptr(2));
    assert(q==ptr(3)&&v==ptr(4)&&n==2048&&m==16384&&k==2560&&channels==10240&&taps==4&&s==NULL);
    return live->native_ok;
}
bool __real_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,
    const void *up,const void *lo,const void *xn,const float *iw,float *mixed,
    void *half,void *q8,float *inject,uint32_t rows,uint32_t hidden,uint32_t rank,void *stream) {
    (void)kind;(void)up;(void)lo;(void)xn;(void)iw;(void)q8;(void)inject;
    ++native_mix_calls;assert(mixed==ptr(5)&&half==ptr(1)&&rows==2048&&hidden==2560&&rank==320&&stream==NULL);
    return live->native_ok;
}
extern bool __wrap_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind,
    const void *,const void *,const void *,const float *,float *,void *,void *,
    float *,uint32_t,uint32_t,uint32_t,void *);
static bool wrapped_mix(void) {
    return __wrap_lie_hip_qwen_f16_hc_mix((lie_qwen_f16_projection_kind)0,
        NULL,NULL,NULL,NULL,ptr(5),ptr(1),NULL,NULL,2048,2560,320,NULL);
}
extern bool __wrap_lie_hip_qwen_f16_ssm_variant(bool,const void *,const void *,
    const float *,const float *,float *,float *,uint32_t,uint32_t,uint32_t,
    uint32_t,uint32_t,void *);
static bool wrapped(void) {
    return __wrap_lie_hip_qwen_f16_ssm_variant(false,ptr(0),ptr(1),ptr(2),ptr(2),
        ptr(3),ptr(4),2048,16384,2560,10240,4,NULL);
}
int main(void) {
    size_t cases=0;
    lie_qual_ssm_projection p={0};fixture f={0};
    assert(!lie_qual_ssm_init(NULL,copy,drain,write,&f));
    assert(!lie_qual_ssm_init(&p,NULL,drain,write,&f));
    assert(!lie_qual_ssm_init(&p,copy,NULL,write,&f));
    assert(!lie_qual_ssm_init(&p,copy,drain,NULL,&f));
    assert(!capture(&p));
    assert(!lie_qual_ssm_filename((enum lie_qual_ssm_role)-1));
    assert(!lie_qual_ssm_bytes((enum lie_qual_ssm_role)LIE_QUAL_SSM_ROLES));
    init(&f,&p);assert(capture(&p));
    assert(p.sealed&&!p.failed&&!p.pending&&p.records==6);
    assert(p.bytes_written==45027328);
    assert(f.copies==6&&f.drains==6&&f.writes==6);
    assert(capture(&p)&&f.copies==6); /* Later layers are not recaptured. */
    assert(lie_qual_ssm_destroy(&p));++cases;
    /* Source geometry/pointer mistakes fail before any copy or file write. */
    for(unsigned bad=0;bad<8;++bad) {
        init(&f,&p);
        assert(lie_qual_ssm_mixed(&p,ptr(5),ptr(1),2048,2560,NULL));
        assert(!lie_qual_ssm_capture(&p,bad==0, bad==6?NULL:ptr(0),
            bad==7?(const void *)(UINTPTR_MAX-1):ptr(1),ptr(2),ptr(3),ptr(4),
            bad==1?2047:2048,bad==2?16383:16384,bad==3?2559:2560,
            bad==4?10239:10240,bad==5?3:4,NULL));
        assert(p.failed&&!f.copies&&!f.writes&&!capture(&p));
        assert(lie_qual_ssm_destroy(&p));++cases;
    }
    for(unsigned role=1;role<=6;++role) for(unsigned fault=0;fault<3;++fault) {
        init(&f,&p);
        if(fault==0)f.fail_copy=role;
        if(fault==1)f.fail_drain=role;
        if(fault==2)f.fail_write=role;
        assert(!capture(&p)&&p.failed&&!p.sealed);
        assert(f.copies==role&&f.drains==role);
        assert(f.writes==(fault==2?role:role-1));
        if(fault==1) {
            assert(p.pending&&!lie_qual_ssm_destroy(&p));
            f.fail_drain=0;assert(lie_qual_ssm_retire(&p));
            assert(f.drains==role+1&&!p.pending&&p.failed);
        }
        assert(!capture(&p));assert(lie_qual_ssm_destroy(&p));++cases;
    }
    for(unsigned reenter=1;reenter<=3;++reenter) {
        init(&f,&p);f.reenter=reenter;
        assert(!capture(&p)&&p.failed&&!p.sealed);
        assert(lie_qual_ssm_retire(&p));assert(lie_qual_ssm_destroy(&p));++cases;
    }
    init(&f,&p);live=&f;
    /* Unbound, native failure, ordinary success, repeated later calls. */
    assert(wrapped()&&native_calls==1&&!f.copies);
    lie_qual_ssm_wrap_bind(&p);f.native_ok=false;
    assert(!wrapped()&&native_calls==2&&!f.copies);
    f.native_ok=true;assert(wrapped_mix()&&native_mix_calls==1&&p.mixed==ptr(5));
    assert(wrapped()&&native_calls==3&&p.sealed&&f.copies==6);
    assert(wrapped()&&native_calls==4&&f.copies==6);
    assert(wrapped_mix()&&native_mix_calls==2&&p.sealed); /* Later HC output ignored. */
    lie_qual_ssm_wrap_bind(NULL);assert(lie_qual_ssm_destroy(&p));++cases;
    init(&f,&p);live=&f;f.fail_copy=1;lie_qual_ssm_wrap_bind(&p);
    assert(wrapped_mix()&&native_mix_calls==3);
    /* Preserve success so the actual fused-SSM caller cannot enter its
     * ordinary Dense fallback after a diagnostic-only copy failure. */
    assert(wrapped()&&native_calls==5&&f.copies==1&&f.drains==1&&p.failed&&!p.sealed);
    lie_qual_ssm_wrap_bind(NULL);assert(lie_qual_ssm_destroy(&p));++cases;
    init(&f,&p);live=&f;lie_qual_ssm_wrap_bind(&p);
    /* A missed/repeated producer must not qualify an unrelated projection. */
    assert(!lie_qual_ssm_capture(&p,false,ptr(0),ptr(1),ptr(2),ptr(3),ptr(4),
        2048,16384,2560,10240,4,NULL)&&p.failed&&!f.copies);
    lie_qual_ssm_wrap_bind(NULL);assert(lie_qual_ssm_destroy(&p));++cases;
    init(&f,&p);live=&f;lie_qual_ssm_wrap_bind(&p);
    assert(wrapped_mix()&&native_mix_calls==4);
    assert(wrapped_mix()&&native_mix_calls==5&&p.failed&&!f.copies);
    lie_qual_ssm_wrap_bind(NULL);assert(lie_qual_ssm_destroy(&p));++cases;
    init(&f,&p);
    assert(lie_qual_ssm_mixed(&p,ptr(5),ptr(1),2048,2560,ptr(0)));
    assert(!capture(&p)&&p.failed&&!f.copies); /* Different stream cannot consume the producer. */
    assert(lie_qual_ssm_destroy(&p));++cases;
    printf("SSM passive operand capture: %zu HOST cases; no model/GPU, numerical or quality qualification.\n",cases);
    return 0;
}
