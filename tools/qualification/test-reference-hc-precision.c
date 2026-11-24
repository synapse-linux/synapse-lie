/* SPDX-License-Identifier: MIT */
/* CPU-only synthetic ELF/interposition/metadata fixtures. No matrix arithmetic. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    void *handle,*c;const void *alpha,*a,*b,*beta;
    int32_t ta,tb,m,n,k,at,lda,bt,ldb,ct,ldc,compute,algo,status;
} fake_call;
int32_t hipblasGemmEx(void *,int32_t,int32_t,int32_t,int32_t,int32_t,const void *,const void *,int32_t,int32_t,const void *,int32_t,int32_t,const void *,void *,int32_t,int32_t,int32_t,int32_t);
int32_t hipblasSgemm(void *,int32_t,int32_t,int32_t,int32_t,int32_t,const float *,const float *,int32_t,const float *,int32_t,const float *,float *,int32_t);
void fake_expect(const fake_call *);
unsigned fake_calls(void);
int32_t fake_dispatch(const fake_call *,bool);
#if defined(LIE_HC_FAKE_PROVIDER)
static fake_call expected;
static unsigned calls;
void fake_expect(const fake_call *p){expected=*p;calls=0;}
unsigned fake_calls(void){return calls;}
#define CHECK(f,v) assert(expected.f==(v))
int32_t hipblasGemmEx(void *h,int32_t ta,int32_t tb,int32_t m,int32_t n,int32_t k,
    const void *alpha,const void *a,int32_t at,int32_t lda,const void *b,int32_t bt,int32_t ldb,
    const void *beta,void *c,int32_t ct,int32_t ldc,int32_t compute,int32_t algo){
    CHECK(handle,h);CHECK(ta,ta);CHECK(tb,tb);CHECK(m,m);CHECK(n,n);CHECK(k,k);
    CHECK(alpha,alpha);CHECK(a,a);CHECK(at,at);CHECK(lda,lda);CHECK(b,b);CHECK(bt,bt);
    CHECK(ldb,ldb);CHECK(beta,beta);CHECK(c,c);CHECK(ct,ct);CHECK(ldc,ldc);CHECK(compute,compute);CHECK(algo,algo);
    ++calls;return expected.status;
}
int32_t hipblasSgemm(void *h,int32_t ta,int32_t tb,int32_t m,int32_t n,int32_t k,
    const float *alpha,const float *a,int32_t lda,const float *b,int32_t ldb,const float *beta,float *c,int32_t ldc){
    CHECK(handle,h);CHECK(ta,ta);CHECK(tb,tb);CHECK(m,m);CHECK(n,n);CHECK(k,k);
    CHECK(alpha,alpha);CHECK(a,a);CHECK(lda,lda);CHECK(b,b);CHECK(ldb,ldb);CHECK(beta,beta);CHECK(c,c);CHECK(ldc,ldc);
    ++calls;return expected.status;
}
#undef CHECK
#elif defined(LIE_HC_FAKE_CONSUMER)
int32_t fake_dispatch(const fake_call *p,bool ex){
    return ex?hipblasGemmEx(p->handle,p->ta,p->tb,p->m,p->n,p->k,p->alpha,p->a,p->at,p->lda,
        p->b,p->bt,p->ldb,p->beta,p->c,p->ct,p->ldc,p->compute,p->algo):
        hipblasSgemm(p->handle,p->ta,p->tb,p->m,p->n,p->k,p->alpha,p->a,p->lda,p->b,p->ldb,p->beta,p->c,p->ldc);
}
#else
#include "reference_hc_precision.h"
#include <math.h>
#include <stdio.h>
static void interposition(void){
    float a,b,c,alpha,beta;int handle;lie_qual_hc_blas_note note={0};
    fake_call p={.handle=&handle,.c=&c,.alpha=&alpha,.a=&a,.b=&b,.beta=&beta,
        .ta=112,.tb=111,.m=320,.n=2048,.k=10240,.at=2,.lda=10240,.bt=2,.ldb=10240,
        .ct=2,.ldc=320,.compute=0,.algo=160};
    assert(!lie_qual_hc_blas_finish(&note));
    for(unsigned mode=0;mode<3;++mode){
        bool ex=mode!=1;p.status=mode==2?5:0;
        assert(lie_qual_hc_blas_begin());assert(!lie_qual_hc_blas_begin());
        p.m=319;fake_expect(&p);assert(fake_dispatch(&p,ex)==p.status&&fake_calls()==1);
        assert(!lie_qual_hc_blas_finish(&note));
        p.m=320;fake_expect(&p);assert(fake_dispatch(&p,ex)==p.status&&fake_calls()==1);
        assert(lie_qual_hc_blas_finish(&note)==(p.status==0));
        assert(note.source==(ex?1:2)&&note.status==p.status&&note.trans_a==112&&note.trans_b==111);
        assert(note.m==320&&note.n==2048&&note.k==10240&&note.lda==10240&&note.ldb==10240&&note.ldc==320);
        assert(note.a_type==(ex?2:0)&&note.b_type==(ex?2:0)&&note.c_type==(ex?2:0));
        assert(note.compute_type==(ex?0:2)&&note.algorithm==(ex?160:-1));
        fake_expect(&p);assert(fake_dispatch(&p,ex)==p.status&&fake_calls()==1);
        assert(!lie_qual_hc_blas_finish(&note));
    }
    assert(lie_qual_hc_blas_begin());lie_qual_hc_blas_cancel();assert(!lie_qual_hc_blas_finish(&note));
    assert(lie_qual_hc_blas_begin());lie_qual_hc_blas_cancel();
}
static struct ggml_tensor tensor(const char *name,int64_t k,int64_t n){
    struct ggml_tensor t={0};snprintf(t.name,sizeof(t.name),"%s",name);t.type=GGML_TYPE_F32;
    t.ne[0]=k;t.ne[1]=n;t.ne[2]=t.ne[3]=1;t.nb[0]=4;t.nb[1]=(size_t)k*4;
    t.nb[2]=(size_t)n*t.nb[1];t.nb[3]=t.nb[2];return t;
}
static unsigned writes;static bool reject,reenter;
static bool writer(void *c,enum lie_qual_reference_hc_role r,const float *x,size_t n){
    lie_qual_reference_hc *p=c;assert(n==320&&r==(enum lie_qual_reference_hc_role)writes);
    for(size_t i=0;i<n;++i)assert(x[i]==4);
    ++writes;if(reenter)assert(!lie_qual_reference_hc_add(p,r,x,n));return !reject;
}
static void metadata_and_writes(void){
    lie_qual_layer0_trace sink={.rows=2};lie_qual_layer0_reference base={.sink=&sink,.active=true};
    lie_qual_reference_hc p={.base=&base,.write=writer};p.context=&p;
    struct ggml_tensor w=tensor("blk.0.hc_attn_down.weight",10240,320),x=tensor("hc_norm-0",10240,2048),raw=tensor("raw",320,2048);
    w.type=GGML_TYPE_F16;w.nb[0]=2;w.nb[1]=10240*2;w.nb[2]=w.nb[3]=320*w.nb[1];
    raw.op=GGML_OP_MUL_MAT;raw.src[0]=&w;raw.src[1]=&x;
    assert(lie_qual_reference_hc_select(&raw,&p)==1);
    assert(lie_qual_reference_hc_callback(&raw,true,&p));assert(p.armed);
    assert(lie_qual_reference_hc_callback(&raw,true,&p));lie_qual_hc_blas_cancel();p.armed=false;
    w.type=GGML_TYPE_F32;assert(lie_qual_reference_hc_select(&raw,&p)==-1);w.type=GGML_TYPE_F16;
    raw.nb[1]+=4;assert(lie_qual_reference_hc_select(&raw,&p)==-1);raw.nb[1]-=4;
    float row[320];for(size_t i=0;i<320;++i)row[i]=4;
    writes=0;assert(lie_qual_reference_hc_add(&p,LIE_QUAL_REF_HC_RAW,row,320));
    p.raw_tensor=&raw;struct ggml_tensor scale=tensor("scale",320,2048);scale.op=GGML_OP_SCALE;scale.src[0]=&raw;
    float factor=.25f;memcpy(scale.op_params,&factor,4);assert(lie_qual_reference_hc_select(&scale,&p)==2);
    factor=.5f;memcpy(scale.op_params,&factor,4);assert(lie_qual_reference_hc_select(&scale,&p)==-1);
    factor=.25f;memcpy(scale.op_params,&factor,4);
    assert(lie_qual_reference_hc_add(&p,LIE_QUAL_REF_HC_SCALED,row,320)&&p.rows==2&&writes==2);
    assert(lie_qual_reference_hc_select(&raw,&p)==0);
    for(unsigned mode=0;mode<5;++mode){
        base.failed=false;p=(lie_qual_reference_hc){.base=&base,.write=writer,.context=&p};writes=0;
        reject=mode==0;reenter=mode==1;
        if(mode==2)row[9]=NAN;
        assert(!lie_qual_reference_hc_add(&p,mode==3?LIE_QUAL_REF_HC_SCALED:LIE_QUAL_REF_HC_RAW,row,mode==4?319:320));
        assert(p.failed&&base.failed);row[9]=4;
    }
    reject=reenter=false;
    assert(!lie_qual_reference_hc_filename((enum lie_qual_reference_hc_role)2));
}
int main(void){interposition();metadata_and_writes();puts("Synthetic HC BLAS/metadata checks passed; NOT-INFERENCE.");return 0;}
#endif
