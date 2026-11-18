/* SPDX-License-Identifier: MIT */
/* HOST-only transport fixture. Fake device addresses are not dereferenced. */
#include "hc_combine_trace.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qual_hc_trace p;
static lie_qwen_gdn_bindings b;
static unsigned cases,copies,drains,writes,combines,fail_copy,fail_drain,fail_write,reenter;
static bool native_ok;
static void *stream;
static void *addr(unsigned i){return (void *)(uintptr_t)((size_t)(i+1)*0x10000000);}
extern bool __wrap_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,bool,bool,void *);
extern bool __wrap_lie_hip_qwen_dense_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
extern bool __wrap_lie_hip_qwen_hc_combine_f32_half(float *,const float *,const float *,uint32_t,const float *,float *,void *,uint32_t,uint32_t,uint32_t,float,void *);
static bool before(void){return lie_qual_hc_before(&p,addr(2),addr(1),addr(3),3,addr(4),addr(5),addr(6),2048,2560,4,1e-6f,stream);}
static bool invoke(void){return __wrap_lie_hip_qwen_hc_combine_f32_half(addr(2),addr(1),addr(3),3,addr(4),addr(5),addr(6),2048,2560,4,1e-6f,stream);}
static void reentry(void){
    assert(!lie_qual_hc_retire(&p)&&!lie_qual_hc_destroy(&p));assert(!before());
}
static uint32_t copy(void *ctx,void *to,const void *from,size_t n,void *s){
    (void)ctx;unsigned r=copies++;
    const unsigned bases[]={2,1,3,4,2,5,6};
    const size_t offsets[]={2044u*10240u*4u,2044u*2560u*4u,2044u*12u*4u,0,
        2044u*10240u*4u,2044u*10240u*4u,2044u*10240u*2u};
    assert(r<7&&s==stream&&to==p.scratch&&n==lie_qual_hc_bytes((enum lie_qual_hc_role)r));
    assert((uintptr_t)from==(uintptr_t)addr(bases[r])+offsets[r]);
    assert(combines==(r>=4?1u:0u));
    unsigned char *v=to;v[0]=v[n-1]=(unsigned char)(r+1);
    if(reenter==1)reentry();
    return fail_copy==r+1;
}
static uint32_t drain(void *ctx,void *s){
    (void)ctx;assert(s==stream);++drains;
    if(reenter==2)reentry();
    return fail_drain==drains;
}
static bool write(void *ctx,enum lie_qual_hc_role r,const void *data,size_t n){
    (void)ctx;const unsigned char *v=data;
    assert((unsigned)r==writes++&&copies==drains&&drains==writes);
    assert(n==lie_qual_hc_bytes(r)&&v[0]==(unsigned)r+1&&v[n-1]==(unsigned)r+1);
    if(reenter==3)reentry();
    return fail_write!=(unsigned)r+1;
}
uint32_t hipMemcpyDtoHAsync(void *to,void *from,size_t n,void *s){return copy(NULL,to,from,n,s);}
uint32_t hipStreamSynchronize(void *s){return drain(NULL,s);}
bool __real_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *q,uint32_t n,uint32_t kh,
    uint32_t vh,uint32_t dim,uint32_t taps,bool split,bool conv,void *s){
    assert(q==&b&&n==2048&&kh==16&&vh==48&&dim==128&&taps==4&&split&&conv&&s==stream);return native_ok;
}
bool __real_lie_hip_qwen_dense_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    assert(w==addr(7)&&x==b.out_half&&y==addr(1)&&n==2048&&m==2560&&k==6144&&s==stream);return native_ok;
}
bool __real_lie_hip_qwen_dense_f16_output_variant(bool tile,const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    (void)tile;return __real_lie_hip_qwen_dense_f16(w,x,y,n,m,k,s);
}
bool __real_lie_hip_qwen_hc_combine_f32_half(float *res,const float *block,const float *inject,
    uint32_t parts,const float *gamma,float *normal,void *half,uint32_t n,uint32_t hidden,uint32_t streams,float eps,void *s){
    assert(res==addr(2)&&block==addr(1)&&inject==addr(3)&&parts==3&&gamma==addr(4)&&normal==addr(5)&&half==addr(6));
    assert(n==2048&&hidden==2560&&streams==4&&eps==1e-6f&&s==stream);++combines;return native_ok;
}
static void init(void){
    memset(&p,0,sizeof p);memset(&b,0,sizeof b);
    b.out_half=addr(0);b.qkv_stride=b.z_stride=16384;b.eps=1e-6f;
    copies=drains=writes=combines=fail_copy=fail_drain=fail_write=reenter=0;
    native_ok=true;stream=NULL;
    assert(lie_qual_hc_init(&p,copy,drain,write,NULL));assert(!lie_qual_hc_init(&p,copy,drain,write,NULL));
    lie_qual_hc_wrap_bind(&p);++cases;
}
static bool gdn(void){return __wrap_lie_hip_qwen_gdn(&b,2048,16,48,128,4,true,true,stream);}
static bool dense(void){return __wrap_lie_hip_qwen_dense_f16(addr(7),b.out_half,addr(1),2048,2560,6144,stream);}
static void arm(void){assert(gdn()&&dense()&&p.phase==2&&!p.failed);}
static void finish(void){
    if(p.pending){assert(!lie_qual_hc_destroy(&p));fail_drain=0;assert(lie_qual_hc_retire(&p));}
    assert(lie_qual_hc_destroy(&p));lie_qual_hc_wrap_bind(NULL);
}
int main(void){
    init();arm();assert(invoke()&&p.sealed&&!p.failed&&p.records==7&&p.bytes_written==655552);
    assert(gdn()&&dense()&&invoke()&&copies==7);finish();
    for(unsigned r=1;r<=7;++r)for(unsigned kind=0;kind<3;++kind){
        init();arm();if(kind==0)fail_copy=r;else if(kind==1)fail_drain=r;else fail_write=r;
        assert(invoke()&&p.failed&&!p.sealed&&combines==1&&copies==r);finish();
    }
    for(unsigned i=1;i<=3;++i){init();arm();reenter=i;assert(invoke()&&p.failed&&combines==1);finish();}
    init();assert(invoke()&&dense()&&copies==0&&p.phase==0);finish();
    init();lie_qual_hc_wrap_bind(NULL);assert(gdn()&&dense()&&invoke()&&copies==0);finish();
    init();stream=addr(9);arm();assert(invoke()&&p.sealed);finish();
    init();native_ok=false;assert(!gdn()&&p.failed&&copies==0);finish();
    init();assert(gdn());native_ok=false;assert(!dense()&&p.failed&&copies==0);finish();
    init();arm();native_ok=false;assert(!invoke()&&p.failed&&copies==4&&combines==1);finish();
    init();assert(gdn());assert(invoke()&&p.failed&&copies==0);finish();
    init();arm();assert(dense()&&p.failed&&copies==0);finish();
    init();assert(gdn()&&gdn()&&p.failed);finish();
    for(unsigned i=0;i<13;++i){
        init();arm();
        assert(!lie_qual_hc_before(&p,i==0?NULL:i==1?(void *)(UINTPTR_MAX-1):addr(2),
            i==2?addr(8):addr(1),i==3?NULL:addr(3),i==4?1:3,i==5?NULL:addr(4),
            i==6?NULL:addr(5),i==7?NULL:addr(6),i==8?1:2048,i==9?1:2560,
            i==10?1:4,i==11?0:1e-6f,i==12?addr(9):stream));
        assert(p.failed&&copies==0);finish();
    }
    init();b.state_snapshots.rows[6]=addr(8);assert(gdn()&&p.failed);finish();
    init();assert(gdn());assert(!lie_qual_hc_dense(&p,true,b.out_half,addr(1),2048,2560,6144,stream,true));finish();
    assert(!lie_qual_hc_bytes((enum lie_qual_hc_role)7)&&!lie_qual_hc_filename((enum lie_qual_hc_role)7));
    printf("HOST HC combine transport/lifetime: %u cases PASS; NOT INFERENCE\n",cases);return 0;
}
