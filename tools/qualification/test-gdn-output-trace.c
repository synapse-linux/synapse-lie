/* SPDX-License-Identifier: MIT */
/* HOST transport fixture: fake device addresses are never dereferenced. */
#include "gdn_output_trace.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qual_go_trace sink;
static lie_qwen_gdn_bindings b;
static unsigned cases,copies,drains,writes,gdn_calls,dense_calls;
static unsigned fail_copy,fail_drain,fail_write,reenter;
static bool native_ok;
static void *stream;
static void *address(unsigned i) {return (void *)(uintptr_t)((size_t)(i+1)*0x10000000);}
extern bool __wrap_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,bool,bool,void *);
extern bool __wrap_lie_hip_qwen_dense_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
extern bool __wrap_lie_hip_qwen_dense_f16_output_variant(bool,const void *,const void *,float *,size_t,size_t,size_t,void *);
static bool arm(void) {return __wrap_lie_hip_qwen_gdn(&b,2048,16,48,128,4,true,true,stream);}
static bool capture(void) {return __wrap_lie_hip_qwen_dense_f16(address(1),b.out_half,address(2),2048,2560,6144,stream);}
static void reentry(void) {
    assert(!lie_qual_go_retire(&sink)&&!lie_qual_go_destroy(&sink));
    assert(!lie_qual_go_capture(&sink,false,address(1),b.out_half,address(2),2048,2560,6144,stream,true));
}
static uint32_t copy(void *ctx,void *to,const void *from,size_t bytes,void *s) {
    (void)ctx;unsigned r=copies++;
    const void *expected[]={address(1),(void *)((uintptr_t)b.out_half+2044u*6144u*2u),
        (void *)((uintptr_t)address(2)+2044u*2560u*4u)};
    assert(r<3&&from==expected[r]&&bytes==lie_qual_go_bytes((enum lie_qual_go_role)r));
    assert(s==stream&&to==sink.scratch);
    unsigned char *p=to;p[0]=p[bytes-1]=(unsigned char)(r+1);
    if(reenter==1)reentry();
    return fail_copy==r+1;
}
static uint32_t drain(void *ctx,void *s) {
    (void)ctx;assert(s==stream);++drains;
    if(reenter==2)reentry();
    return fail_drain==drains;
}
static bool write(void *ctx,enum lie_qual_go_role r,const void *data,size_t bytes) {
    (void)ctx;const unsigned char *p=data;
    assert((unsigned)r==writes++&&copies==drains&&drains==writes);
    assert(bytes==lie_qual_go_bytes(r)&&p[0]==(unsigned)r+1&&p[bytes-1]==(unsigned)r+1);
    if(reenter==3)reentry();
    return fail_write!=(unsigned)r+1;
}
uint32_t hipMemcpyDtoHAsync(void *to,void *from,size_t n,void *s) {return copy(NULL,to,from,n,s);}
uint32_t hipStreamSynchronize(void *s) {return drain(NULL,s);}
bool __real_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *in,uint32_t n,uint32_t kh,
    uint32_t vh,uint32_t d,uint32_t taps,bool split,bool conv,void *s) {
    assert(in==&b&&n==2048&&kh==16&&vh==48&&d==128&&taps==4&&split&&conv&&s==stream);
    ++gdn_calls;return native_ok;
}
bool __real_lie_hip_qwen_dense_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s) {
    assert(w==address(1)&&x==b.out_half&&y==address(2)&&n==2048&&m==2560&&k==6144&&s==stream);
    ++dense_calls;return native_ok;
}
bool __real_lie_hip_qwen_dense_f16_output_variant(bool tile,const void *w,const void *x,
    float *y,size_t n,size_t m,size_t k,void *s) {
    (void)tile;return __real_lie_hip_qwen_dense_f16(w,x,y,n,m,k,s);
}
static void init(void) {
    memset(&sink,0,sizeof sink);memset(&b,0,sizeof b);
    b.out_half=address(0);b.qkv_stride=b.z_stride=16384;b.eps=1e-6f;
    copies=drains=writes=gdn_calls=dense_calls=fail_copy=fail_drain=fail_write=reenter=0;
    native_ok=true;stream=NULL;
    assert(lie_qual_go_init(&sink,copy,drain,write,NULL));
    assert(!lie_qual_go_init(&sink,copy,drain,write,NULL));lie_qual_go_wrap_bind(&sink);++cases;
}
static void finish(void) {
    if(sink.pending) {assert(!lie_qual_go_destroy(&sink));fail_drain=0;assert(lie_qual_go_retire(&sink));}
    assert(lie_qual_go_destroy(&sink));lie_qual_go_wrap_bind(NULL);
}
int main(void) {
    init();assert(capture()&&copies==0);assert(arm()&&capture()&&sink.sealed&&!sink.failed);
    assert(sink.records==3&&sink.bytes_written==16801792u&&gdn_calls==1&&dense_calls==2);
    assert(arm()&&capture()&&copies==3);finish();
    for(unsigned r=1;r<=3;++r)for(unsigned kind=0;kind<3;++kind) {
        init();if(kind==0)fail_copy=r;else if(kind==1)fail_drain=r;else fail_write=r;
        assert(arm()&&capture()&&sink.failed&&!sink.sealed&&dense_calls==1&&copies==r);finish();
    }
    for(unsigned i=1;i<=3;++i) {init();reenter=i;assert(arm()&&capture()&&sink.failed);finish();}
    init();native_ok=false;assert(!arm()&&gdn_calls==1&&sink.failed&&copies==0);finish();
    init();assert(arm());native_ok=false;assert(!capture()&&dense_calls==1&&sink.failed&&copies==0);finish();
    init();assert(arm());assert(__wrap_lie_hip_qwen_dense_f16_output_variant(true,address(1),b.out_half,address(2),2048,2560,6144,stream));
    assert(sink.failed&&copies==0&&dense_calls==1);finish();
    init();stream=address(9);assert(arm()&&capture()&&sink.sealed);finish();
    init();lie_qual_go_wrap_bind(NULL);assert(arm()&&capture()&&!sink.armed&&copies==0);finish();
    for(unsigned i=0;i<9;++i) {
        init();assert(arm());
        assert(!lie_qual_go_capture(&sink,i==0,i==1?NULL:i==2?(void *)(UINTPTR_MAX-1):address(1),
            i==3?address(4):b.out_half,i==4?NULL:address(2),i==5?1:2048,i==6?1:2560,i==7?1:6144,
            i==8?address(8):stream,true));assert(sink.failed&&copies==0);finish();
    }
    init();b.out_half=NULL;assert(arm()&&sink.failed);finish();
    init();b.state_snapshots.rows[6]=address(5);assert(arm()&&sink.failed);finish();
    init();assert(arm()&&arm()&&sink.failed&&gdn_calls==2);finish();
    assert(!lie_qual_go_filename((enum lie_qual_go_role)3)&&!lie_qual_go_bytes((enum lie_qual_go_role)3));
    printf("HOST GDN output transport/lifetime: %u cases PASS; NOT INFERENCE\n",cases);return 0;
}
