/* SPDX-License-Identifier: MIT */
/* Device-free integration contract. GPU functions below are recording stubs;
 * this checks borrowed loans and failure propagation, never numerical speed. */
#include "lie/hip_qwen_attention_tagged_model.h"
#include "lie/hip_qwen_attention.h"
#include "attention-query-group.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(void*)==8,"Qualified retained ABI requires a 64-bit host");
_Static_assert(sizeof(lie_qwen_attention_view)==112,"Retained descriptor size");
_Static_assert(_Alignof(lie_qwen_attention_view)==8,"Retained descriptor alignment");
_Static_assert(offsetof(lie_qwen_attention_view,rows)==96,"Retained rows offset");
_Static_assert(offsetof(lie_qwen_attention_view,start_pos)==100,"Retained start offset");
_Static_assert(offsetof(lie_qwen_attention_view,mask_words)==104,"Retained mask offset");
_Static_assert(offsetof(lie_qwen_attention_view,last_only)==108,"Retained tail offset");
_Static_assert(sizeof(lie_qwen_attention_view_plan)==60,"Retained plan size");
_Static_assert(_Alignof(lie_qwen_attention_view_plan)==4,"Retained plan alignment");
_Static_assert(_Generic((lie_qwen_attention_view*)0,
    lie_diag_attention_query_group_view*:1,default:0),"One descriptor type");

static unsigned checks,accepted,refused,failures;
#define CHECK(x) do{++checks;assert(x);}while(0)
static bool residency_ok,native_ok;
static int candidate_code;
static char calls[4];
static unsigned count;
static lie_qwen_attention_view expected;
static void *expected_stream;
static void record(char c){CHECK(count<sizeof(calls));calls[count++]=c;}
static void reset(const lie_qwen_attention_view *v,void *stream){
    memset(calls,0,sizeof(calls));count=0;residency_ok=true;native_ok=true;
    candidate_code=0;expected_stream=stream;if(v)expected=*v;
}
bool lie_hip_qwen_attention_tagged_resident(bool late){CHECK(late==(expected.start_pos>=65536));record('R');return residency_ok;}
int lie_diag_attention_qk_tagged_submit(const lie_qwen_attention_view *v,void *stream){
    record('C');CHECK(stream==expected_stream);CHECK(!memcmp(v,&expected,sizeof(*v)));
    return candidate_code;
}
bool lie_hip_qwen_attention_wmma(const float *q,const float *gate,const void *k,
        const void *v,const uint32_t *mask,uint32_t words,float *out,
        uint32_t rows,uint32_t start,uint32_t heads,uint32_t kvheads,uint32_t d,
        uint32_t ratio,void *stream,bool last,lie_attention_refusal *refusal){
    record('N');CHECK(q==expected.q&&gate==expected.gate&&k==expected.k&&v==expected.v);
    CHECK(mask==expected.mask&&words==expected.mask_words&&out==expected.out);
    CHECK(rows==expected.rows&&start==expected.start_pos&&last==expected.last_only);
    CHECK(heads==24&&kvheads==2&&d==256&&ratio==4);
    CHECK(stream==expected_stream&&refusal==NULL);return native_ok;
}
static lie_qwen_attention_model_request request(uint32_t start){
    return (lie_qwen_attention_model_request){
        .rows=2048,.start_pos=start,.heads=24,.kv_heads=2,.head_dim=256,.ratio=4,
        .mask_words=2050,.scratch_rows=2048,.context_capacity=262144,
        .sparse=true,.last_only=false,.ordinary_prefill=true};
}
static lie_qwen_attention_view view(const lie_qwen_attention_model_request *r){
    size_t query=(size_t)r->rows*24*256*sizeof(float);
    size_t kv=((size_t)r->start_pos+r->rows)*2*256*2;
    return (lie_qwen_attention_view){
        .q=(const float*)UINT64_C(0x1000000000),
        .gate=(const float*)UINT64_C(0x2000000000),
        .k=(const void*)UINT64_C(0x3000000000),.v=(const void*)UINT64_C(0x4000000000),
        .mask=(const uint32_t*)UINT64_C(0x5000000000),.out=(float*)UINT64_C(0x6000000000),
        .q_bytes=query,.gate_bytes=query,.k_bytes=kv,.v_bytes=kv,
        .mask_bytes=(size_t)r->rows*r->mask_words*4,.out_bytes=query,
        .rows=r->rows,.start_pos=r->start_pos,.mask_words=r->mask_words,
        .last_only=r->last_only};
}
static void reject(const lie_qwen_attention_model_request *r,const lie_qwen_attention_view *v){
    for(unsigned arm=0;arm<2;++arm){
        reset(v,NULL);CHECK(!lie_qwen_attention_tagged_model_submit(r,v,arm!=0,NULL));
        CHECK(count==0);++refused;
    }
    reset(v,NULL);CHECK(!lie_qwen_attention_tagged_model_submit_automatic(r,v,NULL));
    CHECK(count==0);++refused;
}
static void reject_request(lie_qwen_attention_model_request r){
    lie_qwen_attention_model_request original=request(65536);
    lie_qwen_attention_view v=view(&original);
    CHECK(!lie_qwen_attention_tagged_model_eligible(&r));reject(&r,&v);
}
int main(void){
    const uint32_t starts[]={0,1,6144,65535,65536,65537,129024,260096};
    const uint32_t pitches[]={2048,2050};
    for(unsigned s=0;s<sizeof(starts)/sizeof(starts[0]);++s)for(unsigned p=0;p<2;++p)
      for(unsigned gate=0;gate<2;++gate)for(unsigned stream=0;stream<2;++stream)
        for(unsigned arm=0;arm<2;++arm){
            lie_qwen_attention_model_request r=request(starts[s]);r.mask_words=pitches[p];
            lie_qwen_attention_view v=view(&r);if(!gate){v.gate=NULL;v.gate_bytes=0;}
            lie_qwen_attention_view saved=v;void *handle=stream?(void*)(uintptr_t)0x123400:NULL;
            reset(&v,handle);CHECK(lie_qwen_attention_tagged_model_eligible(&r));
            CHECK(lie_qwen_attention_tagged_model_submit(&r,&v,arm!=0,handle));
            CHECK(count==2&&calls[0]=='R'&&calls[1]==(arm?'C':'N'));
            CHECK(!memcmp(&v,&saved,sizeof(v)));++accepted;
            lie_qwen_attention_view_plan a,b;
            CHECK(lie_qwen_attention_view_plan_make(&v,4,&a));
            CHECK(lie_diag_attention_query_group_plan_make(&v,4,&b));
            CHECK(!memcmp(&a,&b,sizeof(a)));CHECK(a.native.late_v==(starts[s]>=65536)&&a.native.mask_capacity==2048);
            reset(&v,handle);native_ok=false;
#if LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT
            CHECK(lie_qwen_attention_tagged_model_submit_automatic(&r,&v,handle));
            CHECK(count==2&&calls[0]=='R'&&calls[1]=='C');++accepted;
#else
            CHECK(!lie_qwen_attention_tagged_model_submit_automatic(&r,&v,handle));
            CHECK(count==0);
#endif
        }
    lie_qwen_attention_model_request r=request(65536),bad;
    lie_qwen_attention_view v=view(&r),changed;
    reject(NULL,&v);reject(&r,NULL);
#define BAD_REQUEST(field,value) do{bad=r;bad.field=(value);reject_request(bad);}while(0)
    BAD_REQUEST(ordinary_prefill,false);BAD_REQUEST(sparse,false);BAD_REQUEST(last_only,true);
    const uint32_t rows[]={0,1,2,4,16,128,2047,2049,UINT32_MAX};
    for(unsigned i=0;i<sizeof(rows)/sizeof(rows[0]);++i)BAD_REQUEST(rows,rows[i]);
    BAD_REQUEST(start_pos,260097);BAD_REQUEST(start_pos,UINT32_MAX);
    BAD_REQUEST(scratch_rows,2047);BAD_REQUEST(context_capacity,65535);
    BAD_REQUEST(context_capacity,67583);BAD_REQUEST(heads,12);BAD_REQUEST(kv_heads,1);
    BAD_REQUEST(head_dim,128);BAD_REQUEST(ratio,1);BAD_REQUEST(mask_words,0);
    BAD_REQUEST(mask_words,527);BAD_REQUEST(mask_words,2051);BAD_REQUEST(mask_words,UINT32_MAX);
    /* The first exact late-V prefix needs 528 words; storage capacity stays 2048. */
    bad=r;bad.mask_words=528;changed=view(&bad);reset(&changed,NULL);
    CHECK(lie_qwen_attention_tagged_model_submit(&bad,&changed,true,NULL));++accepted;
#define BAD_VIEW(field,value) do{changed=v;changed.field=(value);reject(&r,&changed);}while(0)
    BAD_VIEW(rows,2047);BAD_VIEW(start_pos,65537);BAD_VIEW(mask_words,2048);BAD_VIEW(last_only,true);
    BAD_VIEW(q,NULL);BAD_VIEW(k,NULL);BAD_VIEW(v,NULL);BAD_VIEW(out,NULL);BAD_VIEW(mask,NULL);
    BAD_VIEW(q_bytes,v.q_bytes-1);BAD_VIEW(gate_bytes,v.gate_bytes-1);
    BAD_VIEW(k_bytes,v.k_bytes-1);BAD_VIEW(v_bytes,v.v_bytes-1);
    BAD_VIEW(mask_bytes,v.mask_bytes-1);BAD_VIEW(out_bytes,v.out_bytes-1);
    BAD_VIEW(q,(const float*)((uintptr_t)v.q+4));BAD_VIEW(k,(const void*)((uintptr_t)v.k+2));
    BAD_VIEW(out,(float*)v.q);BAD_VIEW(out,(float*)v.k);BAD_VIEW(out,(float*)v.mask);
    BAD_VIEW(out,(float*)&changed);BAD_VIEW(q,(const float*)(UINTPTR_MAX-15));
    changed=v;changed.gate=NULL;reject(&r,&changed);
    for(unsigned arm=0;arm<2;++arm){
        reset(&v,NULL);residency_ok=false;
        CHECK(!lie_qwen_attention_tagged_model_submit(&r,&v,arm!=0,NULL));
        CHECK(count==1&&calls[0]=='R');++failures;
        reset(&v,NULL);native_ok=false;candidate_code=17;
        CHECK(!lie_qwen_attention_tagged_model_submit(&r,&v,arm!=0,NULL));
        CHECK(count==2&&calls[0]=='R'&&calls[1]==(arm?'C':'N'));++failures;
    }
#if LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT
    reset(&v,NULL);residency_ok=false;
    CHECK(!lie_qwen_attention_tagged_model_submit_automatic(&r,&v,NULL));
    CHECK(count==1&&calls[0]=='R');++failures;
    reset(&v,NULL);candidate_code=-3;
    CHECK(!lie_qwen_attention_tagged_model_submit_automatic(&r,&v,NULL));
    CHECK(count==2&&calls[0]=='R'&&calls[1]=='C');++failures;
#endif
    printf("attention model integration: %u checks, %u accepted, %u refused, %u sticky failures; GPU/model used: false\n",
        checks,accepted,refused,failures);
    return 0;
}
