/* SPDX-License-Identifier: MIT */
/* Synthetic rows and tensor descriptors only: no model/backend execution. */
#include "activation_frontier_trace.h"
#include "reference_activation_trace.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    float copied[48][40];
    size_t calls;
    bool refuse, reenter;
    lie_qual_activation_trace *trace;
} fixture;
static const lie_qual_activation_geometry geometry={48,8,4,2047,8192};
static bool write_row(void *data,uint32_t layer,enum lie_qual_activation_component role,
                      const float *values,size_t count) {
    fixture *f=data;
    ++f->calls;
    if(f->refuse)return false;
    if(f->reenter) {
        assert(!lie_qual_activation_add(f->trace,layer,role,2047,values,count));
        return true;
    }
    assert(count==(role==LIE_QUAL_ATTN?8u:32u));
    memcpy(f->copied[layer]+(role==LIE_QUAL_ATTN?0:8),values,count*sizeof(float));
    return true;
}
static lie_qual_activation_trace fresh(fixture *f) {
    lie_qual_activation_trace t={0};
    assert(lie_qual_activation_init(&t,&geometry,write_row,f));
    return t;
}
static void complete_and_borrowed_rows(void) {
    fixture f={0};lie_qual_activation_trace t=fresh(&f);
    for(unsigned layer=0;layer<48;++layer) {
        float attention[8],ffn[32];
        for(unsigned i=0;i<8;++i)attention[i]=(float)layer+(float)i/16;
        for(unsigned i=0;i<32;++i)ffn[i]=(float)layer-(float)i/16;
        assert(lie_qual_activation_add(&t,layer,LIE_QUAL_ATTN,2047,attention,8));
        assert(lie_qual_activation_add(&t,layer,LIE_QUAL_FFN,2047,ffn,32));
        memset(attention,0,sizeof(attention));memset(ffn,0,sizeof(ffn));
    }
    assert(lie_qual_activation_finish(&t));
    assert(t.sealed&&!t.failed&&t.rows==96&&t.bytes==7680&&f.calls==96);
    assert(f.copied[47][7]==47+7.0f/16&&f.copied[47][39]==47-31.0f/16);
    float a[8]={0};
    assert(!lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2047,a,8));
    assert(!lie_qual_activation_finish(&t));
}
static void refusals(void) {
    fixture f={0};lie_qual_activation_trace t={0};
    lie_qual_activation_geometry g=geometry;
    assert(!lie_qual_activation_init(NULL,&g,write_row,&f));
    assert(!lie_qual_activation_init(&t,NULL,write_row,&f));
    assert(!lie_qual_activation_init(&t,&g,NULL,&f));
    g.layers=47;assert(!lie_qual_activation_init(&t,&g,write_row,&f));
    g=geometry;g.width=0;assert(!lie_qual_activation_init(&t,&g,write_row,&f));
    g=geometry;g.ffn_branches=17;assert(!lie_qual_activation_init(&t,&g,write_row,&f));
    g=geometry;g.position=UINT64_MAX;assert(!lie_qual_activation_init(&t,&g,write_row,&f));
    g=geometry;g.max_bytes=7679;assert(!lie_qual_activation_init(&t,&g,write_row,&f));
    g=geometry;g.max_bytes=UINT64_MAX;assert(!lie_qual_activation_init(&t,&g,write_row,&f));
    float values[32]={0};
    t=fresh(&f);assert(!lie_qual_activation_add(&t,48,LIE_QUAL_ATTN,2047,values,8));
    t=fresh(&f);assert(!lie_qual_activation_add(&t,0,3,2047,values,8));
    t=fresh(&f);assert(!lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2046,values,8));
    t=fresh(&f);assert(!lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2047,values,9));
    t=fresh(&f);assert(!lie_qual_activation_add(&t,0,LIE_QUAL_FFN,2047,values,8));
    t=fresh(&f);assert(!lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2047,NULL,8));
    t=fresh(&f);values[0]=NAN;assert(!lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2047,values,8));
    values[0]=0;t=fresh(&f);
    assert(lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2047,values,8));
    assert(!lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2047,values,8)&&t.failed);
    t=fresh(&f);assert(!lie_qual_activation_finish(&t)&&t.failed);
    t=fresh(&f);f.refuse=true;
    assert(!lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2047,values,8)&&t.rows==0);
    f.refuse=false;f.reenter=true;t=fresh(&f);f.trace=&t;
    assert(!lie_qual_activation_add(&t,0,LIE_QUAL_ATTN,2047,values,8)&&t.failed&&t.rows==0);
    char name[64];assert(lie_qual_activation_filename(name,sizeof(name),47,LIE_QUAL_FFN));
    assert(!strcmp(name,"activation-47-ffn.f32"));
    assert(!lie_qual_activation_filename(name,2,0,LIE_QUAL_ATTN));
    assert(!lie_qual_activation_filename(name,sizeof(name),48,LIE_QUAL_ATTN));
    assert(!lie_qual_activation_filename(name,sizeof(name),0,4));
}
static struct ggml_tensor tensor(const char *name,bool ffn,bool gathered) {
    struct ggml_tensor t={.type=GGML_TYPE_F32};
    snprintf(t.name,sizeof(t.name),"%s",name);
    t.ne[0]=8;t.ne[1]=ffn?4:2048;t.ne[2]=ffn?(gathered?1:2048):1;t.ne[3]=1;
    t.nb[0]=4;
    for(unsigned i=1;i<4;++i)t.nb[i]=t.nb[i-1]*(size_t)t.ne[i-1];
    return t;
}
static void slices_and_device_refusal(void) {
    lie_qual_reference_slice row;
    struct ggml_tensor t=tensor("linear_attn_out-0",false,false);
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_SELECT);
    assert(row.layer==0&&row.component==LIE_QUAL_ATTN&&row.offset==2047*8*4&&row.bytes==32);
    t=tensor("attn_output-3",false,false);
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_SELECT);
    t=tensor("attn_output-0",false,false);
    t.ne[0]=128;t.ne[1]=48;t.ne[2]=2048;t.ne[3]=1;
    t.nb[0]=4;t.nb[1]=128*4;t.nb[2]=128*48*4;t.nb[3]=128*48*2048*4;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_IGNORE);
    t.ne[0]=127;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    t=tensor("l_last-0",true,false);
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_SELECT);
    assert(row.component==LIE_QUAL_FFN&&row.offset==2047*32*4&&row.bytes==128);
    t=tensor("l_last-47",true,true);
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_SELECT&&row.offset==0);
    t=tensor("l_last-46",true,true);
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    t=tensor("mtp_attn_out-0",false,false);
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_IGNORE);
    struct ggml_tensor original=tensor("linear_attn_out-0",false,false);
    t=tensor("linear_attn_out-0 (reshaped)",false,false);t.op=GGML_OP_RESHAPE;t.view_src=&original;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_IGNORE);
    t.op=GGML_OP_NONE;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    t=tensor("linear_attn_out-0 (reshaped) (view)",false,false);t.op=GGML_OP_VIEW;t.view_src=&original;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_IGNORE);
    for(unsigned i=0;i<5;++i) {
        const char *bad[]={"l_last-48","l_last-00","l_last-0-tail","l_last-","l_last--1"};
        t=tensor(bad[i],true,false);
        assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    }
    t=tensor("l_last-0",true,false);t.type=GGML_TYPE_F16;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    t=tensor("l_last-0",true,false);t.nb[1]+=4;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    t=tensor("l_last-0",true,false);t.nb[2]=SIZE_MAX;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    t=tensor("linear_attn_out-0",false,false);t.ne[2]=2;
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    t=tensor("linear_attn_out-0",false,false);memset(t.name,'x',sizeof(t.name));
    assert(lie_qual_reference_activation_slice(&t,&geometry,2048,&row)==LIE_QUAL_INVALID);
    fixture f={0};lie_qual_activation_trace sink=fresh(&f);lie_qual_reference_trace trace={0};
    assert(lie_qual_reference_trace_init(&trace,&sink));
    t=tensor("linear_attn_out-0",false,false);
    assert(!lie_qual_reference_trace_callback(&t,true,&trace));
    assert(lie_qual_reference_trace_callback(&t,false,&trace));
    assert(lie_qual_reference_trace_batch(&trace,0,2048));assert(lie_qual_reference_trace_callback(&t,true,&trace));
    /* A missing device buffer must fail before any read; no CPU graph runs. */
    assert(!lie_qual_reference_trace_callback(&t,false,&trace)&&trace.failed&&sink.rows==0);
    assert(trace.failure.reason==LIE_QUAL_TRACE_BAD_BUFFER&&trace.failure.endpoint==1&&
           trace.failure.shape[0]==8&&trace.failure.shape[1]==2048&&trace.failure.canonical_name);
    lie_qual_reference_trace_destroy(&trace);assert(!trace.row&&!trace.sink);
}
static void later_batch_tail(void) {
    lie_qual_activation_geometry g=geometry;g.position=31183;
    lie_qual_reference_slice row;
    struct ggml_tensor t=tensor("linear_attn_out-0",false,false);
    t.ne[1]=464;t.nb[2]=t.nb[3]=464*32;
    assert(lie_qual_reference_activation_slice(&t,&g,464,&row)==LIE_QUAL_SELECT);
    assert(row.offset==463*32);
    /* The prefix length is not the physical number of rows in this graph. */
    assert(lie_qual_reference_activation_slice(&t,&g,31184,&row)==LIE_QUAL_INVALID);
    assert(lie_qual_reference_activation_slice(&t,&g,0,&row)==LIE_QUAL_INVALID);
    t=tensor("l_last-7",true,false);t.ne[2]=464;t.nb[3]=464*128;
    assert(lie_qual_reference_activation_slice(&t,&g,464,&row)==LIE_QUAL_SELECT);
    assert(row.offset==463*128);
    t.ne[2]=1;t.nb[3]=128;
    assert(lie_qual_reference_activation_slice(&t,&g,1,&row)==LIE_QUAL_SELECT&&row.offset==0);
    assert(lie_qual_reference_activation_slice(&t,&g,464,&row)==LIE_QUAL_INVALID);
    t=tensor("l_last-47",true,true);
    assert(lie_qual_reference_activation_slice(&t,&g,464,&row)==LIE_QUAL_SELECT&&row.offset==0);
    fixture f={0};lie_qual_activation_trace sink={0};lie_qual_reference_trace trace={0};
    assert(lie_qual_activation_init(&sink,&g,write_row,&f));
    assert(lie_qual_reference_trace_init(&trace,&sink));
    assert(lie_qual_reference_trace_batch(&trace,0,2048)&&!trace.active);
    assert(lie_qual_reference_trace_batch(&trace,28672,2048)&&!trace.active);
    assert(!lie_qual_reference_trace_batch(&trace,30720,465));
    assert(!lie_qual_reference_trace_batch(&trace,0,0));
    assert(!lie_qual_reference_trace_batch(&trace,UINT64_MAX,1));
    assert(lie_qual_reference_trace_batch(&trace,30720,464)&&trace.active&&trace.batch_rows==464);
    assert(!lie_qual_reference_trace_batch(&trace,30720,464));
    trace.active=false;
    assert(lie_qual_reference_trace_batch(&trace,31183,1)&&trace.active&&trace.batch_rows==1);
    trace.active=false;sink.sealed=true;
    assert(lie_qual_reference_trace_batch(&trace,31183,1)&&!trace.active);
    lie_qual_reference_trace_destroy(&trace);
}
int main(void) {
    complete_and_borrowed_rows();refusals();slices_and_device_refusal();later_batch_tail();
    puts("Synthetic activation trace contracts passed; no model or GPU execution.");
    return 0;
}
