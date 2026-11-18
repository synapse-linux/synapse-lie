/* SPDX-License-Identifier: MIT */
#include "hc_ffn_trace.h"
#include <stdlib.h>
#include <string.h>
static const size_t sizes[]={6553600,327680,20480,20480,10240,6553600,
    655360,163840,163840,81920,46080,768};
size_t lie_qual_ffn_bytes(enum lie_qual_ffn_role r){
    return (unsigned)r<LIE_QUAL_FFN_COUNT?sizes[r]:0;
}
const char *lie_qual_ffn_filename(enum lie_qual_ffn_role r){
    static const char *const names[]={"ffn-down-weights.f16","ffn-down-input-last16.f16",
        "ffn-down-last16.f32","ffn-silu-last16.f32","ffn-low-last16.f16",
        "ffn-up-weights.f16","ffn-normal-last16.f32","ffn-inject-weights.f32",
        "ffn-mixed-last16.f32","ffn-mixed-last16.f16","ffn-mixed-last16.q8tile",
        "ffn-inject-last16.f32"};
    return (unsigned)r<LIE_QUAL_FFN_COUNT?names[r]:NULL;
}
bool lie_qual_ffn_init(lie_qual_ffn_trace *p,lie_qual_hc_copy copy,
    lie_qual_hc_drain drain,lie_qual_hc_write base_write,lie_qual_ffn_write write,void *ctx){
    if(!p||p->scratch||p->anchor.scratch||p->busy||p->pending||!copy||!drain||!write||!base_write)return false;
    if(!lie_qual_hc_init(&p->anchor,copy,drain,base_write,ctx))return false;
    p->scratch=malloc(sizes[0]);
    if(!p->scratch){(void)lie_qual_hc_destroy(&p->anchor);return false;}
    p->copy=copy;p->drain=drain;p->write=write;p->context=ctx;return true;
}
static bool ready(lie_qual_ffn_trace *p){
    if(!p||!p->scratch)return false;
    if(p->busy||p->anchor.failed)p->failed=true;
    return !p->failed;
}
static bool span(const void *base,size_t offset,size_t n,const void **out){
    uintptr_t b=(uintptr_t)base;
    if(!base||offset>UINTPTR_MAX-b||n>UINTPTR_MAX-b-offset)return false;
    *out=(const void *)(b+offset);return true;
}
bool lie_qual_ffn_retire(lie_qual_ffn_trace *p){
    if(!p||p->busy)return false;
    bool anchor=lie_qual_hc_retire(&p->anchor);
    if(!p->pending)return anchor;
    p->busy=true;uint32_t status=p->drain(p->context,p->pending_stream);p->busy=false;
    if(status){p->failed=true;return false;}
    p->pending=false;p->pending_stream=NULL;return anchor;
}
static bool capture(lie_qual_ffn_trace *p,unsigned begin,unsigned end,const void **sources){
    for(unsigned r=begin;r<end;++r){
        p->pending=true;p->pending_stream=p->stream;p->busy=true;
        uint32_t copied=p->copy(p->context,p->scratch,sources[r-begin],sizes[r],p->stream);
        p->busy=false;bool drained=lie_qual_ffn_retire(p);
        if(copied||!drained||p->failed){p->failed=true;return false;}
        p->busy=true;bool written=p->write(p->context,(enum lie_qual_ffn_role)r,p->scratch,sizes[r]);p->busy=false;
        if(!written||p->failed){p->failed=true;return false;}
        ++p->records;p->bytes_written+=sizes[r];
    }
    return true;
}
bool lie_qual_ffn_arm(lie_qual_ffn_trace *p,const void *normal,const void *half,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed)return true;
    if(p->phase||p->pending||!p->anchor.sealed||!native||!normal||!half){p->failed=true;return false;}
    p->normal=normal;p->half=half;p->stream=s;p->phase=1;return true;
}
bool lie_qual_ffn_down(lie_qual_ffn_trace *p,unsigned source,const void *w,const void *x,
    float *y,size_t n,size_t m,size_t k,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    const void *inputs[3];
    if(p->phase!=1||p->pending||!native||(source!=1&&source!=2)||x!=p->half||
        s!=p->stream||n!=2048||m!=320||k!=10240||
        !span(w,0,sizes[0],inputs)||!span(x,2032u*10240u*2u,sizes[1],inputs+1)||
        !span(y,2032u*320u*4u,sizes[2],inputs+2)){p->failed=true;return false;}
    if(!capture(p,0,3,inputs))return false;
    p->low=y;p->down_source=source;p->phase=2;return true;
}
bool lie_qual_ffn_silu(lie_qual_ffn_trace *p,float *x,float scale,size_t n,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    const void *v;
    if(p->phase!=2||p->pending||!native||x!=p->low||scale!=.25f||n!=2048u*320u||s!=p->stream||
        !span(x,2032u*320u*4u,sizes[3],&v)){p->failed=true;return false;}
    if(!capture(p,3,4,&v))return false;
    p->phase=3;return true;
}
bool lie_qual_ffn_before(lie_qual_ffn_trace *p,lie_qwen_f16_projection_kind kind,
    const void *up,const void *low,const void *xn,const float *w,float *mixed,void *half,
    void *q8,float *inject,uint32_t n,uint32_t hidden,uint32_t rank,void *s){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    const void *inputs[4];
    if(p->phase!=3||p->pending||kind!=LIE_QWEN_F16_HC_MIX_RAW_Q8||xn!=p->normal||
        s!=p->stream||n!=2048||hidden!=2560||rank!=320||
        !span(low,2032u*320u*2u,sizes[4],inputs)||!span(up,0,sizes[5],inputs+1)||
        !span(xn,2032u*10240u*4u,sizes[6],inputs+2)||!span(w,0,sizes[7],inputs+3)||
        !span(mixed,2032u*2560u*4u,sizes[8],p->after)||
        !span(half,2032u*2560u*2u,sizes[9],p->after+1)||
        !span(q8,127u*80u*576u,sizes[10],p->after+2)||
        !span(inject,2032u*12u*4u,sizes[11],p->after+3)){p->failed=true;return false;}
    if(!capture(p,4,8,inputs))return false;
    p->phase=4;return true;
}
bool lie_qual_ffn_after(lie_qual_ffn_trace *p,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=4||p->pending||!native){p->failed=true;return false;}
    if(!capture(p,8,12,p->after))return false;
    p->sealed=true;p->normal=p->half=p->low=p->stream=NULL;
    memset(p->after,0,sizeof p->after);return true;
}
bool lie_qual_ffn_destroy(lie_qual_ffn_trace *p){
    if(!p||p->busy||p->pending||!lie_qual_hc_destroy(&p->anchor))return false;
    free(p->scratch);memset(p,0,sizeof *p);return true;
}
