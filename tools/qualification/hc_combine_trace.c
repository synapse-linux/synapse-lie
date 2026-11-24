/* SPDX-License-Identifier: MIT */
#include "hc_combine_trace.h"
#include <stdlib.h>
#include <string.h>
static const size_t sizes[]={163840,40960,192,40960,163840,163840,81920};
size_t lie_qual_hc_bytes(enum lie_qual_hc_role r) {
    return (unsigned)r<LIE_QUAL_HC_COUNT?sizes[r]:0;
}
const char *lie_qual_hc_filename(enum lie_qual_hc_role r) {
    static const char *const names[]={"hc-res-before-last4.f32","hc-block-last4.f32",
        "hc-inject-last4.f32","hc-gamma.f32","hc-res-after-last4.f32",
        "hc-normal-last4.f32","hc-half-last4.f16"};
    return (unsigned)r<LIE_QUAL_HC_COUNT?names[r]:NULL;
}
bool lie_qual_hc_init(lie_qual_hc_trace *p,lie_qual_hc_copy copy,
    lie_qual_hc_drain drain,lie_qual_hc_write write,void *context) {
    if(!p||p->scratch||p->busy||p->pending||!copy||!drain||!write)return false;
    unsigned char *scratch=malloc(sizes[0]);if(!scratch)return false;
    *p=(lie_qual_hc_trace){.copy=copy,.drain=drain,.write=write,
        .context=context,.scratch=scratch};return true;
}
static bool ready(lie_qual_hc_trace *p) {
    if(!p||!p->scratch)return false;
    if(p->busy)p->failed=true;
    return !p->failed;
}
bool lie_qual_hc_retire(lie_qual_hc_trace *p) {
    if(!p||p->busy)return false;
    if(!p->pending)return true;
    p->busy=true;uint32_t status=p->drain(p->context,p->pending_stream);p->busy=false;
    if(status){p->failed=true;return false;}
    p->pending=false;p->pending_stream=NULL;return true;
}
static bool span(const void *base,size_t offset,size_t bytes,const void **out) {
    uintptr_t start=(uintptr_t)base;
    if(!base||offset>UINTPTR_MAX-start||bytes>UINTPTR_MAX-start-offset)return false;
    *out=(const void *)(start+offset);return true;
}
bool lie_qual_hc_gdn(lie_qual_hc_trace *p,const lie_qwen_gdn_bindings *b,
    uint32_t n,uint32_t kh,uint32_t vh,uint32_t dim,uint32_t taps,
    bool split,bool convolved,void *stream,bool native) {
    if(!ready(p))return false;
    if(p->sealed)return true;
    if(p->phase||p->pending||!native||!b||!b->out_half||b->out_q8||
        n!=2048||kh!=16||vh!=48||dim!=128||taps!=4||!split||!convolved||
        b->qkv_stride!=16384||b->z_stride!=16384||b->eps!=1e-6f){p->failed=true;return false;}
    for(unsigned i=0;i<7;++i)if(b->state_snapshots.rows[i]||b->conv_snapshots.rows[i]){
        p->failed=true;return false;
    }
    p->input=b->out_half;p->stream=stream;p->phase=1;return true;
}
bool lie_qual_hc_dense(lie_qual_hc_trace *p,bool tile,const void *x,float *y,
    size_t n,size_t m,size_t k,void *stream,bool native) {
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=1||p->pending||!native||tile||x!=p->input||!y||
        stream!=p->stream||n!=2048||m!=2560||k!=6144){p->failed=true;return false;}
    p->input=NULL;p->block=y;p->phase=2;return true;
}
static bool capture(lie_qual_hc_trace *p,unsigned begin,unsigned end,const void **sources) {
    for(unsigned r=begin;r<end;++r){
        p->pending=true;p->pending_stream=p->stream;p->busy=true;
        uint32_t copied=p->copy(p->context,p->scratch,sources[r-begin],sizes[r],p->stream);
        p->busy=false;bool drained=lie_qual_hc_retire(p);
        if(copied||!drained||p->failed){p->failed=true;return false;}
        p->busy=true;bool written=p->write(p->context,(enum lie_qual_hc_role)r,p->scratch,sizes[r]);p->busy=false;
        if(!written||p->failed){p->failed=true;return false;}
        ++p->records;p->bytes_written+=sizes[r];
    }
    return true;
}
bool lie_qual_hc_before(lie_qual_hc_trace *p,float *res,const float *block,
    const float *inject,uint32_t parts,const float *gamma,float *normal,void *half,
    uint32_t n,uint32_t hidden,uint32_t streams,float eps,void *stream) {
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    const void *sources[4];
    if(p->phase!=2||p->pending||block!=p->block||stream!=p->stream||parts!=3||
        n!=2048||hidden!=2560||streams!=4||eps!=1e-6f||
        !span(res,2044u*10240u*4u,sizes[0],sources)||
        !span(block,2044u*2560u*4u,sizes[1],sources+1)||
        !span(inject,2044u*4u*3u*4u,sizes[2],sources+2)||
        !span(gamma,0,sizes[3],sources+3)||
        !span(res,2044u*10240u*4u,sizes[4],p->after)||
        !span(normal,2044u*10240u*4u,sizes[5],p->after+1)||
        !span(half,2044u*10240u*2u,sizes[6],p->after+2)){
        p->failed=true;return false;
    }
    if(!capture(p,0,4,sources))return false;
    p->phase=3;return true;
}
bool lie_qual_hc_after(lie_qual_hc_trace *p,bool native) {
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=3||p->pending||!native){p->failed=true;return false;}
    if(!capture(p,4,7,p->after))return false;
    p->sealed=true;p->block=NULL;p->stream=NULL;memset(p->after,0,sizeof p->after);return true;
}
bool lie_qual_hc_destroy(lie_qual_hc_trace *p) {
    if(!p||p->busy||p->pending)return false;
    free(p->scratch);memset(p,0,sizeof *p);return true;
}
