/* SPDX-License-Identifier: MIT */
#include "moe_input_trace.h"
#include <stdlib.h>
#include <string.h>
#define MAX_BYTES (513u*2560u*4u)
size_t lie_qual_mi_bytes(const lie_qual_mi_trace *p,enum lie_qual_mi_role r){
    static const size_t sizes[]={163840,81920,46080,0,0,32832,0,0,
        1740800,1740800,46080,20480,1740800,20480,163840};
    if(!p||(unsigned)r>=LIE_QUAL_MI_COUNT)return 0;
    if(r==LIE_QUAL_MI_ROUTER_W||r==LIE_QUAL_MI_ROUTER_X){
        unsigned type=p->router_plan.storage;
        if(type!=0&&type!=1&&type!=30)return 0;
        return (r==LIE_QUAL_MI_ROUTER_W?513u:16u)*2560u*(type==0?4u:2u);
    }
    if(r==LIE_QUAL_MI_IDS||r==LIE_QUAL_MI_WEIGHTS)return p->used<=32?16u*p->used*4u:0;
    return sizes[r];
}
const char *lie_qual_mi_filename(enum lie_qual_mi_role r){
    static const char *const names[]={"moe-mixed-last16.f32","moe-mixed-last16.f16",
        "moe-mixed-last16.q8tile","router-weights.raw","router-input-last16.raw",
        "router-logits-last16.f32","router-ids-last16.i32","router-weights-last16.f32",
        "shared-gate-weights.q8_0","shared-up-weights.q8_0","shared-input-last16.q8tile",
        "shared-pair-last16.f16","shared-down-weights.q8_0","shared-down-input-last16.f16",
        "shared-output-last16.f32"};
    return (unsigned)r<LIE_QUAL_MI_COUNT?names[r]:NULL;
}
bool lie_qual_mi_init(lie_qual_mi_trace *p,lie_qual_hc_copy copy,lie_qual_hc_drain drain,
    lie_qual_mi_write write,void *ctx){
    if(!p||p->scratch||p->busy||p->pending||!copy||!drain||!write)return false;
    p->scratch=malloc(MAX_BYTES);if(!p->scratch)return false;
    p->copy=copy;p->drain=drain;p->write=write;p->context=ctx;return true;
}
static bool ready(lie_qual_mi_trace *p){
    if(!p||!p->scratch)return false;
    if(p->busy)p->failed=true;
    return !p->failed;
}
bool lie_qual_mi_retire(lie_qual_mi_trace *p){
    if(!p||p->busy)return false;
    if(!p->pending)return true;
    p->busy=true;uint32_t status=p->drain(p->context,p->pending_stream);p->busy=false;
    if(status){p->failed=true;return false;}
    p->pending=false;p->pending_stream=NULL;return true;
}
static bool capture(lie_qual_mi_trace *p,unsigned r,const void *base,size_t offset){
    size_t bytes=lie_qual_mi_bytes(p,(enum lie_qual_mi_role)r);
    uintptr_t address=(uintptr_t)base;
    if(!base||!bytes||bytes>MAX_BYTES||offset>UINTPTR_MAX-address||
       bytes>UINTPTR_MAX-address-offset||r!=p->records||p->pending){p->failed=true;return false;}
    p->pending=true;p->pending_stream=p->stream;p->busy=true;
    uint32_t copied=p->copy(p->context,p->scratch,(const void *)(address+offset),bytes,p->stream);
    p->busy=false;bool drained=lie_qual_mi_retire(p);
    if(copied||!drained||p->failed){p->failed=true;return false;}
    p->busy=true;bool written=p->write(p->context,(enum lie_qual_mi_role)r,p->scratch,bytes);p->busy=false;
    if(!written||p->failed){p->failed=true;return false;}
    ++p->records;p->bytes_written+=bytes;return true;
}
bool lie_qual_mi_mix(lie_qual_mi_trace *p,lie_qwen_f16_projection_kind kind,float *x,
    void *half,void *q8,uint32_t n,uint32_t h,uint32_t rank,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||kind!=LIE_QWEN_F16_HC_MIX_RAW_Q8)return true;
    if(p->phase||!native||n!=2048||h!=2560||rank!=320||!x||!half||!q8){p->failed=true;return false;}
    p->mixed=x;p->half=half;p->q8=q8;p->stream=s;
    if(!capture(p,0,x,2032u*2560u*4u)||!capture(p,1,half,2032u*2560u*2u)||
        !capture(p,2,q8,127u*80u*576u))return false;
    p->phase=1;return true;
}
bool lie_qual_mi_matrix(lie_qual_mi_trace *p,const lie_matrix_plan *plan,
    const void *w,const void *x,float *y,lie_status status){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=1||!plan||status!=LIE_OK||plan->n!=2048||plan->m!=513||plan->k!=2560||
        (plan->storage!=0&&plan->storage!=1&&plan->storage!=30)||
        x!=(plan->storage==0?p->mixed:p->half)||!y){p->failed=true;return false;}
    p->router_plan=*plan;
    if(!capture(p,3,w,0)||!capture(p,4,x,2032u*2560u*(plan->storage==0?4u:2u))||
        !capture(p,5,y,2032u*513u*4u))return false;
    p->router=y;p->phase=2;return true;
}
bool lie_qual_mi_topk(lie_qual_mi_trace *p,const float *logits,uint32_t stride,
    int32_t *ids,float *weights,uint32_t n,uint32_t experts,uint32_t used,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=2||!native||logits!=p->router||stride!=513||n!=2048||experts!=512||
        !used||used>32||s!=p->stream){p->failed=true;return false;}
    p->used=used;
    if(!capture(p,6,ids,2032u*used*4u)||!capture(p,7,weights,2032u*used*4u))return false;
    p->phase=3;return true;
}
bool lie_qual_mi_pair(lie_qual_mi_trace *p,const void *gate,const void *up,
    const void *x,void *out,uint32_t n,size_t m,size_t k,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=3||!native||x!=p->q8||!out||n!=2048||m!=640||k!=2560||s!=p->stream){p->failed=true;return false;}
    if(!capture(p,8,gate,0)||!capture(p,9,up,0)||!capture(p,10,x,127u*80u*576u)||
        !capture(p,11,out,2032u*640u*2u))return false;
    p->shared=out;p->phase=4;return true;
}
bool lie_qual_mi_down(lie_qual_mi_trace *p,const void *w,const void *x,float *y,
    size_t n,size_t m,size_t k,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=4||!native||x!=p->shared||n!=2048||m!=2560||k!=640||s!=p->stream){p->failed=true;return false;}
    if(!capture(p,12,w,0)||!capture(p,13,x,2032u*640u*2u)||!capture(p,14,y,2032u*2560u*4u))return false;
    p->sealed=true;p->mixed=p->half=p->q8=p->router=p->shared=p->stream=NULL;return true;
}
bool lie_qual_mi_destroy(lie_qual_mi_trace *p){
    if(!p||p->busy||p->pending)return false;
    free(p->scratch);memset(p,0,sizeof *p);return true;
}
