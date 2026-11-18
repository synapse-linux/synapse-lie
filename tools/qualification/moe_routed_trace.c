/* SPDX-License-Identifier: MIT */
#include "moe_routed_trace.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MAX_BYTES (40u*2560u*252u)
#define FIRST 2044u
static bool ready(lie_qual_mr_trace *p){
    if(!p||!p->scratch)return false;
    if(p->busy)p->failed=true;
    return !p->failed;
}
bool lie_qual_mr_init(lie_qual_mr_trace *p,lie_qual_mi_trace *anchor,lie_qual_hc_copy copy,
    lie_qual_hc_drain drain,lie_qual_mr_write write,void *ctx){
    if(!p||p->scratch||p->pending||p->busy||!anchor||!copy||!drain||!write)return false;
    p->scratch=malloc(MAX_BYTES);if(!p->scratch)return false;
    p->anchor=anchor;p->copy=copy;p->drain=drain;p->write=write;p->context=ctx;return true;
}
bool lie_qual_mr_retire(lie_qual_mr_trace *p){
    if(!p||p->busy)return false;
    if(!p->pending)return true;
    p->busy=true;uint32_t code=p->drain(p->context,p->pending_stream);p->busy=false;
    if(code){p->failed=true;return false;}
    p->pending=false;p->pending_stream=NULL;return true;
}
static bool read_part(lie_qual_mr_trace *p,void *to,const void *base,size_t offset,size_t n){
    uintptr_t b=(uintptr_t)base;
    if(!base||!n||n>MAX_BYTES||offset>UINTPTR_MAX-b||n>UINTPTR_MAX-b-offset||p->pending){p->failed=true;return false;}
    p->pending=true;p->pending_stream=p->stream;p->busy=true;
    uint32_t code=p->copy(p->context,to,(const void *)(b+offset),n,p->stream);p->busy=false;
    bool drained=lie_qual_mr_retire(p);
    if(code||!drained||p->failed){p->failed=true;return false;}return true;
}
static bool emit(lie_qual_mr_trace *p,const char *name,size_t n){
    p->busy=true;bool ok=p->write(p->context,name,p->scratch,n);p->busy=false;
    if(!ok||p->failed){p->failed=true;return false;}++p->records;p->bytes_written+=n;return true;
}
static bool take(lie_qual_mr_trace *p,const char *name,const void *v,size_t off,size_t n){
    return read_part(p,p->scratch,v,off,n)&&emit(p,name,n);
}
static bool selected(lie_qual_mr_trace *p,const char *name,const void *v,size_t stride){
    if(stride>MAX_BYTES/40){p->failed=true;return false;}
    for(unsigned i=0;i<40;++i){
        if(p->selected[i]<0||p->selected[i]>=512){p->failed=true;return false;}
        if(!read_part(p,p->scratch+i*stride,v,(size_t)p->selected[i]*stride,stride))return false;
    }
    return emit(p,name,40*stride);
}
bool lie_qual_mr_compact(lie_qual_mr_trace *p,const int32_t *ids,const uint32_t *counts,
    int32_t *bounds,int32_t *tokens,int32_t *slots,uint32_t n,uint32_t used,uint32_t experts,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->anchor->sealed)return true;
    if(p->phase||p->anchor->failed||p->anchor->used!=10||!native||n!=2048||used!=10||experts!=512){p->failed=true;return false;}
    p->stream=s;p->bounds=bounds;p->rows_token=tokens;p->rows_slot=slots;
    if(!take(p,"routed-ids.i32",ids,0,20480*4)||
       !read_part(p,p->selected,ids,FIRST*10*4,40*4)||
       !take(p,"routed-counts.u32",counts,0,512*4)||
       !take(p,"routed-bounds.i32",bounds,0,513*4)||
       !take(p,"routed-token-map.i32",tokens,0,28160*4)||
       !take(p,"routed-slot-map.i32",slots,0,28160*4))return false;
    p->phase=1;return true;
}
bool lie_qual_mr_routed(lie_qual_mr_trace *p,const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(!r||!b||!native||s!=p->stream||r->packed||!r->tiles||r->tiles>2048||
        b->bounds!=p->bounds||b->rows_out!=p->rows_slot){p->failed=true;return false;}
    char name[64];
    if(r->operation==LIE_QWEN_ROUTED_IQ2_PAIR){
        if(p->phase>2||r->storage_type!=16||r->m!=640||r->k!=2560||b->rows_in!=p->rows_token||
            p->pair_calls>=2||(r->tile_rows!=64&&r->tile_rows!=128&&r->tile_rows!=48)) {p->failed=true;return false;}
        if(!p->pair_calls){
            p->input=b->input;p->gate_w=b->weights;p->up_w=b->up;p->pair=b->output;
            if(!selected(p,"routed-gate-selected.iq2",b->weights,640*660)||
               !selected(p,"routed-up-selected.iq2",b->up,640*660)||
               !take(p,"routed-input-last4.f16",b->input,FIRST*2560*2,4*2560*2))return false;
        }else if(b->input!=p->input||b->weights!=p->gate_w||b->up!=p->up_w||b->output!=p->pair){p->failed=true;return false;}
        snprintf(name,sizeof name,"routed-pair-%u-tiles.i32",p->pair_calls);
        if(!take(p,name,b->tiles,0,r->tiles*4))return false;
        uint32_t meta[]={r->tile_rows,r->tiles,(uint32_t)r->m,(uint32_t)r->k};
        memcpy(p->scratch,meta,sizeof meta);snprintf(name,sizeof name,"routed-pair-%u-meta.u32",p->pair_calls);
        if(!emit(p,name,sizeof meta))return false;
        ++p->pair_calls;p->phase=2;return true;
    }
    if(p->phase!=3||p->down_calls||r->storage_type!=10||r->m!=2560||r->k!=640||
       b->input!=p->scaled||b->inverse!=p->inverse||b->rows_in!=p->rows_slot||
       (r->operation!=LIE_QWEN_ROUTED_Q2_SCALED&&r->operation!=LIE_QWEN_ROUTED_Q2_SCALED_HALF)){p->failed=true;return false;}
    p->down_half=r->operation==LIE_QWEN_ROUTED_Q2_SCALED_HALF;p->down=p->down_half?b->output_half:b->output;
    if(!selected(p,"routed-down-selected.q2",b->weights,2560*252)||
       !take(p,"routed-down-tiles.i32",b->tiles,0,r->tiles*4)||
       !take(p,p->down_half?"routed-output-last4.f16":"routed-output-last4.f32",p->down,FIRST*10*2560*(p->down_half?2u:4u),40*2560*(p->down_half?2u:4u)))return false;
    uint32_t meta[]={r->tile_rows,r->tiles,p->down_half};memcpy(p->scratch,meta,sizeof meta);
    if(!emit(p,"routed-down-meta.u32",sizeof meta))return false;
    ++p->down_calls;p->phase=4;return true;
}
bool lie_qual_mr_pack(lie_qual_mr_trace *p,const float *x,void *y,float *inv,uint32_t n,uint32_t k,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=2||!native||x!=p->pair||n!=20480||k!=640||s!=p->stream){p->failed=true;return false;}
    if(!take(p,"routed-pair-last4.f32",x,FIRST*10*640*4,40*640*4)||
       !take(p,"routed-scaled-last4.f16",y,FIRST*10*640*2,40*640*2)||
       !take(p,"routed-inverse-last4.f32",inv,FIRST*10*4,40*4))return false;
    p->scaled=y;p->inverse=inv;p->phase=3;return true;
}
bool lie_qual_mr_final(lie_qual_mr_trace *p,unsigned kind,bool before,const void *experts,
    const float *weights,const float *shared,const float *gate,uint32_t stride,float *out,
    const float *inject,uint32_t parts,const float *gamma,void *normal,void *half,
    uint32_t n,uint32_t used,uint32_t hidden,uint32_t streams,void *s,bool native){
    if(!ready(p))return false;
    if(p->sealed||!p->phase)return true;
    if(p->phase!=4||s!=p->stream||experts!=p->down||n!=2048||used!=10||hidden!=2560||stride!=513||
       kind<1||kind>6||(!before&&!native)){p->failed=true;return false;}
    if(before){
        if(p->final_kind||(!out)){p->failed=true;return false;}p->final_kind=kind;p->parts=parts;
        if(!take(p,"moe-combine-weights-last4.f32",weights,FIRST*10*4,40*4)||
           !take(p,"moe-combine-shared-last4.f32",shared,FIRST*2560*4,4*2560*4))return false;
        /* Preserve the four strided scalars; intervening router data is never
         * interpreted as a shared gate or given to the arithmetic oracle. */
        for(unsigned i=0;i<4;++i)if(!read_part(p,p->scratch+i*4,gate,(FIRST+i)*513*4,4))return false;
        if(!emit(p,"moe-combine-gate-last4.f32",16))return false;
        if(kind!=1){
            if(streams!=4||!parts||parts>8||!gamma){p->failed=true;return false;}
            if(!take(p,"moe-residual-before-last4.f32",out,FIRST*4*2560*4,4*4*2560*4)||
               !take(p,"moe-combine-inject-last4.f32",inject,FIRST*parts*4*4,4*parts*4*4)||
               !take(p,"moe-combine-gamma.f32",gamma,0,4*2560*4))return false;
        }
        return true;
    }
    if(p->final_kind!=kind){p->failed=true;return false;}
    if(kind==1){if(!take(p,"moe-output-last4.f32",out,FIRST*2560*4,4*2560*4))return false;}
    else{
        if(!take(p,"moe-residual-after-last4.f32",out,FIRST*4*2560*4,4*4*2560*4))return false;
        if((kind==2||kind==3)&&!take(p,"moe-normal-last4.f32",normal,FIRST*4*2560*4,4*4*2560*4))return false;
        if((kind==4||kind==5)&&!take(p,"moe-norm-scales-last4.f32",normal,FIRST*4*4,4*4*4))return false;
        if(kind>=3&&!take(p,"moe-normal-last4.f16",half,FIRST*4*2560*2,4*4*2560*2))return false;
    }
    p->sealed=true;return true;
}
bool lie_qual_mr_destroy(lie_qual_mr_trace *p){
    if(!p||p->busy||p->pending)return false;
    free(p->scratch);memset(p,0,sizeof *p);return true;
}
