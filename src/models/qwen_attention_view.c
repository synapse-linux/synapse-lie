/* SPDX-License-Identifier: MIT */
#include "lie/qwen_attention_view.h"
#include <stdint.h>

static bool extent(uintptr_t p,size_t bytes,size_t align) {
    return p&&bytes&&p%align==0&&p<=UINTPTR_MAX-bytes;
}
static bool overlaps(uintptr_t a,size_t an,uintptr_t b,size_t bn) {
    return a<b+bn&&b<a+an;
}
bool lie_qwen_attention_view_plan_make(const lie_qwen_attention_view *v,
        uint32_t width,lie_qwen_attention_view_plan *out) {
    if(!v||!out||(width!=1&&width!=4)||
       !extent((uintptr_t)v,sizeof(*v),_Alignof(lie_qwen_attention_view))||
       !extent((uintptr_t)out,sizeof(*out),_Alignof(lie_qwen_attention_view_plan))||
       !v->rows||v->rows>2048||
       v->start_pos>262144||v->rows>262144-v->start_pos||
       !v->mask_words||v->mask_words>2050)return false;
    const size_t query=(size_t)v->rows*24*256*4;
    const size_t kv=(size_t)(v->start_pos+v->rows)*2*256*2;
    const size_t mask=(size_t)v->rows*v->mask_words*4;
    if(v->q_bytes<query||v->out_bytes<query||v->k_bytes<kv||v->v_bytes<kv||
       v->mask_bytes<mask||(!v->gate&&v->gate_bytes)||(v->gate&&v->gate_bytes<query))return false;
    uintptr_t readers[]={(uintptr_t)v->q,(uintptr_t)v->gate,(uintptr_t)v->k,
        (uintptr_t)v->v,(uintptr_t)v->mask};
    const size_t sizes[]={v->q_bytes,v->gate_bytes,v->k_bytes,v->v_bytes,v->mask_bytes};
    const size_t aligns[]={16,4,16,16,4};
    if(!extent((uintptr_t)v->out,v->out_bytes,4)||
       overlaps((uintptr_t)v->out,v->out_bytes,(uintptr_t)v,sizeof(*v))||
       overlaps((uintptr_t)out,sizeof(*out),(uintptr_t)v,sizeof(*v))||
       overlaps((uintptr_t)out,sizeof(*out),(uintptr_t)v->out,v->out_bytes))return false;
    for(unsigned i=0;i<5;++i) {
        if(i==1&&!v->gate)continue;
        if(!extent(readers[i],sizes[i],aligns[i])||
           overlaps((uintptr_t)v->out,v->out_bytes,readers[i],sizes[i])||
           overlaps((uintptr_t)out,sizeof(*out),readers[i],sizes[i]))return false;
    }
    lie_qwen_attention_view_plan p={0};
    if(!lie_qwen_attention_wmma_plan(v->rows,v->start_pos,24,2,256,4,v->mask_words,
                                   true,v->last_only,false,&p.native,NULL))return false;
    p.first_output_row=p.native.first_query_group*4;
    p.output_rows=v->rows-p.first_output_row;
    p.queries_per_CTA=width;
    if(width==1) {
        p.native.first_query_group=p.first_output_row;
        p.native.launch.x=p.output_rows;
    }
    *out=p;return true;
}

bool lie_qwen_attention_packed_v_plan(const lie_qwen_attention_view *v,
        void *scratch, size_t scratch_bytes, lie_qwen_attention_plan *out) {
    const size_t query = 2048u * 24u * 256u * sizeof(float);
    const size_t kv = 2048u * 2u * 256u * sizeof(uint16_t);
    if (!extent((uintptr_t)v, sizeof(*v), _Alignof(lie_qwen_attention_view)) ||
        !extent((uintptr_t)out, sizeof(*out), _Alignof(lie_qwen_attention_plan)) ||
        v->rows != 2048 || v->start_pos || v->mask || v->mask_bytes ||
        v->mask_words || v->last_only || scratch_bytes < kv ||
        v->q_bytes < query || v->k_bytes < kv || v->v_bytes < kv ||
        v->out_bytes < query || (v->gate ? v->gate_bytes < query : v->gate_bytes))
        return false;

    const uintptr_t ptr[] = {(uintptr_t)v, (uintptr_t)out, (uintptr_t)scratch,
        (uintptr_t)v->out, (uintptr_t)v->q, (uintptr_t)v->k, (uintptr_t)v->v,
        (uintptr_t)v->gate};
    const size_t bytes[] = {sizeof(*v), sizeof(*out), scratch_bytes,
        v->out_bytes, v->q_bytes, v->k_bytes, v->v_bytes, v->gate_bytes};
    const size_t align[] = {_Alignof(lie_qwen_attention_view),
        _Alignof(lie_qwen_attention_plan), 16, 4, 16, 16, 16, 4};
    for (size_t i = 0; i < sizeof(ptr) / sizeof(ptr[0]); ++i) {
        if (ptr[i] == 0 && bytes[i] == 0) continue;
        if (!extent(ptr[i], bytes[i], align[i])) return false;
        for (size_t j = 0; j < i; ++j)
            if (overlaps(ptr[i], bytes[i], ptr[j], bytes[j])) return false;
    }
    return lie_qwen_attention_wmma_plan(v->rows, v->start_pos, 24, 2, 256, 4,
        0, false, false, false, out, NULL);
}
