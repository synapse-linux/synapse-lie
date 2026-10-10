/* SPDX-License-Identifier: MIT */
#include "lie/cuda_head.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
static lie_status validate(const lie_cuda_head_args *a,const lie_cuda_hc_prompt_profile *profile,lie_error *e) {
    if(!a || a->abi_version!=LIE_CUDA_HEAD_ABI || a->struct_bytes!=sizeof(*a))return bad(e,"Invalid head ABI");
    const lie_cuda_hc_args *h=&a->mixer;const lie_cuda_qmm_args *p=&a->projection;
    lie_cuda_hc_sizes hs;lie_cuda_qmm_sizes ps;
    lie_status s=lie_cuda_hc_validate(h,&hs,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qmm_validate(p,&ps,e);if(s!=LIE_OK)return s;
    if(h->has_inject || h->rows!=p->m || h->dims!=p->k || p->input_stride!=h->dims || h->prefill!=p->mode ||
       h->stream!=p->stream || p->output_f32 || p->n>1048576 || p->x.data!=h->buffers[LIE_HC_MIXED].data ||
       p->sums.data!=h->buffers[LIE_HC_MIX_SUMS].data) return bad(e,"Head geometry, mode or connections differ");
    s=lie_cuda_hc_guard_validate(h,a->upstream_status,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qmm_guard_validate(p,a->upstream_status,e);if(s!=LIE_OK)return s;
    uintptr_t flag=(uintptr_t)a->status.data;
    if(!flag || flag%4 || a->status.bytes<4 || flag>UINTPTR_MAX-4)return bad(e,"Invalid head status");
    lie_cuda_span spans[27];uint64_t bytes[27];
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) { spans[i]=h->buffers[i];bytes[i]=hs.bytes[i]; }
    const lie_cuda_span extra[]={p->words,p->scales,p->biases,p->output,a->upstream_status,a->status};
    const uint64_t n[]={ps.words_bytes,ps.parameter_bytes,ps.parameter_bytes,ps.output_bytes,4,4};
    _Static_assert(LIE_HC_BUFFER_COUNT+6==24,"Head canonical span count");
    for(unsigned i=0;i<6;++i) { spans[LIE_HC_BUFFER_COUNT+i]=extra[i];bytes[LIE_HC_BUFFER_COUNT+i]=n[i]; }
    lie_cuda_span tiled[3];uint64_t used[3];
    s=lie_cuda_hc_prompt_spans(h,profile,tiled,used,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<3;++i) { spans[24+i]=tiled[i];bytes[24+i]=used[i]; }
    for(unsigned i=0;i<27;++i)for(unsigned j=0;j<i;++j) { uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(bytes[i] && bytes[j] && x<y+bytes[j] && y<x+bytes[i])return bad(e,"Head canonical spans overlap"); }
    return LIE_OK;
}
lie_status lie_cuda_head_validate(const lie_cuda_head_args *a,lie_error *e) { return validate(a,NULL,e); }
lie_status lie_cuda_head_prompt_validate(const lie_cuda_head_args *a,const lie_cuda_hc_prompt_profile *p,lie_error *e) { return validate(a,p,e); }
