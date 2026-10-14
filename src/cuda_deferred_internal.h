/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_DEFERRED_INTERNAL_H
#define LIE_CUDA_DEFERRED_INTERNAL_H
#include "lie/cuda_hc_prompt.h"
#include <stdio.h>
/* These role aliases apply only to the additive mutable/deferred APIs.
 * The existing immutable-input layer contracts retain complete disjointness. */
static inline unsigned lie_cuda_deferred_role(unsigned i) {
    return i<LIE_HC_DOWN_WORDS && i!=LIE_HC_SCALE && i!=LIE_HC_INJECT?i+1:0;
}
static inline int lie_cuda_deferred_alias(unsigned a,unsigned b,lie_cuda_span x,lie_cuda_span y,uint64_t nx,uint64_t ny) {
    return a && a==b && x.data==y.data && nx==ny;
}
static inline lie_status lie_cuda_deferred_bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static inline lie_status lie_cuda_deferred_blocks(const lie_cuda_hc_args *h,const lie_cuda_hc_args *m,
    lie_cuda_span input,lie_cuda_span output,lie_cuda_span pss,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile *profiles,
    uint32_t qualified,lie_cuda_span first_guard,lie_cuda_span second_guard,
    lie_cuda_hc_writeback_args w[3],lie_error *e) {
    if(input.data!=output.data || input.data!=h->buffers[LIE_HC_H].data ||
       pss.data!=h->buffers[LIE_HC_PSS].data)
        return lie_cuda_deferred_bad(e,"Deferred layer requires one mutable residual and PSS");
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(lie_cuda_deferred_role(i) && h->buffers[i].data!=m->buffers[i].data)
        return lie_cuda_deferred_bad(e,"Deferred HC stages require shared working buffers");
    if(incoming) {
        if(incoming->abi_version!=1 || incoming->struct_bytes!=sizeof(*incoming) || !incoming->mode ||
           incoming->rows!=h->rows || incoming->dims!=h->dims || incoming->streams!=h->streams || incoming->stream!=h->stream ||
           incoming->h.data!=input.data || incoming->hout.data!=input.data || incoming->pss.data!=pss.data)
            return lie_cuda_deferred_bad(e,"Deferred incoming branch differs from its residual or window");
        /* Validate the caller's actual loans before rebinding capacities. */
        lie_cuda_hc_writeback_args released=*incoming;if(released.mode==4)released.mode=3;
        lie_status s=lie_cuda_hc_writeback_guard_validate(&released,first_guard,e);if(s!=LIE_OK)return s;
        w[0]=*incoming;w[0].h=input;w[0].hout=h->buffers[LIE_HC_H];w[0].pss=h->buffers[LIE_HC_PSS];
    }
    lie_status s=lie_cuda_hc_prompt_block_validate(&w[0],h,profiles?&profiles[0]:NULL,qualified,first_guard,e);
    return s==LIE_OK?lie_cuda_hc_prompt_block_validate(&w[1],m,profiles?&profiles[1]:NULL,qualified,second_guard,e):s;
}
#endif
