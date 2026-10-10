/* SPDX-License-Identifier: MIT */
#include "lie/cuda_hc_prompt.h"
#include "lie/cuda_hc_prefill.h"
#include "cuda_hc_internal.h"
static lie_status readout(const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,lie_cuda_span guard,int normed,lie_error *e) {
    lie_status s=lie_cuda_hc_prompt_validate(a,p,guard,e);if(s!=LIE_OK)return s;
    if((!p || !p->upmix) && !normed)return lie_cuda_hc_guard_enqueue(a,guard,e);
    lie_cuda_hc_prefill_upmix_args f={.abi_version=1,.struct_bytes=sizeof(f),.rows=a->rows,.dims=a->dims,.streams=a->streams,.low=a->low,.stream=a->stream};
    f.buffers[LIE_HC_PREFILL_ACT]=a->buffers[LIE_HC_ACT];f.buffers[LIE_HC_PREFILL_NORMED]=a->buffers[LIE_HC_NORMED];
    if(p) { f.buffers[LIE_HC_PREFILL_WORDS]=p->words;f.buffers[LIE_HC_PREFILL_SCALES]=p->scales;f.buffers[LIE_HC_PREFILL_BIASES]=p->biases; }
    f.buffers[LIE_HC_PREFILL_MIXED]=a->buffers[LIE_HC_MIXED];f.buffers[LIE_HC_PREFILL_SUMS]=a->buffers[LIE_HC_MIX_SUMS];
    if(p && p->upmix) { s=lie_cuda_hc_prefill_upmix_validate(&f,guard,e);if(s!=LIE_OK)return s; }
    lie_cuda_qmm_args down,up;lie_cuda_hc_projections(a,&down,&up);
    if(!normed) { s=lie_cuda_hc_norm_guard(a,guard,e);if(s!=LIE_OK)return s; }
    s=lie_cuda_qmm_guarded_enqueue_summed(&down,guard,e);if(s!=LIE_OK)return s;
    s=lie_cuda_hc_act_guard(a,1,guard,e);if(s!=LIE_OK)return s;
    if(p && p->upmix)return lie_cuda_hc_prefill_upmix_guard_enqueue(&f,guard,e);
    s=lie_cuda_qmm_guarded_enqueue_summed(&up,guard,e);return s==LIE_OK?lie_cuda_hc_mix_guard(a,guard,e):s;
}
lie_status lie_cuda_hc_prompt_guard_enqueue(const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,lie_cuda_span guard,lie_error *e) { return readout(a,p,guard,0,e); }
lie_status lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *a,
    const lie_cuda_hc_prompt_profile *p,uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    lie_status s=lie_cuda_hc_prompt_block_validate(w,a,p,qualified,guard,e);if(s!=LIE_OK)return s;
    if(!qualified) { lie_cuda_hc_writeback_args released=*w;if(released.mode==4)released.mode=3;
        s=lie_cuda_hc_writeback_guard_enqueue(&released,guard,e);return s==LIE_OK?readout(a,p,guard,0,e):s; }
    lie_cuda_hc_write_norm_args f={.abi_version=1,.struct_bytes=sizeof(f),.writeback=*w,.epsilon=a->epsilon,
        .scale=a->buffers[LIE_HC_SCALE],.normed=a->buffers[LIE_HC_NORMED],.sums=a->buffers[LIE_HC_NORM_SUMS]};
    s=lie_cuda_hc_write_norm_guard_enqueue(&f,guard,e);return s==LIE_OK?readout(a,p,guard,1,e):s;
}
