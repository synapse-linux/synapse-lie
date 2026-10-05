/* SPDX-License-Identifier: MIT */
/* Path witness clone of cuda_output_slices_capture.c; source SHA256 d22be2f3e325d77d4d16871f5d017ca9436f52dde67cdb887c0fb5d4eebd0c21. */
/* Diagnostic only: observe actual model operands without changing arithmetic. */
#include "cuda_qwen_path_cycle_capture.c"
static unsigned output_projection_calls, output_consumer_calls;
static void *pending_output_slices;
static void output_field(unsigned ordinal,const char *field,lie_cuda_span span,size_t bytes,void *stream) {
    check(ordinal<255u*48u && bytes<=span.bytes);
    unsigned round=ordinal/48u;
    if(round!=0 && round!=254)return;
    char name[128];int n=snprintf(name,sizeof(name),"output-%03u-layer-%02u-%s",round,ordinal%48u,field);
    check(n>0 && (size_t)n<sizeof(name));snapshot(name,span.data,bytes,stream);
}
lie_status __real_lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_span guard,lie_error *e) {
    int output=a->n==2560 && a->k==6144;
    unsigned ordinal=output_projection_calls;
    if(output) {
        check(!a->mode && a->m==1 && a->output_f32==1 && parts==8 && !pending_output_slices && output_consumer_calls==ordinal);
        output_field(ordinal,"x",a->x,6144u*2u,a->stream);
        output_field(ordinal,"sums",a->sums,192u*4u,a->stream);
    }
    lie_status r=__real_lie_cuda_qmm_partials_guard_enqueue(a,parts,guard,e);
    if(r==LIE_OK && output) {
        output_field(ordinal,"partials",a->output,8u*2560u*4u,a->stream);
        pending_output_slices=a->output.data;++output_projection_calls;
    }
    return r;
}
lie_status __real_lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *,const lie_cuda_hc_args *,
    const lie_cuda_hc_prompt_profile *,uint32_t,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *a,
    const lie_cuda_hc_prompt_profile *p,uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    int output=w->mode==3;unsigned ordinal=output_consumer_calls;
    if(output) {
        check(!a->prefill && w->rows==1 && w->dims==2560 && w->streams==4 && w->parts==8 &&
              pending_output_slices==w->branch.data && output_projection_calls==ordinal+1 && !qualified);
        output_field(ordinal,"h-in",w->h,4u*2560u*2u,w->stream);
        output_field(ordinal,"inject",w->inject,4u*2u,w->stream);
    }
    lie_status r=__real_lie_cuda_hc_prompt_block_guard_enqueue(w,a,p,qualified,guard,e);
    if(r==LIE_OK && output) {
        output_field(ordinal,"h-out",w->hout,4u*2560u*2u,w->stream);
        output_field(ordinal,"pss",w->pss,10u*4u*4u,w->stream);
        output_field(ordinal,"mixed",a->buffers[LIE_HC_MIXED],2560u*2u,w->stream);
        output_field(ordinal,"mix-sums",a->buffers[LIE_HC_MIX_SUMS],80u*4u,w->stream);
        pending_output_slices=NULL;++output_consumer_calls;
    }
    return r;
}
__attribute__((destructor)) static void finish_output_slices(void) {
    if(!getenv("LIE_STATE_LOGITS_CAPTURE_DIR"))return;
    check(output_projection_calls==255u*48u && output_consumer_calls==output_projection_calls && !pending_output_slices);
    fprintf(stderr,"Original output-slice model capture: projections=%u consumers=%u observed_rounds=2 layers=48 fields_each=9\n",
        output_projection_calls,output_consumer_calls);
}
