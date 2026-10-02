/* SPDX-License-Identifier: MIT */
#include "lie/cuda_gdn_block.h"
#include "cuda_gdn_internal.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_gdn_block_validate(const lie_cuda_gdn_block_args *a,lie_error *e) {
    if (!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a)) return bad(e,"Invalid DeltaNet block ABI");
    const lie_cuda_gdn_args *g=&a->gdn;const lie_cuda_qmm_args *in=&a->input,*out=&a->output;
    lie_cuda_gdn_sizes s;lie_status r=lie_cuda_gdn_validate(g,&s,e);if (r!=LIE_OK) return r;
    lie_cuda_qmm_sizes si,so;r=lie_cuda_qmm_validate(in,&si,e);if (r!=LIE_OK) return r;
    r=lie_cuda_qmm_validate(out,&so,e);if (r!=LIE_OK) return r;
    if (g->mode==LIE_GDN_REPLAY || in->mode!=g->mode || out->mode!=g->mode ||
        in->stream!=g->stream || out->stream!=g->stream || in->m!=g->rows || out->m!=g->rows ||
        in->n!=s.projection_width || out->k!=g->nv*128 || out->n!=in->k ||
        out->input_stride!=out->k || in->output_f32 || out->output_f32 ||
        in->output.data!=g->buffers[LIE_GDN_PROJECTION].data || out->x.data!=g->buffers[LIE_GDN_OUTPUT].data ||
        out->sums.data!=g->buffers[LIE_GDN_SUMS].data)
        return bad(e,"DeltaNet block dimensions, streams or connected spans differ");
    lie_cuda_span spans[LIE_GDN_BUFFER_COUNT+9];uint64_t bytes[LIE_GDN_BUFFER_COUNT+9];
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) { spans[i]=g->buffers[i];bytes[i]=s.bytes[i]; }
    const lie_cuda_span extra[]={in->x,in->words,in->scales,in->biases,in->sums,out->words,out->scales,out->biases,out->output};
    const uint64_t need[]={si.input_bytes,si.words_bytes,si.parameter_bytes,si.parameter_bytes,si.sums_bytes,
        so.words_bytes,so.parameter_bytes,so.parameter_bytes,so.output_bytes};
    for (unsigned i=0;i<9;++i) { spans[LIE_GDN_BUFFER_COUNT+i]=extra[i];bytes[LIE_GDN_BUFFER_COUNT+i]=need[i]; }
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT+9;++i) for (unsigned j=0;j<i;++j) {
        uintptr_t p=(uintptr_t)spans[i].data,q=(uintptr_t)spans[j].data;
        if (bytes[i] && bytes[j] && p<q+bytes[j] && q<p+bytes[i]) return bad(e,"DeltaNet block buffers overlap");
    }
    return LIE_OK;
}
lie_status lie_cuda_gdn_block_enqueue(const lie_cuda_gdn_block_args *a,lie_error *e) {
    lie_status s=lie_cuda_gdn_block_validate(a,e);if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_device(&a->gdn,e);if (s!=LIE_OK) return s;
    s=lie_cuda_qmm_enqueue(&a->input,e);if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_enqueue(&a->gdn,e);if (s!=LIE_OK) return s;
    return lie_cuda_qmm_enqueue_summed(&a->output,e);
}
