/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_MODEL_IO_FIXTURE_H
#define LIE_TEST_MODEL_IO_FIXTURE_H
#include "lie/cuda_embedding.h"
#include "lie/cuda_head.h"
#include <assert.h>
static lie_cuda_head_args lie_test_head_make(unsigned rows,unsigned dims,unsigned copies,unsigned low,unsigned vocab,unsigned mode,void *stream,lie_cuda_span (*alloc)(size_t)) {
    lie_error e={0};lie_cuda_head_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .mixer={.abi_version=1,.struct_bytes=sizeof(lie_cuda_hc_args),.rows=rows,.dims=dims,.streams=copies,.low=low,.prefill=mode,.epsilon=1e-6f,.stream=stream}};
    lie_cuda_hc_sizes hs;assert(lie_cuda_hc_layout(&a.mixer,&hs,&e)==LIE_OK);
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)a.mixer.buffers[i]=alloc(hs.bytes[i]);
    a.projection=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_qmm_args),.m=rows,.n=vocab,.k=dims,.input_stride=dims,.mode=mode,.stream=stream,
        .x=a.mixer.buffers[LIE_HC_MIXED],.sums=a.mixer.buffers[LIE_HC_MIX_SUMS]};
    lie_cuda_qmm_sizes ps;assert(lie_cuda_qmm_plan(&a.projection,&ps,&e)==LIE_OK);
    a.projection.words=alloc(ps.words_bytes);a.projection.scales=alloc(ps.parameter_bytes);a.projection.biases=alloc(ps.parameter_bytes);a.projection.output=alloc(ps.output_bytes);
    a.upstream_status=alloc(4);a.status=alloc(4);return a;
}
static void lie_test_head_spans(lie_cuda_head_args *a,lie_cuda_span **p) {
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)p[i]=&a->mixer.buffers[i];
    lie_cuda_span *extra[]={&a->projection.words,&a->projection.scales,&a->projection.biases,&a->projection.output,&a->upstream_status,&a->status};
    for(unsigned i=0;i<6;++i)p[LIE_HC_BUFFER_COUNT+i]=extra[i];
}
#endif
