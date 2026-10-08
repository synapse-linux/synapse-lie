/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_PLE_FIXTURE_H
#define LIE_TEST_PLE_FIXTURE_H
#include "lie/cuda_ple.h"
#include <assert.h>
static void lie_test_ple_connect(lie_cuda_ple_args *a) {
    a->key.x=a->value.x=a->buffers[LIE_PLE_X];a->key.sums=a->value.sums=a->buffers[LIE_PLE_XS];
    a->key.output=a->buffers[LIE_PLE_KEYS];a->value.output=a->buffers[LIE_PLE_VALUES];
}
static lie_cuda_ple_args lie_test_ple_make(unsigned rows,unsigned dims,unsigned streams,unsigned heads,unsigned dh,unsigned taps,unsigned dil,unsigned mode,void *stream,lie_cuda_span (*alloc)(size_t)) {
    lie_cuda_ple_args a={.abi_version=LIE_CUDA_PLE_ABI,.struct_bytes=sizeof(a),.rows=rows,.dims=dims,.streams=streams,.heads=heads,.head_dim=dh,.taps=taps,.dilation=dil,.mode=mode,.epsilon=1e-6f,.embedding_scale=1.f,.stream=stream};
    lie_cuda_ple_sizes z;assert(lie_cuda_ple_layout(&a,&z,NULL)==LIE_OK);
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i)a.buffers[i]=alloc(z.bytes[i]);
    lie_cuda_qmm_args *q[]={&a.key,&a.value};
    for(unsigned i=0;i<2;++i) {
        *q[i]=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(*q[i]),.m=rows,.n=dims*(i?1:streams),.k=heads*dh,.input_stride=heads*dh,.mode=mode,.stream=stream};
        lie_cuda_qmm_sizes s;assert(lie_cuda_qmm_plan(q[i],&s,NULL)==LIE_OK);q[i]->words=alloc(s.words_bytes);q[i]->scales=alloc(s.parameter_bytes);q[i]->biases=alloc(s.parameter_bytes);
    }
    lie_test_ple_connect(&a);return a;
}
static void lie_test_ple_spans(lie_cuda_ple_args *a,lie_cuda_span **p) {
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i)p[i]=&a->buffers[i];
    lie_cuda_span *q[]={&a->key.words,&a->key.scales,&a->key.biases,&a->value.words,&a->value.scales,&a->value.biases};
    for(unsigned i=0;i<6;++i)p[LIE_PLE_BUFFER_COUNT+i]=q[i];
}
#endif
