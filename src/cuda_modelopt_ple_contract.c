/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::ple_block ModelOpt stage order.
 * Admission and ownership checks are LIE C17; numerical kernels stay on GPU. */
#include "lie/cuda_modelopt_ple.h"
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t size,unsigned alignment) {
    uintptr_t at=(uintptr_t)s.data;
    if(!size)return !at && !s.bytes;
    return at && !(at%alignment) && size<=s.bytes && size<=SIZE_MAX && size<=UINTPTR_MAX-at;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<y?y-x<an:x-y<bn);
}
lie_status lie_cuda_modelopt_ple_validate(const lie_cuda_modelopt_ple_args *a,
    lie_cuda_modelopt_ple_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_MODELOPT_PLE_ABI ||
       a->struct_bytes!=sizeof(*a) || a->inplace>1 || !a->ple.stream ||
       (a->ple.table_bits!=4 && a->ple.table_bits!=16))
        return invalid(e,"Invalid ModelOpt PLE ABI or stream");
    lie_cuda_modelopt_ple_sizes z;
    lie_status s=lie_cuda_ple_layout(&a->ple,&z.ple,e);if(s!=LIE_OK)return s;
    const unsigned align[]={4,2,2,16,4,16,16,16,4,4,4,2,16,16,4,16,16,4,4,4,4};
    lie_cuda_span loans[LIE_PLE_BUFFER_COUNT+4];uint64_t sizes[LIE_PLE_BUFFER_COUNT+4];
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i) {
        unsigned required=i==LIE_PLE_WORDS && a->ple.table_bits==16?2:align[i];
        if(!span(a->ple.buffers[i],z.ple.bytes[i],required))
            return invalid(e,"Invalid ModelOpt PLE canonical GPU buffer");
        loans[i]=a->ple.buffers[i];sizes[i]=z.ple.bytes[i];
    }
    if(a->inplace && a->ple.buffers[LIE_PLE_H].data!=a->ple.buffers[LIE_PLE_OUT].data)
        return invalid(e,"In-place ModelOpt PLE requires one residual");
    const lie_cuda_qwen_bf16_mm_args *mm[]={&a->key,&a->value};
    lie_cuda_qwen_bf16_mm_sizes *plans[]={&z.key,&z.value};
    for(unsigned i=0;i<2;++i) {
        const lie_cuda_qwen_bf16_mm_args *m=mm[i];
        s=lie_cuda_qwen_bf16_mm_validate(m,plans[i],e);if(s!=LIE_OK)return s;
        if(m->m!=a->ple.rows || m->n!=a->ple.dims*(i?1:a->ple.streams) ||
           m->k!=a->ple.heads*a->ple.head_dim || m->input_stride!=m->k ||
           m->output_f32 || m->stream!=a->ple.stream ||
           m->x.data!=a->ple.buffers[LIE_PLE_X].data ||
           m->output.data!=a->ple.buffers[i?LIE_PLE_VALUES:LIE_PLE_KEYS].data)
            return invalid(e,"ModelOpt PLE BF16 projection geometry differs");
        unsigned base=LIE_PLE_BUFFER_COUNT+i*2;
        loans[base]=m->weights;sizes[base]=plans[i]->weight_bytes;
        loans[base+1]=m->partials;sizes[base+1]=plans[i]->partial_bytes;
    }
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT+4;++i)
        for(unsigned j=0;j<i;++j)
            if(overlap(loans[i],sizes[i],loans[j],sizes[j]) &&
               !(a->inplace && i==LIE_PLE_OUT && j==LIE_PLE_H &&
                 loans[i].data==loans[j].data && sizes[i]==sizes[j]))
                return invalid(e,"ModelOpt PLE GPU loans overlap");
    *out=z;return LIE_OK;
}
