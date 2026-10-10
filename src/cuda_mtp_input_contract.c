/* SPDX-License-Identifier: MIT */
#include "lie/cuda_mtp_input.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
lie_status lie_cuda_mtp_input_validate(const lie_cuda_mtp_input_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a))return bad(e,"Invalid MTP input ABI");
    lie_cuda_embedding_sizes emb;lie_cuda_rmsnorm_sizes norm[2];lie_cuda_qmm_sizes fc[2];lie_cuda_stream_add_sizes add;
    lie_status s=lie_cuda_embedding_validate(&a->embedding,&emb,e);if(s!=LIE_OK)return s;
    s=lie_cuda_stream_add_validate(&a->add,&add,e);if(s!=LIE_OK)return s;
    uint32_t rows=a->embedding.rows,dims=a->embedding.dims,streams=a->add.streams;
    if(a->embedding.copies!=1 || a->add.rows!=rows || a->add.dims!=dims || a->add.stream!=a->embedding.stream ||
       (uint64_t)rows*streams>65535)return bad(e,"MTP embedding and stream geometry differ");
    for(unsigned i=0;i<2;++i) {
        const lie_cuda_rmsnorm_args *n=a->norm+i;const lie_cuda_qmm_args *q=a->fc+i;uint32_t wide=dims*(i?streams:1);
        s=lie_cuda_rmsnorm_validate(n,norm+i,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qmm_validate(q,fc+i,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qmm_guard_validate(q,n->status,e);if(s!=LIE_OK)return s;
        if(n->rows!=rows || n->dims!=wide || norm[i].group!=wide || n->input_stride!=wide ||
           n->stream!=a->embedding.stream || q->stream!=n->stream || q->m!=rows*(i?streams:1) ||
           q->n!=dims || q->k!=dims || q->input_stride!=dims || q->output_f32 || q->mode!=a->fc[0].mode ||
           q->x.data!=n->output.data || q->sums.data!=n->sums.data)
            return bad(e,"MTP normalization or FC reshape differs from original");
    }
    if(a->norm[0].input.data!=a->embedding.output.data || a->norm[0].upstream_status.data!=a->embedding.status.data ||
       a->norm[1].upstream_status.data!=a->norm[0].status.data || a->norm[1].epsilon!=a->norm[0].epsilon ||
       a->add.embedding.data!=a->fc[0].output.data || a->add.hidden.data!=a->fc[1].output.data ||
       a->add.upstream_status.data!=a->norm[1].status.data)
        return bad(e,"MTP input stage connections differ");
    const lie_cuda_span b[]={a->embedding.ids,a->embedding.words,a->embedding.scales,a->embedding.biases,a->embedding.output,
        a->norm[0].scale,a->norm[0].output,a->norm[0].sums,a->fc[0].words,a->fc[0].scales,a->fc[0].biases,a->fc[0].output,
        a->norm[1].input,a->norm[1].scale,a->norm[1].output,a->norm[1].sums,a->fc[1].words,a->fc[1].scales,a->fc[1].biases,a->fc[1].output,
        a->add.output,a->embedding.status,a->norm[0].status,a->norm[1].status,a->add.status,a->embedding.upstream_status};
    const uint64_t bytes[]={emb.ids,emb.words,emb.parameters,emb.parameters,emb.output,norm[0].scale,norm[0].output,norm[0].sums,
        fc[0].words_bytes,fc[0].parameter_bytes,fc[0].parameter_bytes,fc[0].output_bytes,
        norm[1].input,norm[1].scale,norm[1].output,norm[1].sums,fc[1].words_bytes,fc[1].parameter_bytes,fc[1].parameter_bytes,fc[1].output_bytes,
        add.output,4,4,4,4,a->embedding.upstream_status.data?4u:0u};
    _Static_assert(sizeof(b)/sizeof(*b)==26,"MTP input canonical count");
    for(unsigned i=0;i<26;++i)for(unsigned j=0;j<i;++j) {
        uintptr_t p=(uintptr_t)b[i].data,q=(uintptr_t)b[j].data;
        if(bytes[i] && bytes[j] && p<q+bytes[j] && q<p+bytes[i])return bad(e,"MTP input canonical spans overlap");
    }
    return LIE_OK;
}
