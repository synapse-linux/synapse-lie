/* SPDX-License-Identifier: MIT */
#include "lie/cuda_ple.h"
#include <math.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_ple_layout(const lie_cuda_ple_args *a,lie_cuda_ple_sizes *z,lie_error *e) {
    if(!a || !z || a->abi_version!=LIE_CUDA_PLE_ABI || a->struct_bytes!=sizeof(*a) || !a->rows || a->rows>65535 || !a->dims || a->dims>65536 || a->dims%512 ||
       !a->streams || a->streams>8 || (a->streams&(a->streams-1)) || !a->heads || a->heads>448 || !a->head_dim || a->head_dim>256 || a->head_dim%32 ||
       a->heads*a->head_dim>65536 || !a->taps || a->taps>32 || a->dilation<2 || a->dilation>8 || a->mode>1 ||
       (a->table_bits && a->table_bits!=4 && a->table_bits!=16) || !isfinite(a->epsilon) || a->epsilon<=0 || !isfinite(a->embedding_scale))
        return bad(e,"Invalid PLE ABI or geometry");
    uint64_t x=(uint64_t)a->rows*a->heads*a->head_dim,h=(uint64_t)a->rows*a->streams*a->dims,wide=(uint64_t)a->streams*a->dims;
    *z=(lie_cuda_ple_sizes){.tail_rows=(a->taps-1)*a->dilation};
    uint64_t n[]={x/2,x/16,x/16,x*2,x/8,h*2,(uint64_t)a->rows*a->dims*2,h*2,wide*4,wide*4,wide*4,wide*a->taps*2,
        wide*z->tail_rows*2,h*2,(uint64_t)a->rows*a->streams*4,h*2,h*2,4,4,4,4};
    if(a->table_bits==16) {n[LIE_PLE_WORDS]=x*2;n[LIE_PLE_SCALES]=n[LIE_PLE_BIASES]=0;}
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i)z->bytes[i]=n[i];
    return LIE_OK;
}
static void spans(const lie_cuda_ple_args *a,const lie_cuda_ple_sizes *z,lie_cuda_span *out,uint64_t *bytes) {
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i) { out[i]=a->buffers[i];bytes[i]=z->bytes[i]; }
    const lie_cuda_qmm_args *q[]={&a->key,&a->value};
    for(unsigned j=0;j<2;++j) { lie_cuda_qmm_sizes s;lie_cuda_qmm_plan(q[j],&s,NULL);unsigned i=LIE_PLE_BUFFER_COUNT+j*3;
        out[i]=q[j]->words;out[i+1]=q[j]->scales;out[i+2]=q[j]->biases;bytes[i]=s.words_bytes;bytes[i+1]=bytes[i+2]=s.parameter_bytes; }
}
static lie_status validate(const lie_cuda_ple_args *a,int inplace,lie_error *e) {
    lie_cuda_ple_sizes z;lie_status s=lie_cuda_ple_layout(a,&z,e);if(s!=LIE_OK)return s;
    if(!a->stream)return bad(e,"Missing PLE stream");
    const unsigned align[]={4,2,2,16,4,16,16,16,4,4,4,2,16,16,4,16,16,4,4,4,4};
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i) {
        uintptr_t p=(uintptr_t)a->buffers[i].data;uint64_t n=z.bytes[i];
        if(!n) { if(p || a->buffers[i].bytes)return bad(e,"Unused PLE buffer must be empty");continue; }
        unsigned alignment=i==LIE_PLE_WORDS && a->table_bits==16?2:align[i];
        if(!p || p%alignment || n>a->buffers[i].bytes || n>SIZE_MAX || n>UINTPTR_MAX-p)return bad(e,"Invalid PLE span");
    }
    const lie_cuda_qmm_args *q[]={&a->key,&a->value};
    for(unsigned i=0;i<2;++i) {
        lie_cuda_qmm_sizes qs;s=lie_cuda_qmm_validate(q[i],&qs,e);if(s!=LIE_OK)return s;
        if(q[i]->m!=a->rows || q[i]->n!=a->dims*(i?1:a->streams) || q[i]->k!=a->heads*a->head_dim || q[i]->input_stride!=q[i]->k ||
           q[i]->mode!=a->mode || q[i]->output_f32 || q[i]->stream!=a->stream || q[i]->x.data!=a->buffers[LIE_PLE_X].data ||
           q[i]->sums.data!=a->buffers[LIE_PLE_XS].data || q[i]->output.data!=a->buffers[i?LIE_PLE_VALUES:LIE_PLE_KEYS].data)
            return bad(e,"PLE projection geometry or connections differ");
        s=lie_cuda_qmm_guard_validate(q[i],a->buffers[LIE_PLE_EMBED_STATUS],e);if(s!=LIE_OK)return s;
    }
    lie_cuda_span b[27];uint64_t n[27];_Static_assert(LIE_PLE_BUFFER_COUNT+6==27,"PLE canonical count");spans(a,&z,b,n);
    for(unsigned i=0;i<27;++i)for(unsigned j=0;j<i;++j) { uintptr_t p=(uintptr_t)b[i].data,qv=(uintptr_t)b[j].data;
        if(n[i] && n[j] && p<qv+n[j] && qv<p+n[i] &&
           !(inplace && i==LIE_PLE_OUT && j==LIE_PLE_H && p==qv && n[i]==n[j]))return bad(e,"PLE canonical spans overlap"); }
    return LIE_OK;
}
lie_status lie_cuda_ple_validate(const lie_cuda_ple_args *a,lie_error *e) { return validate(a,0,e); }
lie_status lie_cuda_ple_inplace_validate(const lie_cuda_ple_args *a,lie_error *e) {
    lie_status s=validate(a,1,e);if(s!=LIE_OK)return s;
    return a->buffers[LIE_PLE_H].data==a->buffers[LIE_PLE_OUT].data?LIE_OK:bad(e,"In-place PLE requires one residual");
}
static lie_status prefix_validate(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span candidate,int inplace,lie_error *e) {
    lie_status s=inplace?lie_cuda_ple_inplace_validate(a,e):lie_cuda_ple_validate(a,e);if(s!=LIE_OK)return s;
    lie_cuda_ple_sizes z;lie_cuda_ple_layout(a,&z,e);uint64_t size=z.bytes[LIE_PLE_TAIL];uintptr_t p=(uintptr_t)candidate.data;
    if(keep>a->rows)return bad(e,"PLE accepted prefix exceeds candidate rows");
    if(!size)return p || candidate.bytes?bad(e,"Unused PLE prefix tail must be empty"):LIE_OK;
    if(!p || p%16 || size>candidate.bytes || size>UINTPTR_MAX-p)return bad(e,"Invalid PLE prefix destination");
    lie_cuda_span b[27];uint64_t n[27];spans(a,&z,b,n);
    for(unsigned i=0;i<27;++i) { uintptr_t q=(uintptr_t)b[i].data;if(n[i] && p<q+n[i] && q<p+size)return bad(e,"PLE prefix destination overlaps candidate inputs"); }
    return LIE_OK;
}

lie_status lie_cuda_ple_prefix_validate(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span candidate,lie_error *e) { return prefix_validate(a,keep,candidate,0,e); }
lie_status lie_cuda_ple_inplace_prefix_validate(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span candidate,lie_error *e) { return prefix_validate(a,keep,candidate,1,e); }
