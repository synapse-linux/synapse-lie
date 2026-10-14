/* SPDX-License-Identifier: MIT */
#include "lie/cuda_ds4_dense_prefill.h"
#include <limits.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int region(uint64_t *cursor,uint64_t bytes,uint64_t *offset) {
    if(*cursor>UINT64_MAX-255u)return 0;
    const uint64_t aligned=(*cursor+255u)&~UINT64_C(255);
    if(bytes>UINT64_MAX-aligned)return 0;
    *offset=aligned;*cursor=aligned+bytes;return 1;
}
lie_status lie_cuda_ds4_dense_plan(uint32_t m,uint32_t n,uint32_t k,
    uint32_t type,uint32_t precision,lie_cuda_ds4_dense_sizes *out,lie_error *e) {
    if(!out||m<32u||m>INT_MAX||!n||n>INT_MAX||!k||k>INT_MAX||
       precision>LIE_DS4_DENSE_PEDANTIC||
       (type!=LIE_GGUF_F32&&type!=LIE_GGUF_F16&&type!=LIE_GGUF_Q8_0&&type!=LIE_GGUF_BF16&&type!=LIE_GGUF_Q4_0)||
       ((type==LIE_GGUF_Q8_0||type==LIE_GGUF_Q4_0)&&k%32u))
        return fail(e,LIE_INVALID,"Invalid DS4 dense prefill geometry");
    lie_cuda_ds4_dense_sizes z={0};
    z.kind=precision==LIE_DS4_DENSE_SOURCE&&type==LIE_GGUF_F16?LIE_DS4_DENSE_F16_COMPONENTS:
        precision==LIE_DS4_DENSE_SOURCE&&type==LIE_GGUF_Q8_0?LIE_DS4_DENSE_Q8_COMPONENTS:
        LIE_DS4_DENSE_F32_PRODUCT;
    const uint64_t xn=(uint64_t)m*k;
    const uint64_t rb=type==LIE_GGUF_Q8_0?(uint64_t)(k/32u)*34u:
        type==LIE_GGUF_Q4_0?(uint64_t)(k/32u)*18u:
        (uint64_t)k*(type==LIE_GGUF_F32?4u:2u);
    z.weight_bytes=rb*n;z.x_bytes=xn*2u;z.output_bytes=(uint64_t)m*n*4u;
    /* Same 32-MiB component / 64-MiB decoded-weight bound as the donor. */
    uint64_t bound=((z.kind==LIE_DS4_DENSE_Q8_COMPONENTS?UINT64_C(32):UINT64_C(64))*1048576u)/((uint64_t)k*4u);
    if(!bound)bound=1u;
    if(z.kind==LIE_DS4_DENSE_Q8_COMPONENTS&&bound>=64u)bound=bound/64u*64u;
    z.weight_tile=(uint32_t)(bound<n?bound:n);
    const uint64_t wn=(uint64_t)z.weight_tile*k;
    uint64_t end=LIE_CUDA_DS4_BLAS_WORKSPACE_BYTES;
    int ok;
    if(z.kind==LIE_DS4_DENSE_F32_PRODUCT) {
        ok=region(&end,xn*4u,&z.x_hi);
        if(type!=LIE_GGUF_F32)ok=ok&&region(&end,wn*4u,&z.w_hi);
    } else {
        ok=region(&end,xn*2u,&z.x_hi)&&region(&end,xn*2u,&z.x_lo)&&
            region(&end,(uint64_t)m*4u,&z.x_scale);
        if(z.kind==LIE_DS4_DENSE_Q8_COMPONENTS)
            ok=ok&&region(&end,wn*2u,&z.w_hi)&&region(&end,wn*2u,&z.w_lo)&&
                region(&end,(uint64_t)z.weight_tile*4u,&z.w_scale);
    }
    ok=ok&&region(&end,z.output_bytes,&z.result);
    if(!ok||end>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"DS4 dense prefill scratch size overflows");
    z.scratch_bytes=end;*out=z;return LIE_OK;
}
static int span(lie_cuda_span a,uint64_t bytes,uint32_t alignment) {
    const uintptr_t p=(uintptr_t)a.data;
    return p&&p%alignment==0&&bytes<=a.bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    const uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static lie_status validate(const lie_cuda_ds4_dense_args *a,
    lie_cuda_ds4_dense_sizes *out,lie_error *e,unsigned bound) {
    if(!a||!out||a->abi_version!=LIE_CUDA_DS4_DENSE_ABI||a->struct_bytes!=sizeof(*a)||
       !a->stream||(bound&&!a->handle)||a->input_stride<a->k||a->output_f32>1u||
       ((a->guard.data==NULL)!=(a->guard.bytes==0u)))
        return fail(e,LIE_INVALID,"Invalid DS4 dense prefill descriptor");
    lie_cuda_ds4_dense_sizes z;
    lie_status s=lie_cuda_ds4_dense_plan(a->m,a->n,a->k,a->weight_type,a->precision,&z,e);
    if(s!=LIE_OK)return s;
    z.x_bytes=((uint64_t)(a->m-1u)*a->input_stride+a->k)*2u;
    z.output_bytes=(uint64_t)a->m*a->n*(a->output_f32?4u:2u);
    const lie_cuda_span loans[]={a->x,a->weights,a->output,a->scratch,a->guard};
    const uint64_t required[]={z.x_bytes,z.weight_bytes,z.output_bytes,z.scratch_bytes,4u};
    const uint32_t alignment[]={2u,a->weight_type==LIE_GGUF_F32?4u:2u,
        a->output_f32?4u:2u,256u,4u};
    const char *names[]={"input","weight","output","scratch","guard"};
    for(unsigned i=0;i<(a->guard.data?5u:4u);++i) {
        if(i==3u&&!bound)continue;
        if(span(loans[i],required[i],alignment[i]))continue;
        if(e)snprintf(e->message,sizeof(e->message),
            "DS4 dense %s loan invalid: m=%u n=%u k=%u type=%u have=%llu need=%llu align=%u remainder=%u present=%u",
            names[i],a->m,a->n,a->k,a->weight_type,
            (unsigned long long)loans[i].bytes,(unsigned long long)required[i],alignment[i],
            (unsigned)((uintptr_t)loans[i].data%alignment[i]),loans[i].data!=NULL);
        return LIE_INVALID;
    }
    if(overlap(a->output,z.output_bytes,a->x,z.x_bytes)||
       overlap(a->output,z.output_bytes,a->weights,z.weight_bytes)||
       (bound&&(overlap(a->scratch,z.scratch_bytes,a->x,z.x_bytes)||
       overlap(a->scratch,z.scratch_bytes,a->weights,z.weight_bytes)||
       overlap(a->scratch,z.scratch_bytes,a->output,z.output_bytes)))||
       (a->guard.data&&((bound&&overlap(a->scratch,z.scratch_bytes,a->guard,4u))||
        overlap(a->output,z.output_bytes,a->guard,4u))))
        return fail(e,LIE_INVALID,"DS4 dense prefill scratch/output aliases an immutable loan");
    *out=z;return LIE_OK;
}

lie_status lie_cuda_ds4_dense_validate(const lie_cuda_ds4_dense_args *a,
    lie_cuda_ds4_dense_sizes *out,lie_error *e) {return validate(a,out,e,1u);}
lie_status lie_cuda_ds4_dense_validate_operands(const lie_cuda_ds4_dense_args *a,
    lie_cuda_ds4_dense_sizes *out,lie_error *e) {return validate(a,out,e,0u);}
