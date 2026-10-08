/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original component loading order: TensorFold v0.6.1 qwen4_exp/cuda/weights.py,
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; frozen LICENSE/NOTICE retained.
 * C17 owner/borrow/budget and failure retention are LIE-owned. */
#include "lie/cuda_qwen_weight_prepare.h"
#include "lie/cuda_weight_select.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
enum {MAX_LOANS=32,MAX_TEMPORARIES=16};
struct lie_cuda_qwen_weight_prepare {
    pthread_t owner;
    lie_cuda_weight_source *source;
    lie_cuda_memory *memory;
    void *stream;
    uint32_t pinned,failed,host_pending;
    lie_cuda_weight_tensor *loans[MAX_LOANS];
    lie_cuda_span temporary[MAX_TEMPORARIES];
    unsigned char constant_bytes[3][LIE_QWEN_NGRAM_HEADS*8];
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s;
}
static lie_status check(lie_cuda_qwen_weight_prepare *p,uint32_t allow_failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing CUDA weight preparation scope");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA weight preparation belongs to another thread");
    if(p->pinned) {
        lie_cuda_memory_status state;lie_status s=lie_cuda_memory_snapshot(p->memory,&state,e);if(s!=LIE_OK)return s;
    }
    if(!allow_failed && p->failed)return fail(e,LIE_BACKEND_FAILED,"CUDA weight preparation scope is poisoned");
    return LIE_OK;
}
size_t lie_cuda_qwen_weight_prepare_storage(void) {return sizeof(lie_cuda_qwen_weight_prepare);}
lie_status lie_cuda_qwen_weight_prepare_create(lie_cuda_weight_source *source,lie_cuda_memory *memory,uint64_t budget,
    lie_cuda_qwen_weight_prepare **out,lie_error *e) {
    if(!source || !memory || !out || *out)return fail(e,LIE_INVALID,"Invalid CUDA weight preparation parents or destination");
    if(sizeof(lie_cuda_qwen_weight_prepare)>budget)return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation metadata exceeds budget");
    lie_cuda_weight_source_state state;lie_status s=lie_cuda_weight_source_snapshot(source,&state,e);if(s!=LIE_OK)return s;
    if(state.failed)return fail(e,LIE_BACKEND_FAILED,"CUDA weight preparation source is poisoned");
    lie_cuda_qwen_weight_prepare *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA weight preparation scope");
    p->owner=pthread_self();p->source=source;p->memory=memory;p->failed=1;*out=p;
    s=lie_cuda_memory_pin(memory,&p->stream,e);if(s!=LIE_OK)return s;p->pinned=1;
    if(p->stream!=lie_cuda_weight_source_stream(source))return fail(e,LIE_INVALID,"CUDA weight preparation parents use different compute streams");
    p->failed=0;return LIE_OK;
}
static int valid_span(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%alignment) && bytes<=s.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
static lie_status target(lie_cuda_qwen_matrix *out,const lie_affine4_layout *l,lie_error *e) {
    if(!valid_span(out->words,l->words_bytes,4) ||
       !valid_span(out->scales,l->biases_offset-l->scales_offset,2) ||
       !valid_span(out->biases,l->bytes-l->biases_offset,2))
        return fail(e,LIE_INVALID,"Invalid preallocated CUDA weight matrix destination");
    out->layout=*l;return LIE_OK;
}
static lie_status allocate(lie_cuda_qwen_weight_prepare *p,uint64_t bytes,lie_cuda_span *out,lie_error *e) {
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)if(!p->temporary[i].data) {
        p->temporary[i].bytes=bytes;lie_status s=lie_cuda_memory_allocate(p->memory,bytes,&p->temporary[i].data,e);
        if(s==LIE_OK)*out=p->temporary[i];return s;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation temporary slots exhausted");
}
static lie_status release_temporary(lie_cuda_qwen_weight_prepare *p,lie_cuda_span span,lie_error *e) {
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)if(p->temporary[i].data==span.data) {
        lie_status s=lie_cuda_memory_retire(p->memory,(lie_cache_buffer){span.data,span.bytes},e);
        if(s==LIE_OK)p->temporary[i]=(lie_cuda_span){0};return s;
    }
    return fail(e,LIE_INVALID,"Unknown CUDA weight preparation temporary");
}
static lie_status affine(lie_cuda_qwen_weight_prepare *p,const lie_affine4 *a,lie_cuda_weight_stack_part *out,lie_error *e) {
    for(unsigned i=0;i+2<MAX_LOANS;++i)if(!p->loans[i] && !p->loans[i+1] && !p->loans[i+2])
        return lie_cuda_weight_source_affine(p->source,a,p->loans+i,out,e);
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation tensor slots exhausted");
}
static lie_status pack(lie_cuda_qwen_weight_prepare *p,const lie_cuda_weight_stack_part *part,uint32_t layout,
    lie_cuda_qwen_matrix *out,lie_error *e) {
    lie_cuda_weight_pack_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=part->rows,
        .columns=out->layout.columns,.layout=layout,.stream=p->stream,
        .words=part->words,.scales=part->scales,.biases=part->biases,
        .out_words=out->words,.out_scales=out->scales,.out_biases=out->biases};
    return lie_cuda_weight_pack_enqueue(&a,e);
}
static lie_status stack_raw(lie_cuda_qwen_weight_prepare *p,const lie_cuda_weight_stack_part *parts,uint32_t count,
    uint32_t columns,lie_cuda_weight_stack_part *out,lie_error *e) {
    lie_cuda_weight_stack_args a={.abi_version=1,.struct_bytes=sizeof(a),.columns=columns,
        .count=count,.stream=p->stream,.parts=parts};
    lie_affine4_layout raw;lie_status s=lie_cuda_weight_stack_plan(&a,&raw,e);if(s!=LIE_OK)return s;
    s=allocate(p,raw.words_bytes,&a.words,e);if(s!=LIE_OK)return s;
    s=allocate(p,raw.biases_offset-raw.scales_offset,&a.scales,e);if(s!=LIE_OK)return s;
    s=allocate(p,raw.bytes-raw.biases_offset,&a.biases,e);if(s!=LIE_OK)return s;
    s=lie_cuda_weight_stack_enqueue(&a,e);if(s!=LIE_OK)return s;
    *out=(lie_cuda_weight_stack_part){raw.rows,a.words,a.scales,a.biases};return LIE_OK;
}
static lie_status stack_pack(lie_cuda_qwen_weight_prepare *p,const lie_cuda_weight_stack_part *parts,uint32_t count,
    uint32_t layout,lie_cuda_qwen_matrix *out,lie_error *e) {
    lie_cuda_weight_stack_part part;lie_status s=stack_raw(p,parts,count,out->layout.columns,&part,e);if(s!=LIE_OK)return s;
    s=pack(p,&part,layout,out,e);if(s!=LIE_OK)return s;
    s=release_temporary(p,part.words,e);if(s!=LIE_OK)return s;
    s=release_temporary(p,part.scales,e);if(s!=LIE_OK)return s;
    return release_temporary(p,part.biases,e);
}
static lie_status norm(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *c,lie_qwen_norm_mode mode,
    lie_cuda_span output,lie_error *e) {
    if(!c->info || c->info->dtype!=LIE_WEIGHT_BF16 || !c->info->bytes || c->info->bytes%2 ||
       c->info->bytes/2>1048576)return fail(e,LIE_INVALID,"Unsupported CUDA weight norm source");
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,c,p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_weight_norm_args a={.abi_version=1,.struct_bytes=sizeof(a),.count=(uint32_t)(c->info->bytes/2),
            .add_one=mode==LIE_QWEN_NORM_DELTA,.stream=p->stream,
            .input=lie_cuda_weight_tensor_span(p->loans[i]),.output=output};
        if(a.add_one) {s=allocate(p,(uint64_t)a.count*4,&a.intermediate,e);if(s!=LIE_OK)return s;}
        s=lie_cuda_weight_norm_cast_enqueue(&a,e);if(s!=LIE_OK)return s;
        s=lie_cuda_weight_tensor_retire(p->loans+i,e);if(s!=LIE_OK)return s;
        s=lie_cuda_weight_norm_add_enqueue(&a,e);if(s!=LIE_OK)return s;
        return a.add_one?release_temporary(p,a.intermediate,e):LIE_OK;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation norm slots exhausted");
}
static lie_status retire_loans(lie_cuda_qwen_weight_prepare *p,lie_error *e) {
    for(unsigned i=0;i<MAX_LOANS;++i)if(p->loans[i]) {
        lie_status s=lie_cuda_weight_tensor_retire(p->loans+i,e);if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
static lie_status retire_all(lie_cuda_qwen_weight_prepare *p,lie_error *e) {
    lie_status s=retire_loans(p,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)if(p->temporary[i].data) {
        lie_status s=release_temporary(p,p->temporary[i],e);if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_hc_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_hc_weights *host,
    lie_qwen_norm_mode mode,lie_cuda_qwen_hc_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA))
        return fail(e,LIE_INVALID,"Invalid CUDA HC preparation request");
    lie_qwen_hc_weight_layout l;s=lie_qwen_hc_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_hc_sources sources;s=lie_qwen_hc_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(!valid_span(out->scale,l.scale_bytes,4))return fail(e,LIE_INVALID,"Invalid preallocated CUDA HC norm destination");
    s=target(&out->down_tiled,&l.down_tiled,e);if(s!=LIE_OK)return s;
    s=target(&out->up_tiled,&l.up_tiled,e);if(s!=LIE_OK)return s;
    s=target(&out->down,&l.down_frag,e);if(s!=LIE_OK)return s;
    s=target(&out->up,&l.up_frag,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part parts[2],up;uint32_t count=1;
    s=affine(p,sources.down,parts,e);if(s!=LIE_OK)goto failed;
    if(sources.inject) {s=affine(p,sources.inject,parts+1,e);if(s!=LIE_OK)goto failed;count=2;}
    s=affine(p,sources.up,&up,e);if(s!=LIE_OK)goto failed;
    s=stack_pack(p,parts,count,LIE_CUDA_WEIGHT_TILED,&out->down_tiled,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&up,LIE_CUDA_WEIGHT_TILED,&out->up_tiled,e);if(s!=LIE_OK)goto failed;
    s=norm(p,&sources.norm,mode,out->scale,e);if(s!=LIE_OK)goto failed;
    s=stack_pack(p,parts,count,LIE_CUDA_WEIGHT_FRAGMENT,&out->down,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&up,LIE_CUDA_WEIGHT_FRAGMENT,&out->up,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
static lie_cuda_span slice(lie_cuda_span s,size_t at,size_t bytes) {
    return (lie_cuda_span){(unsigned char*)s.data+at,bytes};
}
static lie_status raw_copy(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *c,lie_cuda_span output,lie_error *e) {
    if(!c->info || !valid_span(output,c->info->bytes,2))return fail(e,LIE_INVALID,"Invalid CUDA raw parameter destination");
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,c,p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_span input=lie_cuda_weight_tensor_span(p->loans[i]);
        cudaError_t code=cudaMemcpyAsync(output.data,input.data,(size_t)c->info->bytes,cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
        if(code==cudaSuccess)return LIE_OK;
        return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation parameter slots exhausted");
}
lie_status lie_cuda_qwen_gdn_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_gdn_weights *host,
    lie_cuda_qwen_branch_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid CUDA GDN preparation request");
    lie_qwen_gdn_weight_layout l;s=lie_qwen_gdn_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_branch_sources sources;s=lie_qwen_gdn_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(!valid_span(out->parameters,l.parameter_bytes,16))return fail(e,LIE_INVALID,"Invalid preallocated CUDA GDN parameter destination");
    s=target(&out->input,&l.input_frag,e);if(s!=LIE_OK)return s;
    s=target(&out->output,&l.output_frag,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part input[4],output;
    for(unsigned i=0;i<4;++i) {s=affine(p,sources.matrix[i],input+i,e);if(s!=LIE_OK)goto failed;}
    s=stack_pack(p,input,4,LIE_CUDA_WEIGHT_FRAGMENT,&out->input,e);if(s!=LIE_OK)goto failed;
    s=raw_copy(p,sources.parameter,slice(out->parameters,l.conv_offset,(size_t)sources.parameter[0].info->bytes),e);if(s!=LIE_OK)goto failed;
    s=affine(p,sources.matrix[4],&output,e);if(s!=LIE_OK)goto failed;
    s=norm(p,sources.parameter+1,LIE_QWEN_NORM_SCALE,slice(out->parameters,l.a_log_offset,(size_t)sources.parameter[1].info->bytes*2),e);if(s!=LIE_OK)goto failed;
    s=norm(p,sources.parameter+2,LIE_QWEN_NORM_SCALE,slice(out->parameters,l.dt_bias_offset,(size_t)sources.parameter[2].info->bytes*2),e);if(s!=LIE_OK)goto failed;
    s=raw_copy(p,sources.parameter+3,slice(out->parameters,l.norm_offset,(size_t)sources.parameter[3].info->bytes),e);if(s!=LIE_OK)goto failed;
    s=pack(p,&output,LIE_CUDA_WEIGHT_FRAGMENT,&out->output,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_mtp_fc_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_mtp_weights *host,
    lie_qwen_norm_mode mode,lie_cuda_qwen_mtp_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA))
        return fail(e,LIE_INVALID,"Invalid CUDA MTP FC preparation request");
    lie_qwen_mtp_weight_view l;s=lie_qwen_mtp_weights_view(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_mtp_sources sources;s=lie_qwen_mtp_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<2;++i) {
        if(!valid_span(out->norms[i],l.norm_bytes[i],4))return fail(e,LIE_INVALID,"Invalid preallocated CUDA MTP norm destination");
        s=target(out->fc+i,l.fc_frag+i,e);if(s!=LIE_OK)return s;
    }
    for(unsigned i=0;i<2;++i) {s=norm(p,sources.norm+i,mode,out->norms[i],e);if(s!=LIE_OK)goto failed;}
    for(unsigned i=0;i<2;++i) {
        lie_cuda_weight_stack_part part;s=affine(p,sources.fc[i],&part,e);if(s!=LIE_OK)goto failed;
        s=pack(p,&part,LIE_CUDA_WEIGHT_FRAGMENT,out->fc+i,e);if(s!=LIE_OK)goto failed;
    }
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_attn_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_attn_weights *host,
    lie_qwen_norm_mode mode,lie_cuda_qwen_branch_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA))
        return fail(e,LIE_INVALID,"Invalid CUDA attention preparation request");
    lie_qwen_attn_weight_layout l;s=lie_qwen_attn_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_branch_sources sources;s=lie_qwen_attn_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(!valid_span(out->parameters,l.parameter_bytes,16))return fail(e,LIE_INVALID,"Invalid preallocated CUDA attention parameter destination");
    s=target(&out->input,&l.input_frag,e);if(s!=LIE_OK)return s;
    s=target(&out->output,&l.output_frag,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part input[4],output;
    for(unsigned i=0;i<4;++i) {s=affine(p,sources.matrix[i],input+i,e);if(s!=LIE_OK)goto failed;}
    s=stack_pack(p,input,4,LIE_CUDA_WEIGHT_FRAGMENT,&out->input,e);if(s!=LIE_OK)goto failed;
    s=affine(p,sources.matrix[4],&output,e);if(s!=LIE_OK)goto failed;
    const size_t offsets[]={l.q_offset,l.k_offset,l.iq_offset,l.ik_offset};
    for(unsigned i=0;i<4;++i) {
        s=norm(p,sources.parameter+i,mode,slice(out->parameters,offsets[i],(size_t)sources.parameter[i].info->bytes*2),e);
        if(s!=LIE_OK)goto failed;
    }
    s=pack(p,&output,LIE_CUDA_WEIGHT_FRAGMENT,&out->output,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_matrix_prepare(lie_cuda_qwen_weight_prepare *p,const lie_affine4 *host,
    uint32_t layout,lie_cuda_qwen_matrix *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || (layout!=LIE_CUDA_WEIGHT_FRAGMENT && layout!=LIE_CUDA_WEIGHT_TILED))
        return fail(e,LIE_INVALID,"Invalid original CUDA affine projection preparation");
    lie_affine4_layout l;
    s=layout==LIE_CUDA_WEIGHT_FRAGMENT?lie_affine4_plan(lie_affine4_rows(host),lie_affine4_columns(host),1,&l,e):
        lie_affine4_tiled_plan(lie_affine4_rows(host),lie_affine4_columns(host),&l,e);
    if(s!=LIE_OK)return s;s=target(out,&l,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part part;s=affine(p,host,&part,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&part,layout,out,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_attn_rope_bind(lie_cuda_qwen_weight_prepare *p,const lie_qwen_attn_weights *host,
    lie_cuda_span frequencies,lie_cuda_qwen_branch_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || !valid_span(frequencies,32*4,4))return fail(e,LIE_INVALID,"Invalid original CUDA RoPE source");
    lie_qwen_attn_weight_layout l;s=lie_qwen_attn_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    if(!valid_span(out->parameters,l.parameter_bytes,16))return fail(e,LIE_INVALID,"Invalid original CUDA RoPE destination");
    cudaError_t code=cudaMemcpyAsync((unsigned char*)out->parameters.data+l.inv_offset,frequencies.data,
        32*4,cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
    if(code==cudaSuccess)return LIE_OK;p->failed=1;return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
static lie_status take_component(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *component,
    lie_cuda_span *out,lie_error *e) {
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,component,p->loans+i,e);if(s!=LIE_OK)return s;
        *out=lie_cuda_weight_tensor_span(p->loans[i]);return LIE_OK;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation component slots exhausted");
}
static lie_status affine_whole(lie_cuda_qwen_weight_prepare *p,const lie_affine4 *a,uint32_t experts,
    lie_cuda_weight_stack_part *out,lie_error *e) {
    lie_affine4_component component[3];lie_status s=lie_affine4_components(a,component,e);if(s!=LIE_OK)return s;
    uint64_t rows=(uint64_t)lie_affine4_rows(a)*experts;
    if(!experts || experts>1023 || rows>1048576)return fail(e,LIE_RESOURCE_LIMIT,"Complete routed CUDA expert array exceeds preparation bounds");
    for(unsigned i=0;i<3;++i)if(component[i].offset || component[i].tensor.bytes!=component[i].bytes*experts)
        return fail(e,LIE_INVALID,"Routed affine view is not the first plane of the complete expert tensor");
    for(unsigned i=0;i+2<MAX_LOANS;++i)if(!p->loans[i] && !p->loans[i+1] && !p->loans[i+2]) {
        lie_cuda_weight_stack_part selected;s=lie_cuda_weight_source_affine(p->source,a,p->loans+i,&selected,e);if(s!=LIE_OK)return s;
        *out=(lie_cuda_weight_stack_part){(uint32_t)rows,lie_cuda_weight_tensor_span(p->loans[i]),
            lie_cuda_weight_tensor_span(p->loans[i+1]),lie_cuda_weight_tensor_span(p->loans[i+2])};return LIE_OK;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation full expert slots exhausted");
}
static lie_status copy_device(lie_cuda_qwen_weight_prepare *p,lie_cuda_span out,lie_cuda_span in,uint64_t bytes,lie_error *e) {
    if(!valid_span(out,bytes,2) || !valid_span(in,bytes,2))return fail(e,LIE_INVALID,"Invalid original CUDA weight device copy extent");
    cudaError_t code=cudaMemcpyAsync(out.data,in.data,(size_t)bytes,cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
    return code==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
lie_status lie_cuda_qwen_moe_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_moe_weights *host,
    lie_cuda_span router,lie_cuda_span gate_up,lie_cuda_span down,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host)return fail(e,LIE_INVALID,"Missing original CUDA MoE weight binding");
    lie_qwen_moe_weight_layout l;s=lie_qwen_moe_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_moe_sources sources;s=lie_qwen_moe_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(!valid_span(router,l.router_bytes,2) || !valid_span(gate_up,(uint64_t)l.gate_up_expert_bytes*l.experts,4) ||
       !valid_span(down,(uint64_t)l.down_expert_bytes*l.experts,4))
        return fail(e,LIE_INVALID,"Invalid preallocated original CUDA MoE destinations");
    lie_cuda_span gate_rows;s=take_component(p,&sources.router,&gate_rows,e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_stack_part shared_gate;s=affine(p,sources.shared_gate,&shared_gate,e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_dequantize_args deq={.abi_version=1,.struct_bytes=sizeof(deq),.rows=1,.columns=l.dims,
        .stream=p->stream,.words=shared_gate.words,.scales=shared_gate.scales,.biases=shared_gate.biases};
    s=allocate(p,(uint64_t)l.dims*4,&deq.product,e);if(s!=LIE_OK)goto failed;
    s=allocate(p,(uint64_t)l.dims*4,&deq.sum,e);if(s!=LIE_OK)goto failed;
    s=allocate(p,(uint64_t)l.dims*2,&deq.output,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_weight_dequantize_enqueue(&deq,e);if(s!=LIE_OK)goto failed;
    s=copy_device(p,router,gate_rows,l.router_source_bytes,e);if(s!=LIE_OK)goto failed;
    s=copy_device(p,slice(router,l.router_source_bytes,(size_t)l.dims*2),deq.output,(uint64_t)l.dims*2,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,deq.product,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,deq.sum,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,deq.output,e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_stack_part tables[3];
    for(unsigned i=0;i<3;++i) {
        lie_cuda_weight_stack_part parts[2];
        s=affine_whole(p,sources.routed[i],sources.routed_experts,parts,e);if(s!=LIE_OK)goto failed;
        s=affine(p,sources.shared[i],parts+1,e);if(s!=LIE_OK)goto failed;
        s=stack_raw(p,parts,2,i==2?l.width:l.dims,tables+i,e);if(s!=LIE_OK)goto failed;
    }
    lie_cuda_expert_pack_args a={.abi_version=1,.struct_bytes=sizeof(a),.experts=l.experts,
        .rows=l.width,.columns=l.dims,.group=32,.stream=p->stream};
    lie_cuda_expert_pack_sizes sizes;s=lie_cuda_expert_pack_plan(&a,&sizes,e);if(s!=LIE_OK)goto failed;
    lie_cuda_span packed[2];
    for(unsigned i=0;i<2;++i) {
        s=allocate(p,sizes.output,packed+i,e);if(s!=LIE_OK)goto failed;
        a.words=tables[i].words;a.scales=tables[i].scales;a.biases=tables[i].biases;a.output=packed[i];
        s=lie_cuda_expert_pack_enqueue(&a,e);if(s!=LIE_OK)goto failed;
    }
    lie_cuda_expert_stack_args stack={.abi_version=1,.struct_bytes=sizeof(stack),.experts=l.experts,
        .rows=l.width,.columns=l.dims,.group=32,.matrices=2,.stream=p->stream,
        .input={packed[0],packed[1]},.output=gate_up};
    s=lie_cuda_expert_stack_enqueue(&stack,e);if(s!=LIE_OK)goto failed;
    a.rows=l.dims;a.columns=l.width;a.words=tables[2].words;a.scales=tables[2].scales;a.biases=tables[2].biases;a.output=down;
    s=lie_cuda_expert_pack_enqueue(&a,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_ple_check(lie_cuda_qwen_weight_prepare *p,const lie_qwen_model_weights *model,uint32_t ordinal,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    const lie_qwen_ple_weights *host=lie_qwen_model_weights_ple(model,ordinal);
    if(!host)return fail(e,LIE_INVALID,"Invalid original CUDA PLE constant ordinal");
    lie_qwen_ple_sources sources;s=lie_qwen_ple_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    lie_qwen_ple_constant_views views={0};
    for(unsigned i=0;i<3;++i) {
        if(sources.constant[i].info->bytes>sizeof(p->constant_bytes[i]))return fail(e,LIE_RESOURCE_LIMIT,"Original PLE constants exceed retained metadata buffer");
        views.data[i]=p->constant_bytes[i];views.bytes[i]=(size_t)sources.constant[i].info->bytes;
    }
    lie_qwen_model_weights_uncheck_ple(model,ordinal);
    for(unsigned i=0;i<3;++i) {
        lie_cuda_span device;s=take_component(p,sources.constant+i,&device,e);if(s!=LIE_OK)goto failed;
        p->host_pending=1;
        cudaError_t code=cudaMemcpyAsync(p->constant_bytes[i],device.data,views.bytes[i],cudaMemcpyDeviceToHost,(cudaStream_t)p->stream);
        if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
        code=cudaStreamSynchronize((cudaStream_t)p->stream);
        if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
        p->host_pending=0;
    }
    s=lie_qwen_model_weights_check_ple_views(model,ordinal,&views,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_ple_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_ple_weights *host,
    lie_qwen_norm_mode mode,lie_cuda_qwen_ple_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) || !lie_qwen_ple_weights_checked(host))
        return fail(e,LIE_INVALID,"Original CUDA PLE preparation requires verified constants and valid destinations");
    lie_qwen_ple_weight_layout l;s=lie_qwen_ple_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_ple_sources sources;s=lie_qwen_ple_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(!valid_span(out->parameters,l.parameter_bytes,16))return fail(e,LIE_INVALID,"Invalid preallocated CUDA PLE parameters");
    s=target(&out->key,&l.key_frag,e);if(s!=LIE_OK)return s;
    s=target(&out->value,&l.value_frag,e);if(s!=LIE_OK)return s;
    s=raw_copy(p,sources.parameter+3,slice(out->parameters,l.conv_offset,(size_t)sources.parameter[3].info->bytes),e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_stack_part part;s=affine(p,sources.key,&part,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&part,LIE_CUDA_WEIGHT_FRAGMENT,&out->key,e);if(s!=LIE_OK)goto failed;
    s=affine(p,sources.value,&part,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&part,LIE_CUDA_WEIGHT_FRAGMENT,&out->value,e);if(s!=LIE_OK)goto failed;
    const size_t offsets[]={0,l.query_norm_offset,l.conv_norm_offset};
    for(unsigned i=0;i<3;++i) {
        s=norm(p,sources.parameter+i,mode,slice(out->parameters,offsets[i],(size_t)sources.parameter[i].info->bytes*2),e);
        if(s!=LIE_OK)goto failed;
    }
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_layer_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_layer_weights *host,
    lie_qwen_norm_mode mode,lie_cuda_qwen_layer_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || !host->hc[0] || !host->hc[1] || !host->moe ||
       (host->gdn!=NULL)==(host->attention!=NULL) ||
       (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA))
        return fail(e,LIE_INVALID,"Invalid complete original CUDA layer composition");
    s=lie_cuda_qwen_hc_prepare(p,host->hc[0],mode,&out->hc[0],e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_qwen_hc_prepare(p,host->hc[1],mode,&out->hc[1],e);if(s!=LIE_OK)goto failed;
    s=host->gdn?lie_cuda_qwen_gdn_prepare(p,host->gdn,&out->branch,e):
        lie_cuda_qwen_attn_prepare(p,host->attention,mode,&out->branch,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_qwen_moe_prepare(p,host->moe,out->router,out->gate_up,out->down,e);if(s!=LIE_OK)goto failed;
    return LIE_OK;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_mtp_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_mtp_weights *host,
    lie_qwen_norm_mode mode,lie_cuda_qwen_mtp_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid complete original CUDA MTP preparation");
    lie_qwen_mtp_weight_view view;s=lie_qwen_mtp_weights_view(host,&view,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_mtp_fc_prepare(p,host,mode,out,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_qwen_layer_prepare(p,view.layer,mode,&out->layer,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_qwen_hc_prepare(p,view.mixer,mode,&out->mixer,e);if(s!=LIE_OK)goto failed;
    return LIE_OK;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_draft_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_draft_weights *host,
    uint32_t multiprocessors,uint32_t max_grid_y,lie_cuda_qwen_draft_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    const lie_affine4 *head=lie_qwen_draft_weights_head(host);
    if(!head || !out || !multiprocessors || !max_grid_y)return fail(e,LIE_INVALID,"Invalid original CUDA draft head preparation");
    lie_qwen_draft_weight_view view;s=lie_qwen_draft_weights_view(host,&view,e);if(s!=LIE_OK)return s;
    if(!valid_span(out->ids,view.ids_bytes,8))return fail(e,LIE_INVALID,"Original CUDA draft head requires resident I64 selection IDs");
    s=target(&out->head,&view.fragment,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_select_args select={.abi_version=1,.struct_bytes=sizeof(select),.source_rows=lie_affine4_rows(head),
        .rows=view.raw.rows,.columns=view.raw.columns/8,.scalar_bytes=4,.multiprocessors=multiprocessors,
        .max_grid_y=max_grid_y,.stream=p->stream,.indices=out->ids};
    lie_cuda_weight_select_sizes sizes;s=lie_cuda_weight_select_plan(&select,&sizes,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part full;s=affine(p,head,&full,e);if(s!=LIE_OK)goto failed;
    s=allocate(p,4,&select.guard,e);if(s!=LIE_OK)goto failed;
    cudaError_t code=cudaMemsetAsync(select.guard.data,0,4,(cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    lie_cuda_span input[]={full.words,full.scales,full.biases},selected[3];
    for(unsigned i=0;i<3;++i) {
        select.scalar_bytes=i?2:4;select.columns=view.raw.columns/(i?32:8);select.input=input[i];
        s=allocate(p,(uint64_t)view.raw.rows*select.columns*select.scalar_bytes,selected+i,e);if(s!=LIE_OK)goto failed;
        select.output=selected[i];s=lie_cuda_weight_select_enqueue(&select,e);if(s!=LIE_OK)goto failed;
    }
    s=retire_loans(p,e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_stack_part part={view.raw.rows,selected[0],selected[1],selected[2]};
    s=pack(p,&part,LIE_CUDA_WEIGHT_FRAGMENT,&out->head,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_weight_prepare_snapshot(lie_cuda_qwen_weight_prepare *p,lie_cuda_qwen_weight_prepare_state *out,lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight preparation snapshot");
    lie_cuda_qwen_weight_prepare_state state={.host_copy_pending=p->host_pending,.failed=p->failed,.metadata_bytes=sizeof(*p)};
    for(unsigned i=0;i<MAX_LOANS;++i)state.source_loans+=p->loans[i]!=NULL;
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)state.temporary_loans+=p->temporary[i].data!=NULL;
    *out=state;return LIE_OK;
}
lie_status lie_cuda_qwen_weight_prepare_close(lie_cuda_qwen_weight_prepare **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight preparation close handle");
    lie_cuda_qwen_weight_prepare *p=*out;if(!p)return LIE_OK;
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(p->host_pending) {
        cudaError_t code=cudaStreamSynchronize((cudaStream_t)p->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));p->host_pending=0;
    }
    s=retire_all(p,e);if(s!=LIE_OK)return s;
    if(p->pinned) {s=lie_cuda_memory_unpin(p->memory,e);if(s!=LIE_OK)return s;p->pinned=0;}
    free(p);*out=NULL;return LIE_OK;
}
