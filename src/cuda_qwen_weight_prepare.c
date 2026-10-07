/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original HC loading order: TensorFold v0.6.1 qwen4_exp/cuda/weights.py,
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; frozen LICENSE/NOTICE retained.
 * C17 owner/borrow/budget and failure retention are LIE-owned. */
#include "lie/cuda_qwen_weight_prepare.h"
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
    uint32_t pinned,failed;
    lie_cuda_weight_tensor *loans[MAX_LOANS];
    lie_cuda_span temporary[MAX_TEMPORARIES];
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
static lie_status stack_pack(lie_cuda_qwen_weight_prepare *p,const lie_cuda_weight_stack_part *parts,uint32_t count,
    uint32_t layout,lie_cuda_qwen_matrix *out,lie_error *e) {
    lie_cuda_weight_stack_args a={.abi_version=1,.struct_bytes=sizeof(a),.columns=out->layout.columns,
        .count=count,.stream=p->stream,.parts=parts};
    lie_affine4_layout raw;lie_status s=lie_cuda_weight_stack_plan(&a,&raw,e);if(s!=LIE_OK)return s;
    s=allocate(p,raw.words_bytes,&a.words,e);if(s!=LIE_OK)return s;
    s=allocate(p,raw.biases_offset-raw.scales_offset,&a.scales,e);if(s!=LIE_OK)return s;
    s=allocate(p,raw.bytes-raw.biases_offset,&a.biases,e);if(s!=LIE_OK)return s;
    s=lie_cuda_weight_stack_enqueue(&a,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part part={raw.rows,a.words,a.scales,a.biases};
    s=pack(p,&part,layout,out,e);if(s!=LIE_OK)return s;
    s=release_temporary(p,a.words,e);if(s!=LIE_OK)return s;
    s=release_temporary(p,a.scales,e);if(s!=LIE_OK)return s;
    return release_temporary(p,a.biases,e);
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
        return lie_cuda_weight_norm_enqueue(&a,e);
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation norm slots exhausted");
}
static lie_status retire_all(lie_cuda_qwen_weight_prepare *p,lie_error *e) {
    for(unsigned i=0;i<MAX_LOANS;++i)if(p->loans[i]) {
        lie_status s=lie_cuda_weight_tensor_retire(p->loans+i,e);if(s!=LIE_OK)return s;
    }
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
lie_status lie_cuda_qwen_weight_prepare_close(lie_cuda_qwen_weight_prepare **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight preparation close handle");
    lie_cuda_qwen_weight_prepare *p=*out;if(!p)return LIE_OK;
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    s=retire_all(p,e);if(s!=LIE_OK)return s;
    if(p->pinned) {s=lie_cuda_memory_unpin(p->memory,e);if(s!=LIE_OK)return s;p->pinned=0;}
    free(p);*out=NULL;return LIE_OK;
}
