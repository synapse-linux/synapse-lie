/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original component loading order: TensorFold v0.6.1 qwen4_exp/cuda/weights.py,
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; frozen LICENSE/NOTICE retained.
 * C17 owner/borrow/budget and failure retention are LIE-owned. */
#include "lie/cuda_qwen_weight_prepare.h"
#include "lie/cuda_weight_select.h"
#include "lie/cuda_i64.h"
#include "lie/cuda_cat.h"
#include "lie/cuda_reduce.h"
#include "lie/cuda_logprob_pointwise.h"
#include "lie/cuda_modelopt_face.h"
#include "lie/cuda_modelopt_prefill8w.h"
#include <cuda_runtime_api.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
enum {MAX_LOANS=32,MAX_TEMPORARIES=16};
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 &&
    sizeof(double)==8 && DBL_MANT_DIG==53,"Original IEEE F32/F64 preparation required");
struct lie_cuda_qwen_weight_prepare {
    pthread_t owner;
    lie_cuda_weight_source *source;
    lie_cuda_memory *memory;
    void *stream;
    uint32_t pinned,failed,host_pending,multiprocessors,max_grid_y;
    lie_cuda_row_reduce_device reduction_device;
    lie_cuda_weight_tensor *loans[MAX_LOANS];
    lie_cuda_span temporary[MAX_TEMPORARIES];
    unsigned char constant_bytes[3][LIE_QWEN_NGRAM_HEADS*8];
    float calibration_value,table_scale_value,rope_host[32];
    lie_cuda_span rope;
    uint32_t rope_ready;
    const lie_qwen_modelopt_ple_view *verified_modelopt_ple;
    lie_cuda_qwen_weight_resident resident;
    uint32_t modelopt_prefill_fp8;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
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
    int device;struct cudaDeviceProp properties;
    cudaError_t code=cudaGetDevice(&device);if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    code=cudaGetDeviceProperties(&properties,device);if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(properties.multiProcessorCount<=0 || properties.multiProcessorCount>65535 || properties.maxGridSize[1]<=0 ||
       properties.maxThreadsPerMultiProcessor<=0)
        return fail(e,LIE_INVALID,"Unsupported CUDA weight preparation device limits");
    p->multiprocessors=(uint32_t)properties.multiProcessorCount;p->max_grid_y=(uint32_t)properties.maxGridSize[1];
    p->reduction_device=(lie_cuda_row_reduce_device){p->multiprocessors,(uint32_t)properties.maxThreadsPerMultiProcessor};
    p->failed=0;return LIE_OK;
}
static int valid_span(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%alignment) && bytes<=s.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
static int span_overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an && bn && (x<=y?y-x<an:x-y<bn);
}
static lie_status target(lie_cuda_qwen_matrix *out,const lie_affine4_layout *l,lie_error *e) {
    if(!valid_span(out->words,l->words_bytes,4) ||
       !valid_span(out->scales,l->biases_offset-l->scales_offset,2) ||
       !valid_span(out->biases,l->bytes-l->biases_offset,2))
        return fail(e,LIE_INVALID,"Invalid preallocated CUDA weight matrix destination");
    out->layout=*l;return LIE_OK;
}
lie_status lie_cuda_qwen_weight_prepare_resident(lie_cuda_qwen_weight_prepare *p,const lie_cuda_qwen_weight_resident *r,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!r || r->abi_version!=1 || r->struct_bytes!=sizeof(*r) || !r->context || !r->allocate || !r->take || !r->adopt ||
       p->resident.allocate || p->host_pending || p->rope.data)
        return fail(e,LIE_INVALID,"Invalid or already selected persistent weight array backend");
    for(unsigned i=0;i<MAX_LOANS;++i)if(p->loans[i])return fail(e,LIE_INVALID,"Persistent array selection has active source loans");
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)if(p->temporary[i].data)return fail(e,LIE_INVALID,"Persistent array selection has active temporaries");
    p->resident=*r;return LIE_OK;
}
lie_status lie_cuda_qwen_weight_prepare_modelopt_prompt_precision(
    lie_cuda_qwen_weight_prepare *p,uint32_t prefill_fp8,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(prefill_fp8>1 || !p->resident.allocate || p->host_pending || p->rope.data)
        return fail(e,LIE_INVALID,"Invalid ModelOpt prompt precision selection");
    for(unsigned i=0;i<MAX_LOANS;++i)if(p->loans[i])
        return fail(e,LIE_INVALID,"ModelOpt prompt precision selection has active source loans");
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)if(p->temporary[i].data)
        return fail(e,LIE_INVALID,"ModelOpt prompt precision selection has active temporaries");
    p->modelopt_prefill_fp8=prefill_fp8;return LIE_OK;
}
static lie_status resident(lie_cuda_qwen_weight_prepare *p,uint64_t bytes,lie_cuda_span *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing persistent weight destination");
    if(out->data)return valid_span(*out,bytes,1)?LIE_OK:fail(e,LIE_INVALID,"Persistent weight destination is too small");
    if(!p->resident.allocate)return fail(e,LIE_INVALID,"Missing preallocated weight destination");
    return p->resident.allocate(p->resident.context,bytes,out,e);
}
static lie_status matrix_target(lie_cuda_qwen_weight_prepare *p,lie_cuda_qwen_matrix *out,const lie_affine4_layout *l,lie_error *e) {
    if(p->resident.allocate) {out->layout=*l;return LIE_OK;}
    return target(out,l,e);
}
static lie_cuda_span *parameter_output(lie_cuda_span composite,lie_cuda_span *arrays,uint32_t separate,
    uint32_t index,size_t offset,size_t bytes,lie_cuda_span *legacy) {
    if(separate)return arrays+index;
    *legacy=(lie_cuda_span){composite.data?(unsigned char*)composite.data+offset:NULL,bytes};return legacy;
}
static lie_status allocate(lie_cuda_qwen_weight_prepare *p,uint64_t bytes,lie_cuda_span *out,lie_error *e) {
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)if(!p->temporary[i].data) {
        p->temporary[i].bytes=bytes;lie_status s=lie_cuda_memory_allocate(p->memory,bytes,&p->temporary[i].data,e);
        if(s==LIE_OK)*out=p->temporary[i];
        return s;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation temporary slots exhausted");
}
static lie_status release_temporary(lie_cuda_qwen_weight_prepare *p,lie_cuda_span span,lie_error *e) {
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)if(p->temporary[i].data==span.data) {
        lie_status s=lie_cuda_memory_retire(p->memory,(lie_cache_buffer){span.data,span.bytes},e);
        if(s==LIE_OK)p->temporary[i]=(lie_cuda_span){0};
        return s;
    }
    return fail(e,LIE_INVALID,"Unknown CUDA weight preparation temporary");
}
static lie_status affine_at(lie_cuda_qwen_weight_prepare *p,const lie_affine4 *a,lie_cuda_weight_stack_part *out,
    uint32_t *first,lie_error *e) {
    for(unsigned i=0;i+2<MAX_LOANS;++i)if(!p->loans[i] && !p->loans[i+1] && !p->loans[i+2]) {
        lie_status s=lie_cuda_weight_source_affine(p->source,a,p->loans+i,out,e);
        if(s==LIE_OK && first)*first=i;
        return s;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation tensor slots exhausted");
}
static lie_status affine(lie_cuda_qwen_weight_prepare *p,const lie_affine4 *a,lie_cuda_weight_stack_part *out,lie_error *e) {
    return affine_at(p,a,out,NULL,e);
}
static lie_status pack(lie_cuda_qwen_weight_prepare *p,const lie_cuda_weight_stack_part *part,uint32_t layout,
    lie_cuda_qwen_matrix *out,lie_error *e) {
    if(p->resident.allocate) {
        lie_status s=resident(p,out->layout.words_bytes,&out->words,e);if(s!=LIE_OK)return s;
        s=resident(p,out->layout.biases_offset-out->layout.scales_offset,&out->scales,e);if(s!=LIE_OK)return s;
        s=resident(p,out->layout.bytes-out->layout.biases_offset,&out->biases,e);if(s!=LIE_OK)return s;
    }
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
    lie_cuda_span *output,lie_error *e) {
    if(!c || !output || !c->info || c->info->dtype!=LIE_WEIGHT_BF16 || !c->info->bytes || c->info->bytes%2 ||
       c->info->bytes/2>1048576)return fail(e,LIE_INVALID,"Unsupported CUDA weight norm source");
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,c,p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_weight_norm_args a={.abi_version=1,.struct_bytes=sizeof(a),.count=(uint32_t)(c->info->bytes/2),
            .add_one=mode==LIE_QWEN_NORM_DELTA,.stream=p->stream,
            .input=lie_cuda_weight_tensor_span(p->loans[i]),.output=*output};
        if(a.add_one) {s=allocate(p,(uint64_t)a.count*4,&a.intermediate,e);if(s!=LIE_OK)return s;}
        else {s=resident(p,(uint64_t)a.count*4,output,e);if(s!=LIE_OK)return s;a.output=*output;}
        s=lie_cuda_weight_norm_cast_enqueue(&a,e);if(s!=LIE_OK)return s;
        s=lie_cuda_weight_tensor_retire(p->loans+i,e);if(s!=LIE_OK)return s;
        if(a.add_one) {s=resident(p,(uint64_t)a.count*4,output,e);if(s!=LIE_OK)return s;a.output=*output;}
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
static lie_status modelopt_copy(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *c,
                                lie_cuda_span dst,lie_error *e) {
    if(!c || !c->info || !valid_span(dst,c->info->bytes,1))
        return fail(e,LIE_INVALID,"Invalid ModelOpt source copy destination");
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,c,p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_span src=lie_cuda_weight_tensor_span(p->loans[i]);
        cudaError_t code=cudaMemcpyAsync(dst.data,src.data,(size_t)c->info->bytes,
            cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        return lie_cuda_weight_tensor_retire(p->loans+i,e);
    }
    return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt source loan slots exhausted");
}
static uint32_t modelopt_raw_numeric_bytes(lie_weight_dtype dtype) {
    switch(dtype) {
    case LIE_WEIGHT_BOOL:case LIE_WEIGHT_U8:case LIE_WEIGHT_I8:
    case LIE_WEIGHT_F8_E4M3:return 1;
    case LIE_WEIGHT_U16:case LIE_WEIGHT_I16:case LIE_WEIGHT_F16:
    case LIE_WEIGHT_BF16:return 2;
    case LIE_WEIGHT_U32:case LIE_WEIGHT_I32:case LIE_WEIGHT_F32:return 4;
    case LIE_WEIGHT_U64:case LIE_WEIGHT_I64:case LIE_WEIGHT_F64:return 8;
    default:return 0;
    }
}
static lie_status modelopt_bf16(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *c,
                                uint64_t count,lie_cuda_span *out,lie_error *e) {
    uint32_t scalar=c && c->info?modelopt_raw_numeric_bytes(c->info->dtype):0;
    if(!scalar || !count || count>UINT32_MAX || c->info->bytes!=count*scalar)
        return fail(e,LIE_UNSUPPORTED,"Unsupported ModelOpt BF16 conversion source");
    lie_status s=allocate(p,count*2,out,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        s=lie_cuda_weight_source_component(p->source,c,p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_span src=lie_cuda_weight_tensor_span(p->loans[i]);
        lie_cuda_weight_bf16_cast_args a={.abi_version=1,.struct_bytes=sizeof(a),
            .count=(uint32_t)count,.dtype=c->info->dtype,.stream=p->stream,
            .input=src,.output=*out};
        s=lie_cuda_weight_bf16_cast_enqueue(&a,e);if(s!=LIE_OK)return s;
        return lie_cuda_weight_tensor_retire(p->loans+i,e);
    }
    return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt BF16 source loan slots exhausted");
}
static lie_status modelopt_cat_rows(lie_cuda_qwen_weight_prepare *p,lie_cuda_span first,uint32_t first_rows,
    lie_cuda_span second,uint32_t second_rows,uint32_t columns,lie_cuda_span output,lie_cuda_span guard,lie_error *e) {
    const lie_cuda_cat_input inputs[]={{first,first_rows,columns,0},{second,second_rows,columns,0}};
    lie_cuda_cat_args a={.abi_version=1,.struct_bytes=sizeof(a),.scalar_bytes=2,.dimension=0,.count=2,
        .multiprocessors=p->multiprocessors,.inputs=inputs,.stream=p->stream,.output=output,.guard=guard};
    return lie_cuda_cat_enqueue(&a,e);
}
static lie_status modelopt_plain_norm(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *c,
    uint32_t count,lie_qwen_norm_mode mode,lie_cuda_span *out,lie_error *e) {
    uint32_t scalar=c && c->info?modelopt_raw_numeric_bytes(c->info->dtype):0;
    if(!scalar || !count || count>1048576 || c->info->bytes!=(uint64_t)count*scalar)
        return fail(e,LIE_UNSUPPORTED,"Unsupported ModelOpt F32 parameter source");
    lie_cuda_span intermediate={0},*target=out;
    lie_status s;
    if(mode==LIE_QWEN_NORM_DELTA) {
        s=allocate(p,(uint64_t)count*4,&intermediate,e);if(s!=LIE_OK)return s;
        target=&intermediate;
    }
    s=resident(p,(uint64_t)count*4,out,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        s=lie_cuda_weight_source_component(p->source,c,p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_weight_plain_f32_args cast={.abi_version=1,.struct_bytes=sizeof(cast),
            .count=count,.dtype=c->info->dtype,.stream=p->stream,
            .input=lie_cuda_weight_tensor_span(p->loans[i]),.output=*target};
        s=lie_cuda_weight_plain_f32_enqueue(&cast,e);if(s!=LIE_OK)return s;
        s=lie_cuda_weight_tensor_retire(p->loans+i,e);if(s!=LIE_OK)return s;
        if(mode==LIE_QWEN_NORM_DELTA) {
            lie_cuda_weight_norm_args add={.abi_version=1,.struct_bytes=sizeof(add),
                .count=count,.add_one=1,.stream=p->stream,.intermediate=intermediate,.output=*out};
            s=lie_cuda_weight_norm_add_enqueue(&add,e);if(s!=LIE_OK)return s;
            return release_temporary(p,intermediate,e);
        }
        return LIE_OK;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt hyper-connection norm source slots exhausted");
}
lie_status lie_cuda_qwen_modelopt_hc_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_hc_view *host,lie_qwen_norm_mode mode,
    lie_cuda_qwen_modelopt_hc_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || host->has_inject>1 ||
       (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) ||
       !host->down.info || !host->up.info || !host->norm.info ||
       (host->has_inject && !host->inject.info) ||
       host->down.info->rank!=2 || host->up.info->rank!=2 ||
       (host->has_inject && host->inject.info->rank!=2))
        return fail(e,LIE_INVALID,"Invalid ModelOpt hyper-connection binding");
    const uint64_t wide=host->down.info->shape[1],low=host->down.info->shape[0];
    const uint64_t streams=host->has_inject?host->inject.info->shape[0]:
        (wide?host->up.info->shape[0]/wide:0);
    if(!wide || !low || wide>UINT32_MAX || low>UINT32_MAX ||
       host->up.info->shape[0]!=wide || host->up.info->shape[1]!=low ||
       (host->has_inject && (host->inject.info->shape[1]!=wide ||
        !streams || streams>UINT32_MAX-low)) ||
       (uint64_t)(low+(host->has_inject?streams:0))*wide>UINT32_MAX ||
       wide*low>UINT32_MAX || wide>1048576)
        return fail(e,LIE_INVALID,"ModelOpt hyper-connection geometry differs from BF16 forward");
    /* The no-injection mixer does not reveal stream count from its matrix
     * alone. The forward owner supplies its config; metadata records zero. */
    lie_cuda_span down={0},inject={0},guard={0};
    s=modelopt_bf16(p,&host->down,low*wide,&down,e);if(s!=LIE_OK)goto failed;
    if(host->has_inject) {
        s=modelopt_bf16(p,&host->inject,streams*wide,&inject,e);if(s!=LIE_OK)goto failed;
    }
    s=resident(p,(low+(host->has_inject?streams:0))*wide*2,&out->down,e);if(s!=LIE_OK)goto failed;
    if(span_overlap(out->down,(low+(host->has_inject?streams:0))*wide*2,down,low*wide*2) ||
       (host->has_inject && span_overlap(out->down,(low+streams)*wide*2,inject,streams*wide*2))) {
        s=fail(e,LIE_INVALID,"ModelOpt HC down destination overlaps source temporary");goto failed;
    }
    if(host->has_inject) {
        s=allocate(p,4,&guard,e);if(s!=LIE_OK)goto failed;
        cudaError_t code=cudaMemsetAsync(guard.data,0,4,(cudaStream_t)p->stream);
        if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
        s=modelopt_cat_rows(p,down,(uint32_t)low,inject,(uint32_t)streams,
            (uint32_t)wide,out->down,guard,e);if(s!=LIE_OK)goto failed;
    } else {
        cudaError_t code=cudaMemcpyAsync(out->down.data,down.data,(size_t)(low*wide*2),
            cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
        if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    }
    s=release_temporary(p,down,e);if(s!=LIE_OK)goto failed;
    if(host->has_inject) {s=release_temporary(p,inject,e);if(s!=LIE_OK)goto failed;}
    if(guard.data) {s=release_temporary(p,guard,e);if(s!=LIE_OK)goto failed;}
    lie_cuda_span up={0};
    s=modelopt_bf16(p,&host->up,wide*low,&up,e);if(s!=LIE_OK)goto failed;
    s=resident(p,wide*low*2,&out->up,e);if(s!=LIE_OK)goto failed;
    if(span_overlap(out->up,wide*low*2,up,wide*low*2) ||
       span_overlap(out->up,wide*low*2,out->down,(low+(host->has_inject?streams:0))*wide*2)) {
        s=fail(e,LIE_INVALID,"ModelOpt HC up destination overlaps resident or temporary");goto failed;
    }
    cudaError_t code=cudaMemcpyAsync(out->up.data,up.data,(size_t)(wide*low*2),
        cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    s=release_temporary(p,up,e);if(s!=LIE_OK)goto failed;
    s=resident(p,wide*4,&out->scale,e);if(s!=LIE_OK)goto failed;
    if(span_overlap(out->scale,wide*4,out->down,(low+(host->has_inject?streams:0))*wide*2) ||
       span_overlap(out->scale,wide*4,out->up,wide*low*2)) {
        s=fail(e,LIE_INVALID,"ModelOpt HC norm destination overlaps resident matrix");goto failed;
    }
    s=modelopt_plain_norm(p,&host->norm,(uint32_t)wide,mode,&out->scale,e);if(s!=LIE_OK)goto failed;
    out->wide=(uint32_t)wide;out->low=(uint32_t)low;
    out->streams=host->has_inject?(uint32_t)streams:0;
    out->has_inject=host->has_inject;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
static lie_status modelopt_table(lie_cuda_qwen_weight_prepare *p,lie_cuda_span input,uint32_t rows,
    uint32_t columns,lie_cuda_span *bits,lie_cuda_span *scale,lie_cuda_span *scale2,lie_error *e) {
    lie_cuda_bf16_fp4_table_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,
        .columns=columns,.stream=p->stream,.input=input};
    lie_cuda_bf16_fp4_table_sizes z;lie_status s=lie_cuda_bf16_fp4_table_plan(&a,&z,e);if(s!=LIE_OK)return s;
    s=resident(p,z.tiled,bits,e);if(s!=LIE_OK)return s;
    s=resident(p,z.scale,scale,e);if(s!=LIE_OK)return s;
    s=resident(p,z.scale2,scale2,e);if(s!=LIE_OK)return s;
    a.tiled=*bits;a.scale=*scale;a.scale2=*scale2;
    return lie_cuda_bf16_fp4_table_enqueue(&a,e);
}
static lie_status modelopt_router(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_view *v,lie_cuda_span *out,lie_error *e) {
    if(v->experts==UINT32_MAX || (uint64_t)(v->experts+1)*v->dims>UINT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt router exceeds CUDA cast domain");
    lie_cuda_span router={0},shared_gate={0},guard={0};
    lie_status s=modelopt_bf16(p,&v->router,(uint64_t)v->experts*v->dims,&router,e);if(s!=LIE_OK)return s;
    s=modelopt_bf16(p,&v->shared_gate,v->dims,&shared_gate,e);if(s!=LIE_OK)return s;
    s=resident(p,((uint64_t)v->experts+1)*v->dims*2,out,e);if(s!=LIE_OK)return s;
    s=allocate(p,4,&guard,e);if(s!=LIE_OK)return s;
    cudaError_t code=cudaMemsetAsync(guard.data,0,4,(cudaStream_t)p->stream);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    s=modelopt_cat_rows(p,router,v->experts,shared_gate,1,v->dims,*out,guard,e);if(s!=LIE_OK)return s;
    s=release_temporary(p,router,e);if(s!=LIE_OK)return s;
    s=release_temporary(p,shared_gate,e);if(s!=LIE_OK)return s;
    return release_temporary(p,guard,e);
}
lie_status lie_cuda_qwen_modelopt_plain_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_plain_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid ModelOpt router/shared preparation request");
    lie_qwen_modelopt_moe_view v;s=lie_qwen_modelopt_moe_weights_view(host,&v,e);if(s!=LIE_OK)return s;
    if(v.shared_fp8_route)return fail(e,LIE_UNSUPPORTED,"ModelOpt MXFP8 shared face preparation remains separate");
    if(v.shared_width>UINT32_MAX/2 ||
       (uint64_t)v.shared_width*v.dims>UINT32_MAX/2 ||
       (uint64_t)v.dims*v.shared_width>UINT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt router/shared geometry exceeds CUDA cast domain");
    lie_cuda_span gate={0},up={0},down={0},gate_up={0},guard={0};
    s=modelopt_router(p,&v,&out->router,e);if(s!=LIE_OK)goto failed;
    s=modelopt_bf16(p,&v.shared_plain[0],(uint64_t)v.shared_width*v.dims,&gate,e);if(s!=LIE_OK)goto failed;
    s=modelopt_bf16(p,&v.shared_plain[1],(uint64_t)v.shared_width*v.dims,&up,e);if(s!=LIE_OK)goto failed;
    s=modelopt_bf16(p,&v.shared_plain[2],(uint64_t)v.dims*v.shared_width,&down,e);if(s!=LIE_OK)goto failed;
    s=allocate(p,(uint64_t)v.shared_width*v.dims*4,&gate_up,e);if(s!=LIE_OK)goto failed;
    s=allocate(p,4,&guard,e);if(s!=LIE_OK)goto failed;
    cudaError_t code=cudaMemsetAsync(guard.data,0,4,(cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    s=modelopt_cat_rows(p,gate,v.shared_width,up,v.shared_width,v.dims,gate_up,guard,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,gate,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,up,e);if(s!=LIE_OK)goto failed;
    s=modelopt_table(p,gate_up,v.shared_width*2,v.dims,&out->gate_up_bits,
        &out->gate_up_scale,&out->gate_up_scale2,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,gate_up,e);if(s!=LIE_OK)goto failed;
    s=modelopt_table(p,down,v.dims,v.shared_width,&out->down_bits,
        &out->down_scale,&out->down_scale2,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
static lie_status modelopt_mx_face(lie_cuda_qwen_weight_prepare *p,const lie_qwen_dense_face *host,
    lie_cuda_qwen_modelopt_mx_face_weights *out,lie_error *e) {
    if(!host || !out || !host->parts || !host->columns || !host->rows)
        return fail(e,LIE_INVALID,"Invalid ModelOpt MXFP8 shared face");
    lie_cuda_mxfp8_face_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .rows=host->rows,.columns=host->columns,.stream=p->stream};
    lie_cuda_mxfp8_face_sizes z;lie_status s=lie_cuda_mxfp8_face_plan(&a,&z,e);if(s!=LIE_OK)return s;
    s=allocate(p,z.weight,&a.weight,e);if(s!=LIE_OK)return s;
    s=allocate(p,z.scale,&a.scale,e);if(s!=LIE_OK)return s;
    uint64_t row=0;
    for(uint32_t i=0;i<host->parts;++i) {
        const lie_qwen_dense_weight *part=&host->part[i];
        if(part->kind!=LIE_QWEN_DENSE_MXFP8 || part->columns!=host->columns ||
           !part->rows || row+part->rows>host->rows ||
           part->weight.info->bytes!=(uint64_t)part->rows*part->columns ||
           part->scale.info->bytes!=(uint64_t)part->rows*part->columns/32)
            return fail(e,LIE_INVALID,"Invalid ModelOpt MXFP8 shared face component");
        lie_cuda_span dst={(unsigned char*)a.weight.data+row*host->columns,
            (uint64_t)part->rows*host->columns};
        s=modelopt_copy(p,&part->weight,dst,e);if(s!=LIE_OK)return s;
        dst=(lie_cuda_span){(unsigned char*)a.scale.data+row*(host->columns/32),
            (uint64_t)part->rows*host->columns/32};
        s=modelopt_copy(p,&part->scale,dst,e);if(s!=LIE_OK)return s;
        row+=part->rows;
    }
    if(row!=host->rows)return fail(e,LIE_INVALID,"Incomplete ModelOpt MXFP8 face rows");
    s=resident(p,z.out_weight,&out->weight,e);if(s!=LIE_OK)return s;
    s=resident(p,z.out_scale,&out->scale,e);if(s!=LIE_OK)return s;
    a.out_weight=out->weight;a.out_scale=out->scale;
    s=lie_cuda_mxfp8_face_enqueue(&a,e);if(s!=LIE_OK)return s;
    out->rows=host->rows;out->columns=host->columns;out->padded_rows=z.padded_rows;
    s=release_temporary(p,a.weight,e);if(s!=LIE_OK)return s;
    return release_temporary(p,a.scale,e);
}
lie_status lie_cuda_qwen_modelopt_mx_shared_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_mx_shared_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid ModelOpt MXFP8 shared preparation request");
    lie_qwen_modelopt_moe_view v;s=lie_qwen_modelopt_moe_weights_view(host,&v,e);if(s!=LIE_OK)return s;
    if(!v.shared_fp8_route || v.shared_gate_up.parts!=2 || v.shared_down.parts!=1 ||
       v.shared_gate_up.part[0].kind!=LIE_QWEN_DENSE_MXFP8 ||
       v.shared_gate_up.part[1].kind!=LIE_QWEN_DENSE_MXFP8 ||
       v.shared_down.part[0].kind!=LIE_QWEN_DENSE_MXFP8)
        return fail(e,LIE_UNSUPPORTED,"ModelOpt shared face is not pure MXFP8");
    s=modelopt_router(p,&v,&out->router,e);if(s!=LIE_OK)goto failed;
    s=modelopt_mx_face(p,&v.shared_gate_up,&out->gate_up,e);if(s!=LIE_OK)goto failed;
    s=modelopt_mx_face(p,&v.shared_down,&out->down,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
static lie_status modelopt_block_face(lie_cuda_qwen_weight_prepare *p,const lie_qwen_dense_face *host,
    lie_cuda_qwen_modelopt_block_face_weights *out,lie_error *e) {
    if(!host || !out || !host->parts || !host->rows || !host->columns)
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 block shared face");
    lie_cuda_fp8_block_face_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .rows=host->rows,.columns=host->columns,.stream=p->stream};
    lie_cuda_fp8_block_face_sizes z;lie_status s=lie_cuda_fp8_block_face_plan(&a,&z,e);if(s!=LIE_OK)return s;
    s=allocate(p,z.weight,&a.weight,e);if(s!=LIE_OK)return s;
    s=allocate(p,z.row_scales,&a.row_scales,e);if(s!=LIE_OK)return s;
    uint64_t row=0;
    for(uint32_t i=0;i<host->parts;++i) {
        const lie_qwen_dense_weight *part=&host->part[i];
        if(part->kind!=LIE_QWEN_DENSE_FP8_BLOCK || part->columns!=host->columns ||
           !part->rows || row+part->rows>host->rows ||
           part->weight.info->bytes!=(uint64_t)part->rows*part->columns)
            return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 block face component");
        lie_cuda_span dst={(unsigned char*)a.weight.data+row*host->columns,
            (uint64_t)part->rows*host->columns};
        s=modelopt_copy(p,&part->weight,dst,e);if(s!=LIE_OK)return s;
        lie_cuda_fp8_block_expand_args expand={.abi_version=1,.struct_bytes=sizeof(expand),
            .rows=part->rows,.columns=part->columns,.dtype=part->scale.info->dtype,.stream=p->stream};
        lie_cuda_fp8_block_expand_sizes ez;
        s=lie_cuda_fp8_block_expand_plan(&expand,&ez,e);if(s!=LIE_OK)return s;
        if(part->scale.info->bytes!=ez.scale_inv)
            return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 block checkpoint scale bytes");
        s=allocate(p,ez.scale_inv,&expand.scale_inv,e);if(s!=LIE_OK)return s;
        s=modelopt_copy(p,&part->scale,expand.scale_inv,e);if(s!=LIE_OK)return s;
        expand.row_scales=(lie_cuda_span){(unsigned char*)a.row_scales.data+row*(host->columns/64)*4,
            ez.row_scales};
        s=lie_cuda_fp8_block_expand_enqueue(&expand,e);if(s!=LIE_OK)return s;
        s=release_temporary(p,expand.scale_inv,e);if(s!=LIE_OK)return s;
        row+=part->rows;
    }
    if(row!=host->rows)return fail(e,LIE_INVALID,"Incomplete ModelOpt FP8 block face rows");
    s=resident(p,z.out_weight,&out->weight,e);if(s!=LIE_OK)return s;
    s=resident(p,z.out_scale,&out->scale,e);if(s!=LIE_OK)return s;
    a.out_weight=out->weight;a.out_scale=out->scale;
    s=lie_cuda_fp8_block_face_enqueue(&a,e);if(s!=LIE_OK)return s;
    out->rows=host->rows;out->columns=host->columns;out->padded_rows=z.padded_rows;
    s=release_temporary(p,a.weight,e);if(s!=LIE_OK)return s;
    return release_temporary(p,a.row_scales,e);
}
lie_status lie_cuda_qwen_modelopt_block_shared_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_block_shared_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 block shared preparation request");
    lie_qwen_modelopt_moe_view v;s=lie_qwen_modelopt_moe_weights_view(host,&v,e);if(s!=LIE_OK)return s;
    if(!v.shared_fp8_route || v.shared_gate_up.parts!=2 || v.shared_down.parts!=1 ||
       v.shared_gate_up.part[0].kind!=LIE_QWEN_DENSE_FP8_BLOCK ||
       v.shared_gate_up.part[1].kind!=LIE_QWEN_DENSE_FP8_BLOCK ||
       v.shared_down.part[0].kind!=LIE_QWEN_DENSE_FP8_BLOCK)
        return fail(e,LIE_UNSUPPORTED,"ModelOpt shared face is not pure block FP8");
    s=modelopt_router(p,&v,&out->router,e);if(s!=LIE_OK)goto failed;
    s=modelopt_block_face(p,&v.shared_gate_up,&out->gate_up,e);if(s!=LIE_OK)goto failed;
    s=modelopt_block_face(p,&v.shared_down,&out->down,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
static lie_status modelopt_plain_face(lie_cuda_qwen_weight_prepare *p,const lie_qwen_dense_face *host,
    lie_cuda_qwen_modelopt_face_run *out,lie_error *e) {
    if(!host || !out || !host->parts || !host->rows || !host->columns ||
       (uint64_t)host->rows*host->columns>UINT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Invalid ModelOpt plain shared face geometry");
    uint64_t count=(uint64_t)host->rows*host->columns;
    lie_status s=resident(p,count*2,&out->weight,e);if(s!=LIE_OK)return s;
    uint64_t row=0;
    for(uint32_t i=0;i<host->parts;++i) {
        const lie_qwen_dense_weight *part=&host->part[i];
        if(part->kind!=LIE_QWEN_DENSE_PLAIN || !part->rows ||
           part->columns!=host->columns || row+part->rows>host->rows)
            return fail(e,LIE_INVALID,"Invalid ModelOpt plain shared face component");
        lie_cuda_span converted={0};
        s=modelopt_bf16(p,&part->weight,(uint64_t)part->rows*part->columns,&converted,e);
        if(s!=LIE_OK)return s;
        cudaError_t code=cudaMemcpyAsync((unsigned char*)out->weight.data+row*host->columns*2,
            converted.data,(size_t)converted.bytes,cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        s=release_temporary(p,converted,e);if(s!=LIE_OK)return s;
        row+=part->rows;
    }
    if(row!=host->rows)return fail(e,LIE_INVALID,"Incomplete ModelOpt plain shared face rows");
    out->kind=LIE_QWEN_DENSE_PLAIN;out->rows=host->rows;
    out->columns=host->columns;out->padded_rows=host->rows;
    return LIE_OK;
}
static lie_status modelopt_face_run_slice(const lie_qwen_dense_face *host,
    uint32_t first,uint32_t parts,lie_qwen_dense_kind kind,lie_qwen_dense_face *out,lie_error *e) {
    if(!host || !out || !parts || first>=host->parts || parts>host->parts-first)
        return fail(e,LIE_INVALID,"Invalid ModelOpt shared face run slice");
    *out=(lie_qwen_dense_face){.parts=parts,.columns=host->columns};
    for(uint32_t i=0;i<parts;++i) {
        const lie_qwen_dense_weight *part=&host->part[first+i];
        if(part->kind!=kind || part->rows>UINT32_MAX-out->rows)
            return fail(e,LIE_INVALID,"ModelOpt shared face run differs from binding");
        out->part[i]=*part;out->rows+=part->rows;
    }
    return LIE_OK;
}
static lie_status modelopt_face(lie_cuda_qwen_weight_prepare *p,const lie_qwen_dense_face *host,
    uint32_t force_lane,
    lie_cuda_qwen_modelopt_face_weights *out,lie_error *e) {
    if(!host || !out || force_lane>1 || !host->parts || !host->rows || !host->columns)
        return fail(e,LIE_INVALID,"Invalid ModelOpt shared face preparation");
    uint32_t mixed=0,mx=0;
    for(uint32_t i=0;i<host->parts;++i) {
        mixed|=host->part[i].kind==LIE_QWEN_DENSE_FP8_BLOCK;
        mx|=host->part[i].kind==LIE_QWEN_DENSE_MXFP8;
    }
    if(mx && mixed)return fail(e,LIE_INVALID,"ModelOpt face mixes MXFP8 and block FP8");
    uint32_t runs=mixed?host->runs:1;
    if(!runs || runs>LIE_QWEN_DENSE_FACE_PART_LIMIT)
        return fail(e,LIE_INVALID,"Invalid ModelOpt shared face run count");
    out->count=runs;out->rows=host->rows;out->columns=host->columns;
    out->force_lane=force_lane;
    uint32_t row=0;
    for(uint32_t i=0;i<runs;++i) {
        lie_qwen_dense_kind kind=mixed?host->run[i].kind:mx?LIE_QWEN_DENSE_MXFP8:LIE_QWEN_DENSE_PLAIN;
        lie_qwen_dense_face slice;
        lie_status s=modelopt_face_run_slice(host,mixed?host->run[i].first:0,
            mixed?host->run[i].parts:host->parts,kind,&slice,e);if(s!=LIE_OK)return s;
        if(mixed && slice.rows!=host->run[i].rows)
            return fail(e,LIE_INVALID,"ModelOpt shared face run row count differs from binding");
        lie_cuda_qwen_modelopt_face_run *run=&out->run[i];
        run->kind=kind;run->row_offset=row;run->mx_prompt_fold=0;
        run->prefill_groups=(lie_cuda_span){0};
        if(kind==LIE_QWEN_DENSE_PLAIN) {
            s=modelopt_plain_face(p,&slice,run,e);if(s!=LIE_OK)return s;
        } else if(kind==LIE_QWEN_DENSE_MXFP8) {
            lie_cuda_qwen_modelopt_mx_face_weights v={0};
            s=modelopt_mx_face(p,&slice,&v,e);if(s!=LIE_OK)return s;
            run->weight=v.weight;run->scale=v.scale;run->rows=v.rows;
            run->columns=v.columns;run->padded_rows=v.padded_rows;
            /* Mx8Linear.prefill tests every byte of its packed E8M0 scale
             * before selecting the prompt GEMM. The prepared run is already
             * on this stream; resolve the same GPU predicate once, before
             * any forward can bind an otherwise unknown dispatch. */
            if(!p->modelopt_prefill_fp8) {
                lie_cuda_span scratch={0};
                s=allocate(p,4,&scratch,e);if(s!=LIE_OK)return s;
                lie_cuda_modelopt_mx_fold_args fold={.abi_version=1,
                    .struct_bytes=sizeof(fold),.stream=p->stream,
                    .scale=run->scale,.scratch=scratch,
                    .scale_bytes=(uint64_t)run->padded_rows*run->columns/32};
                s=lie_cuda_modelopt_mx_fold(&fold,&run->mx_prompt_fold,e);
                if(s!=LIE_OK)return s;
                s=release_temporary(p,scratch,e);if(s!=LIE_OK)return s;
            }
        } else if(kind==LIE_QWEN_DENSE_FP8_BLOCK) {
            lie_cuda_qwen_modelopt_block_face_weights v={0};
            s=modelopt_block_face(p,&slice,&v,e);if(s!=LIE_OK)return s;
            run->weight=v.weight;run->scale=v.scale;run->rows=v.rows;
            run->columns=v.columns;run->padded_rows=v.padded_rows;
        } else return fail(e,LIE_INVALID,"Unknown ModelOpt shared face run kind");
        if(p->modelopt_prefill_fp8 && !force_lane && kind!=LIE_QWEN_DENSE_PLAIN) {
            lie_cuda_modelopt_fp8_groups_args groups={.abi_version=1,
                .struct_bytes=sizeof(groups),
                .mode=kind==LIE_QWEN_DENSE_MXFP8?
                    LIE_MODELOPT_FP8_GROUP_MX:LIE_MODELOPT_FP8_GROUP_BLOCK,
                .npad=run->padded_rows,.k=run->columns,.stream=p->stream,
                .source=run->scale};
            lie_cuda_modelopt_fp8_groups_sizes sizes;
            s=lie_cuda_modelopt_fp8_groups_plan(&groups,&sizes,e);if(s!=LIE_OK)return s;
            s=resident(p,sizes.group_bytes,&run->prefill_groups,e);if(s!=LIE_OK)return s;
            groups.groups=run->prefill_groups;
            s=lie_cuda_modelopt_fp8_groups_enqueue(&groups,e);if(s!=LIE_OK)return s;
        }
        if(run->rows>host->rows-row)
            return fail(e,LIE_INVALID,"ModelOpt shared face runs exceed total rows");
        row+=run->rows;
    }
    return row==host->rows?LIE_OK:fail(e,LIE_INVALID,"ModelOpt shared face runs omit rows");
}
lie_status lie_cuda_qwen_modelopt_dense_face_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_dense_face *host,lie_cuda_qwen_modelopt_face_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid ModelOpt dense face preparation request");
    s=modelopt_face(p,host,0,out,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
static lie_status modelopt_value_count(const lie_weight_component *c,uint32_t *out,lie_error *e) {
    uint32_t scalar=c && c->info?modelopt_raw_numeric_bytes(c->info->dtype):0;
    if(!scalar || !out)
        return fail(e,LIE_UNSUPPORTED,"Unsupported ModelOpt plain parameter source");
    if(!c->info->bytes || c->info->bytes%scalar || c->info->bytes/scalar>1048576)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt plain parameter exceeds GPU cast domain");
    *out=(uint32_t)(c->info->bytes/scalar);return LIE_OK;
}
static lie_status modelopt_resident_bf16(lie_cuda_qwen_weight_prepare *p,
    const lie_weight_component *c,uint32_t count,lie_cuda_span *out,lie_error *e) {
    lie_cuda_span converted={0};
    lie_status s=modelopt_bf16(p,c,count,&converted,e);if(s!=LIE_OK)return s;
    s=resident(p,(uint64_t)count*2,out,e);if(s!=LIE_OK)return s;
    if(span_overlap(*out,(uint64_t)count*2,converted,(uint64_t)count*2))
        return fail(e,LIE_INVALID,"ModelOpt resident BF16 destination overlaps conversion temporary");
    cudaError_t code=cudaMemcpyAsync(out->data,converted.data,(size_t)count*2,
        cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    return release_temporary(p,converted,e);
}
static lie_status modelopt_direct_bf16(lie_cuda_qwen_weight_prepare *p,
    const lie_weight_component *c,uint32_t count,lie_cuda_span *out,lie_error *e) {
    uint32_t scalar=c && c->info?modelopt_raw_numeric_bytes(c->info->dtype):0;
    if(!scalar || !out || !count || c->info->bytes!=(uint64_t)count*scalar)
        return fail(e,LIE_UNSUPPORTED,"Unsupported ModelOpt direct BF16 source");
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,c,p->loans+i,e);
        if(s!=LIE_OK)return s;
        if(c->info->dtype==LIE_WEIGHT_BF16 && p->resident.take && !out->data && !out->bytes) {
            s=p->resident.take(p->resident.context,p->loans+i,out,e);
            if(s!=LIE_OK)return s;
            return valid_span(*out,(uint64_t)count*2,2)?LIE_OK:
                fail(e,LIE_INVALID,"Detached ModelOpt BF16 tensor has invalid extent");
        }
        s=resident(p,(uint64_t)count*2,out,e);if(s!=LIE_OK)return s;
        lie_cuda_span input=lie_cuda_weight_tensor_span(p->loans[i]);
        if(span_overlap(*out,(uint64_t)count*2,input,c->info->bytes))
            return fail(e,LIE_INVALID,"ModelOpt BF16 output overlaps source loan");
        if(c->info->dtype==LIE_WEIGHT_BF16) {
            cudaError_t code=cudaMemcpyAsync(out->data,input.data,(size_t)count*2,
                cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
            if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        } else {
            lie_cuda_weight_bf16_cast_args cast={.abi_version=1,.struct_bytes=sizeof(cast),
                .count=count,.dtype=c->info->dtype,.stream=p->stream,
                .input=input,.output=*out};
            s=lie_cuda_weight_bf16_cast_enqueue(&cast,e);if(s!=LIE_OK)return s;
        }
        return lie_cuda_weight_tensor_retire(p->loans+i,e);
    }
    return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt BF16 source loan slots exhausted");
}
static lie_status gdn_channels(lie_cuda_qwen_weight_prepare *,const lie_qwen_branch_sources *,
    lie_cuda_span *,lie_cuda_span *,lie_error *);
static lie_status take_component(lie_cuda_qwen_weight_prepare *,const lie_weight_component *,
    lie_cuda_span *,lie_error *);
static lie_status select_rows(lie_cuda_qwen_weight_prepare *,lie_cuda_span,uint32_t,uint32_t,
    uint32_t,lie_cuda_span,lie_cuda_span,lie_cuda_span,lie_error *);
static lie_status modelopt_conv_select(lie_cuda_qwen_weight_prepare *p,
    const lie_weight_component *component,uint32_t rows,uint32_t taps,
    lie_cuda_span channels,lie_cuda_span guard,lie_cuda_span *out,lie_error *e) {
    uint32_t count;
    lie_status s=modelopt_value_count(component,&count,e);if(s!=LIE_OK)return s;
    if(count!=(uint64_t)rows*taps)
        return fail(e,LIE_INVALID,"ModelOpt GDN convolution shape differs from selected channels");
    lie_cuda_span source={0};
    if(component->info->dtype==LIE_WEIGHT_BF16) {
        s=take_component(p,component,&source,e);if(s!=LIE_OK)return s;
    } else {
        s=modelopt_bf16(p,component,count,&source,e);if(s!=LIE_OK)return s;
    }
    s=resident(p,(uint64_t)count*2,out,e);if(s!=LIE_OK)return s;
    s=select_rows(p,source,rows,taps,2,channels,*out,guard,e);if(s!=LIE_OK)return s;
    if(component->info->dtype!=LIE_WEIGHT_BF16) {
        s=release_temporary(p,source,e);if(s!=LIE_OK)return s;
    }
    return retire_loans(p,e);
}
lie_status lie_cuda_qwen_modelopt_branch_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_branch_view *host,uint32_t kind,lie_qwen_norm_mode mode,
    lie_cuda_qwen_modelopt_branch_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || (kind!=LIE_QWEN_LINEAR && kind!=LIE_QWEN_ATTENTION) ||
       (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA))
        return fail(e,LIE_INVALID,"Invalid ModelOpt branch preparation request");
    lie_cuda_span channels={0},guard={0};
    uint32_t conv_rows=0,conv_taps=0;
    if(kind==LIE_QWEN_LINEAR) {
        if(host->input.parts!=4 || !host->input.part[0].rows ||
           !host->input.part[1].rows ||
           host->input.part[1].rows>=host->input.part[0].rows ||
           (host->input.part[0].rows-host->input.part[1].rows)%2) {
            s=fail(e,LIE_INVALID,"Invalid ModelOpt GDN QKV channel partition");goto failed;
        }
        conv_rows=host->input.part[0].rows;
        uint32_t key_rows=(conv_rows-host->input.part[1].rows)/2;
        lie_qwen_branch_sources geometry={.key_rows=key_rows,
            .value_rows=host->input.part[1].rows,.conv_rows=conv_rows};
        s=gdn_channels(p,&geometry,&channels,&guard,e);if(s!=LIE_OK)goto failed;
        uint32_t count;s=modelopt_value_count(&host->parameter[0],&count,e);if(s!=LIE_OK)goto failed;
        if(!conv_rows || count%conv_rows || !count/conv_rows || count/conv_rows>32) {
            s=fail(e,LIE_INVALID,"Invalid ModelOpt GDN convolution taps");goto failed;
        }
        conv_taps=count/conv_rows;
    }
    s=modelopt_face(p,&host->input,0,&out->input,e);if(s!=LIE_OK)goto failed;
    if(kind==LIE_QWEN_ATTENTION) {
        /* attention_nvfp4 constructs both faces before its cscale calls. */
        s=modelopt_face(p,&host->output,0,&out->output,e);if(s!=LIE_OK)goto failed;
        for(uint32_t i=0;i<4;++i) {
            s=modelopt_value_count(&host->parameter[i],&out->parameter_count[i],e);if(s!=LIE_OK)goto failed;
            s=modelopt_plain_norm(p,&host->parameter[i],out->parameter_count[i],mode,
                &out->parameter[i],e);if(s!=LIE_OK)goto failed;
        }
    } else {
        /* gdn_nvfp4 reads conv, A_log, dt_bias and norm before its output face. */
        for(uint32_t i=0;i<4;++i) {
            s=modelopt_value_count(&host->parameter[i],&out->parameter_count[i],e);if(s!=LIE_OK)goto failed;
            s=i==0?modelopt_conv_select(p,&host->parameter[i],conv_rows,conv_taps,
                channels,guard,&out->parameter[i],e):
                i==3?modelopt_resident_bf16(p,&host->parameter[i],
                out->parameter_count[i],&out->parameter[i],e):
                modelopt_plain_norm(p,&host->parameter[i],out->parameter_count[i],
                LIE_QWEN_NORM_SCALE,&out->parameter[i],e);
            if(s!=LIE_OK)goto failed;
        }
    s=modelopt_face(p,&host->output,0,&out->output,e);if(s!=LIE_OK)goto failed;
    }
    out->kind=kind;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_modelopt_face_shared_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_face_shared_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid ModelOpt shared face preparation request");
    lie_qwen_modelopt_moe_view v;s=lie_qwen_modelopt_moe_weights_view(host,&v,e);if(s!=LIE_OK)return s;
    if(!v.shared_fp8_route)return fail(e,LIE_UNSUPPORTED,"ModelOpt shared gate does not select face route");
    s=modelopt_router(p,&v,&out->router,e);if(s!=LIE_OK)goto failed;
    s=modelopt_face(p,&v.shared_gate_up,0,&out->gate_up,e);if(s!=LIE_OK)goto failed;
    s=modelopt_face(p,&v.shared_down,0,&out->down,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
static uint32_t modelopt_scalar_cast(lie_weight_dtype dtype) {
    static const uint32_t ops[]={0,LIE_LPOINT_BOOL_F32,LIE_LPOINT_U8_F32,LIE_LPOINT_I8_F32,
        LIE_LPOINT_U16_F32,LIE_LPOINT_I16_F32,LIE_LPOINT_F16_F32,LIE_LPOINT_BF16_F32,
        LIE_LPOINT_U32_F32,LIE_LPOINT_I32_F32,0,LIE_LPOINT_U64_F32,LIE_LPOINT_I64_F32,
        LIE_LPOINT_F64_F32,LIE_LPOINT_F8_E4M3_F32};
    return dtype>=LIE_WEIGHT_BOOL && dtype<=LIE_WEIGHT_F8_E4M3?ops[dtype]:0;
}
static lie_status modelopt_global_scale_projection(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,uint32_t which,uint32_t experts,
    lie_cuda_span target,lie_error *e) {
    lie_cuda_span value={0},guard={0};lie_status s;
    for(uint32_t i=0;i<experts;++i) {
        lie_qwen_nvfp4_projection v;
        s=lie_qwen_modelopt_moe_weights_projection(host,i,which,&v,e);if(s!=LIE_OK)return s;
        const lie_weight_component *c=&v.global_scale;
        if(!c->info || c->info->bytes==0)return fail(e,LIE_INVALID,"Missing ModelOpt global expert scale");
        unsigned copied=0;
        for(unsigned loan=0;loan<MAX_LOANS;++loan)if(!p->loans[loan]) {
            s=lie_cuda_weight_source_component(p->source,c,p->loans+loan,e);if(s!=LIE_OK)return s;
            lie_cuda_span src=lie_cuda_weight_tensor_span(p->loans[loan]);
            if(c->info->dtype!=LIE_WEIGHT_F32) {
                uint32_t op=modelopt_scalar_cast(c->info->dtype);
                if(!op)return fail(e,LIE_INVALID,"Unsupported ModelOpt global expert scale dtype");
                if(!value.data) {s=allocate(p,4,&value,e);if(s!=LIE_OK)return s;}
                if(!guard.data) {s=allocate(p,4,&guard,e);if(s!=LIE_OK)return s;}
                cudaError_t code=cudaMemsetAsync(guard.data,0,4,(cudaStream_t)p->stream);
                if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
                lie_cuda_logprob_pointwise_args cast={.abi_version=1,.struct_bytes=sizeof(cast),
                    .op=op,.rows=1,.columns=1,.stream=p->stream,.inputs={src},.output=value,.guard=guard};
                s=lie_cuda_logprob_pointwise_enqueue(&cast,e);if(s!=LIE_OK)return s;
                src=value;
            }
            size_t offset=which==2?(size_t)i*4:((size_t)i*2+which)*4;
            cudaError_t code=cudaMemcpyAsync((unsigned char*)target.data+offset,src.data,4,
                cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
            if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
            s=lie_cuda_weight_tensor_retire(p->loans+loan,e);if(s!=LIE_OK)return s;
            copied=1;
            break;
        }
        if(!copied)return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt global scale loan slots exhausted");
    }
    if(value.data) {s=release_temporary(p,value,e);if(s!=LIE_OK)return s;}
    return guard.data?release_temporary(p,guard,e):LIE_OK;
}
static lie_status modelopt_source_projection(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,uint32_t which,uint32_t experts,
    uint32_t rows,uint32_t columns,lie_cuda_span scale_output,
    lie_cuda_nvfp4_expert_pack_args *a,lie_error *e) {
    *a=(lie_cuda_nvfp4_expert_pack_args){.abi_version=1,.struct_bytes=sizeof(*a),
        .experts=experts,.rows=rows,.columns=columns,.stream=p->stream};
    lie_cuda_nvfp4_expert_pack_sizes sizes;
    lie_status s=lie_cuda_nvfp4_expert_pack_plan(a,&sizes,e);if(s!=LIE_OK)return s;
    s=allocate(p,sizes.codes,&a->codes,e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<experts;++i) {
        lie_qwen_nvfp4_projection v;
        s=lie_qwen_modelopt_moe_weights_projection(host,i,which,&v,e);if(s!=LIE_OK)return s;
        if(v.rows!=rows || v.columns!=columns || v.codes.info->bytes!=sizes.codes/experts ||
           v.block_scale.info->bytes!=sizes.scales/experts)
            return fail(e,LIE_INVALID,"ModelOpt routed projection differs from pack geometry");
        lie_cuda_span dst={.data=(unsigned char*)a->codes.data+(size_t)i*v.codes.info->bytes,
            .bytes=v.codes.info->bytes};
        s=modelopt_copy(p,&v.codes,dst,e);if(s!=LIE_OK)return s;
    }
    s=allocate(p,sizes.scales,&a->scales,e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<experts;++i) {
        lie_qwen_nvfp4_projection v;
        s=lie_qwen_modelopt_moe_weights_projection(host,i,which,&v,e);if(s!=LIE_OK)return s;
        lie_cuda_span dst={.data=(unsigned char*)a->scales.data+(size_t)i*v.block_scale.info->bytes,
            .bytes=v.block_scale.info->bytes};
        s=modelopt_copy(p,&v.block_scale,dst,e);if(s!=LIE_OK)return s;
    }
    return modelopt_global_scale_projection(p,host,which,experts,scale_output,e);
}
static lie_status modelopt_pack_prepared(lie_cuda_qwen_weight_prepare *p,
    lie_cuda_nvfp4_expert_pack_args *a,lie_cuda_span *packed,uint32_t persistent,lie_error *e) {
    lie_cuda_nvfp4_expert_pack_sizes sizes;
    lie_status s=lie_cuda_nvfp4_expert_pack_plan(a,&sizes,e);if(s!=LIE_OK)return s;
    s=persistent?resident(p,sizes.output,packed,e):allocate(p,sizes.output,packed,e);if(s!=LIE_OK)return s;
    a->output=*packed;s=lie_cuda_nvfp4_expert_pack_enqueue(a,e);if(s!=LIE_OK)return s;
    s=release_temporary(p,a->codes,e);if(s!=LIE_OK)return s;
    return release_temporary(p,a->scales,e);
}
lie_status lie_cuda_qwen_modelopt_routed_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_routed_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid ModelOpt routed expert preparation request");
    lie_qwen_modelopt_moe_view v;s=lie_qwen_modelopt_moe_weights_view(host,&v,e);if(s!=LIE_OK)return s;
    if(!v.experts || !v.width || !v.dims)return fail(e,LIE_INVALID,"Invalid ModelOpt routed expert geometry");
    s=resident(p,(uint64_t)v.experts*8,&out->up_scale,e);if(s!=LIE_OK)goto failed;
    s=resident(p,(uint64_t)v.experts*4,&out->down_scale,e);if(s!=LIE_OK)goto failed;
    if(!valid_span(out->up_scale,(uint64_t)v.experts*8,4) ||
       !valid_span(out->down_scale,(uint64_t)v.experts*4,4)) {
        s=fail(e,LIE_INVALID,"Invalid resident ModelOpt expert scale arrays");goto failed;
    }
    lie_cuda_nvfp4_expert_pack_args projection[3]={0};
    for(uint32_t m=0;m<3;++m) {
        lie_cuda_span target=m==2?out->down_scale:out->up_scale;
        s=modelopt_source_projection(p,host,m,v.experts,m==2?v.dims:v.width,
            m==2?v.width:v.dims,target,&projection[m],e);if(s!=LIE_OK)goto failed;
    }
    lie_cuda_span gate={0},up={0};
    s=modelopt_pack_prepared(p,&projection[0],&gate,0,e);if(s!=LIE_OK)goto failed;
    s=modelopt_pack_prepared(p,&projection[1],&up,0,e);if(s!=LIE_OK)goto failed;
    lie_cuda_nvfp4_expert_stack_args stack={.abi_version=1,.struct_bytes=sizeof(stack),
        .experts=v.experts,.rows=v.width,.columns=v.dims,.stream=p->stream,.gate=gate,.up=up};
    lie_cuda_nvfp4_expert_pack_sizes sizes;
    s=lie_cuda_nvfp4_expert_pack_plan(&(lie_cuda_nvfp4_expert_pack_args){.abi_version=1,
        .struct_bytes=sizeof(lie_cuda_nvfp4_expert_pack_args),.experts=v.experts,
        .rows=v.width,.columns=v.dims},&sizes,e);if(s!=LIE_OK)goto failed;
    s=resident(p,sizes.output*2,&out->gate_up,e);if(s!=LIE_OK)goto failed;
    stack.output=out->gate_up;s=lie_cuda_nvfp4_expert_stack_enqueue(&stack,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,gate,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,up,e);if(s!=LIE_OK)goto failed;
    s=modelopt_pack_prepared(p,&projection[2],&out->down,1,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_modelopt_plain_moe_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_plain_moe_weights *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt plain MoE output");
    lie_status s=lie_cuda_qwen_modelopt_plain_prepare(p,host,&out->plain,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_qwen_modelopt_routed_prepare(p,host,&out->routed,e);
}
lie_status lie_cuda_qwen_modelopt_mx_moe_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_mx_moe_weights *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt MXFP8 MoE output");
    lie_status s=lie_cuda_qwen_modelopt_mx_shared_prepare(p,host,&out->shared,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_qwen_modelopt_routed_prepare(p,host,&out->routed,e);
}
lie_status lie_cuda_qwen_modelopt_block_moe_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_block_moe_weights *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt FP8 block MoE output");
    lie_status s=lie_cuda_qwen_modelopt_block_shared_prepare(p,host,&out->shared,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_qwen_modelopt_routed_prepare(p,host,&out->routed,e);
}
lie_status lie_cuda_qwen_modelopt_face_moe_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_moe_weights *host,lie_cuda_qwen_modelopt_face_moe_weights *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt shared-face MoE output");
    lie_status s=lie_cuda_qwen_modelopt_face_shared_prepare(p,host,&out->shared,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_qwen_modelopt_routed_prepare(p,host,&out->routed,e);
}
lie_status lie_cuda_qwen_modelopt_layer_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_layer_view *host,lie_qwen_norm_mode mode,
    lie_cuda_qwen_modelopt_layer_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || !host->moe ||
       (host->kind!=LIE_QWEN_LINEAR && host->kind!=LIE_QWEN_ATTENTION) ||
       (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA))
        return fail(e,LIE_INVALID,"Invalid complete ModelOpt decoder layer request");
    s=lie_cuda_qwen_modelopt_hc_prepare(p,&host->hc[0],mode,&out->hc[0],e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_qwen_modelopt_hc_prepare(p,&host->hc[1],mode,&out->hc[1],e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_qwen_modelopt_branch_prepare(p,&host->branch,host->kind,mode,
        &out->branch,e);if(s!=LIE_OK)goto failed;
    lie_qwen_modelopt_moe_view v;
    s=lie_qwen_modelopt_moe_weights_view(host->moe,&v,e);if(s!=LIE_OK)goto failed;
    if(v.shared_fp8_route)
        s=lie_cuda_qwen_modelopt_face_moe_prepare(p,host->moe,&out->moe.face,e);
    else
        s=lie_cuda_qwen_modelopt_plain_moe_prepare(p,host->moe,&out->moe.plain,e);
    if(s!=LIE_OK)goto failed;
    out->kind=host->kind;out->shared_face=v.shared_fp8_route;
    return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_modelopt_embedding_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_global_view *host,
    lie_cuda_qwen_modelopt_embedding_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || !host->embedding.info || host->embedding.info->rank!=2 ||
       !host->embedding.info->shape[0] || !host->embedding.info->shape[1] ||
       host->embedding.info->shape[0]>UINT32_MAX ||
       host->embedding.info->shape[1]>UINT32_MAX ||
       host->embedding.info->shape[0]*host->embedding.info->shape[1]>UINT32_MAX)
        return fail(e,LIE_INVALID,"Invalid ModelOpt BF16 embedding geometry");
    const uint32_t vocab=(uint32_t)host->embedding.info->shape[0];
    const uint32_t hidden=(uint32_t)host->embedding.info->shape[1];
    const uint32_t count=vocab*hidden;
    uint32_t scalar=modelopt_raw_numeric_bytes(host->embedding.info->dtype);
    if(!scalar)
        return fail(e,LIE_UNSUPPORTED,"Unsupported ModelOpt embedding source dtype");
    if(host->embedding.info->bytes!=(uint64_t)count*scalar)
        return fail(e,LIE_INVALID,"ModelOpt embedding source extent differs from shape");
    if(host->embedding.info->dtype==LIE_WEIGHT_BF16 && p->resident.take &&
       !out->embedding.data && !out->embedding.bytes) {
        unsigned found=0;
        for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
            found=1;
            s=lie_cuda_weight_source_component(p->source,&host->embedding,p->loans+i,e);
            if(s!=LIE_OK)goto failed;
            s=p->resident.take(p->resident.context,p->loans+i,&out->embedding,e);
            if(s!=LIE_OK)goto failed;
            if(!valid_span(out->embedding,(uint64_t)count*2,2)) {
                s=fail(e,LIE_INVALID,"Detached ModelOpt embedding has invalid extent");goto failed;
            }
            break;
        }
        if(!found) {s=fail(e,LIE_RESOURCE_LIMIT,"ModelOpt embedding source slots exhausted");goto failed;}
    } else {
        s=resident(p,(uint64_t)count*2,&out->embedding,e);if(s!=LIE_OK)goto failed;
        unsigned found=0;
        for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
            found=1;
            s=lie_cuda_weight_source_component(p->source,&host->embedding,p->loans+i,e);
            if(s!=LIE_OK)goto failed;
            lie_cuda_weight_bf16_cast_args cast={.abi_version=1,.struct_bytes=sizeof(cast),
                .count=count,.dtype=host->embedding.info->dtype,.stream=p->stream,
                .input=lie_cuda_weight_tensor_span(p->loans[i]),.output=out->embedding};
            s=lie_cuda_weight_bf16_cast_enqueue(&cast,e);if(s!=LIE_OK)goto failed;
            s=lie_cuda_weight_tensor_retire(p->loans+i,e);if(s!=LIE_OK)goto failed;
            break;
        }
        if(!found) {s=fail(e,LIE_RESOURCE_LIMIT,"ModelOpt embedding source slots exhausted");goto failed;}
    }
    s=retire_all(p,e);if(s!=LIE_OK)goto failed;
    out->vocab=vocab;out->hidden=hidden;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_modelopt_tail_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_global_view *host,lie_qwen_norm_mode mode,
    lie_cuda_qwen_modelopt_tail_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || !host->head.weight.info ||
       (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA))
        return fail(e,LIE_INVALID,"Invalid ModelOpt global mixer/head request");
    s=lie_cuda_qwen_modelopt_hc_prepare(p,&host->mixer,mode,&out->mixer,e);if(s!=LIE_OK)goto failed;
    lie_qwen_dense_face head={.parts=1,.runs=1,.rows=host->head.rows,
        .columns=host->head.columns,.part={host->head}};
    head.run[0]=(lie_qwen_dense_run){.kind=host->head.kind,.first=0,.parts=1,.rows=host->head.rows};
    s=modelopt_face(p,&head,host->head_block_fp8,&out->head,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_hc_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_hc_weights *host,
    lie_qwen_norm_mode mode,lie_cuda_qwen_hc_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA))
        return fail(e,LIE_INVALID,"Invalid CUDA HC preparation request");
    lie_qwen_hc_weight_layout l;s=lie_qwen_hc_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_hc_sources sources;s=lie_qwen_hc_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(!p->resident.allocate && !valid_span(out->scale,l.scale_bytes,4))return fail(e,LIE_INVALID,"Invalid preallocated CUDA HC norm destination");
    s=matrix_target(p,&out->down_tiled,&l.down_tiled,e);if(s!=LIE_OK)return s;
    s=matrix_target(p,&out->up_tiled,&l.up_tiled,e);if(s!=LIE_OK)return s;
    s=matrix_target(p,&out->down,&l.down_frag,e);if(s!=LIE_OK)return s;
    s=matrix_target(p,&out->up,&l.up_frag,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part parts[2],up;uint32_t count=1;
    s=affine(p,sources.down,parts,e);if(s!=LIE_OK)goto failed;
    if(sources.inject) {s=affine(p,sources.inject,parts+1,e);if(s!=LIE_OK)goto failed;count=2;}
    s=affine(p,sources.up,&up,e);if(s!=LIE_OK)goto failed;
    s=stack_pack(p,parts,count,LIE_CUDA_WEIGHT_TILED,&out->down_tiled,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&up,LIE_CUDA_WEIGHT_TILED,&out->up_tiled,e);if(s!=LIE_OK)goto failed;
    s=norm(p,&sources.norm,mode,&out->scale,e);if(s!=LIE_OK)goto failed;
    s=stack_pack(p,parts,count,LIE_CUDA_WEIGHT_FRAGMENT,&out->down,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&up,LIE_CUDA_WEIGHT_FRAGMENT,&out->up,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
static lie_status raw_copy(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *c,lie_cuda_span *output,lie_error *e) {
    if(!c || !c->info || !output || (!p->resident.take && !valid_span(*output,c->info->bytes,2)))return fail(e,LIE_INVALID,"Invalid CUDA raw parameter destination");
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,c,p->loans+i,e);if(s!=LIE_OK)return s;
        if(p->resident.take)return p->resident.take(p->resident.context,p->loans+i,output,e);
        lie_cuda_span input=lie_cuda_weight_tensor_span(p->loans[i]);
        cudaError_t code=cudaMemcpyAsync(output->data,input.data,(size_t)c->info->bytes,cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
        if(code==cudaSuccess)return LIE_OK;
        return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation parameter slots exhausted");
}
static lie_status i64(lie_cuda_qwen_weight_prepare *p,uint32_t op,uint32_t count,int64_t scalar,
    lie_cuda_span input,lie_cuda_span output,lie_cuda_span guard,lie_error *e) {
    lie_cuda_i64_args a={.abi_version=1,.struct_bytes=sizeof(a),.op=op,.count=count,.scalar=scalar,
        .stream=p->stream,.input=input,.output=output,.guard=guard};
    return lie_cuda_i64_enqueue(&a,e);
}
static lie_status gdn_channels(lie_cuda_qwen_weight_prepare *p,const lie_qwen_branch_sources *sources,
    lie_cuda_span *channels,lie_cuda_span *guard,lie_error *e) {
    lie_cuda_span q_rows,v_range,v_rows,k_rows;
    lie_status s=allocate(p,4,guard,e);if(s!=LIE_OK)return s;
    cudaError_t code=cudaMemsetAsync(guard->data,0,4,(cudaStream_t)p->stream);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    s=allocate(p,(uint64_t)sources->key_rows*8,&q_rows,e);if(s!=LIE_OK)return s;
    s=i64(p,LIE_CUDA_I64_ARANGE,sources->key_rows,0,(lie_cuda_span){0},q_rows,*guard,e);if(s!=LIE_OK)return s;
    s=allocate(p,(uint64_t)sources->value_rows*8,&v_range,e);if(s!=LIE_OK)return s;
    s=i64(p,LIE_CUDA_I64_ARANGE,sources->value_rows,0,(lie_cuda_span){0},v_range,*guard,e);if(s!=LIE_OK)return s;
    s=allocate(p,(uint64_t)sources->value_rows*8,&v_rows,e);if(s!=LIE_OK)return s;
    s=i64(p,LIE_CUDA_I64_ADD_SCALAR,sources->value_rows,(int64_t)sources->key_rows*2,v_range,v_rows,*guard,e);if(s!=LIE_OK)return s;
    s=release_temporary(p,v_range,e);if(s!=LIE_OK)return s;
    s=allocate(p,(uint64_t)sources->key_rows*8,&k_rows,e);if(s!=LIE_OK)return s;
    s=i64(p,LIE_CUDA_I64_ADD_SCALAR,sources->key_rows,sources->key_rows,q_rows,k_rows,*guard,e);if(s!=LIE_OK)return s;
    s=allocate(p,(uint64_t)sources->conv_rows*8,channels,e);if(s!=LIE_OK)return s;
    const lie_cuda_cat_input inputs[]={{q_rows,sources->key_rows,1,0},{k_rows,sources->key_rows,1,0},{v_rows,sources->value_rows,1,0}};
    lie_cuda_cat_args a={.abi_version=1,.struct_bytes=sizeof(a),.scalar_bytes=8,.dimension=0,.count=3,
        .multiprocessors=p->multiprocessors,.inputs=inputs,.stream=p->stream,.output=*channels,.guard=*guard};
    s=lie_cuda_cat_enqueue(&a,e);if(s!=LIE_OK)return s;
    /* q_rows/v_rows/channels survive to GDN return, as in Python locals;
     * the scalar-add expression's temporary k_rows retires after cat submission. */
    return release_temporary(p,k_rows,e);
}
static lie_status select_rows(lie_cuda_qwen_weight_prepare *p,lie_cuda_span input,uint32_t rows,uint32_t columns,
    uint32_t scalar,lie_cuda_span indices,lie_cuda_span output,lie_cuda_span guard,lie_error *e) {
    lie_cuda_weight_select_args a={.abi_version=1,.struct_bytes=sizeof(a),.source_rows=rows,.rows=rows,
        .columns=columns,.scalar_bytes=scalar,.multiprocessors=p->multiprocessors,.max_grid_y=p->max_grid_y,
        .stream=p->stream,.input=input,.indices=indices,.output=output,.guard=guard};
    return lie_cuda_weight_select_enqueue(&a,e);
}
static lie_status affine_select(lie_cuda_qwen_weight_prepare *p,const lie_affine4 *host,lie_cuda_span channels,
    lie_cuda_span guard,lie_cuda_weight_stack_part *out,lie_error *e) {
    lie_cuda_weight_stack_part raw;uint32_t first;
    lie_status s=affine_at(p,host,&raw,&first,e);if(s!=LIE_OK)return s;
    uint32_t columns=lie_affine4_columns(host);lie_affine4_layout l;
    s=lie_affine4_plan(raw.rows,columns,0,&l,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part selected={.rows=raw.rows};
    lie_cuda_span inputs[]={raw.words,raw.scales,raw.biases};
    lie_cuda_span *outputs[]={&selected.words,&selected.scales,&selected.biases};
    const uint64_t bytes[]={l.words_bytes,l.biases_offset-l.scales_offset,l.bytes-l.biases_offset};
    const uint32_t widths[]={columns/8,columns/32,columns/32},scalars[]={4,2,2};
    for(unsigned i=0;i<3;++i) {
        s=allocate(p,bytes[i],outputs[i],e);if(s!=LIE_OK)return s;
        s=select_rows(p,inputs[i],raw.rows,widths[i],scalars[i],channels,*outputs[i],guard,e);if(s!=LIE_OK)return s;
    }
    for(unsigned i=0;i<3;++i) {
        s=lie_cuda_weight_tensor_retire(p->loans+first+i,e);if(s!=LIE_OK)return s;
    }
    *out=selected;return LIE_OK;
}
static lie_status conv_select(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *component,uint32_t rows,
    uint32_t columns,lie_cuda_span channels,lie_cuda_span guard,lie_cuda_span *output,lie_error *e) {
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,component,p->loans+i,e);if(s!=LIE_OK)return s;
        s=resident(p,component->info->bytes,output,e);if(s!=LIE_OK)return s;
        s=select_rows(p,lie_cuda_weight_tensor_span(p->loans[i]),rows,columns,2,channels,*output,guard,e);if(s!=LIE_OK)return s;
        return lie_cuda_weight_tensor_retire(p->loans+i,e);
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation conv slots exhausted");
}
lie_status lie_cuda_qwen_gdn_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_gdn_weights *host,
    lie_cuda_qwen_branch_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out)return fail(e,LIE_INVALID,"Invalid CUDA GDN preparation request");
    lie_qwen_gdn_weight_layout l;s=lie_qwen_gdn_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_branch_sources sources;s=lie_qwen_gdn_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(!sources.key_rows || !sources.value_rows || sources.conv_rows>1048576 ||
       (uint64_t)sources.key_rows*2+sources.value_rows!=sources.conv_rows || !sources.conv_kernel ||
       lie_affine4_rows(sources.matrix[0])!=sources.conv_rows || !sources.parameter[0].info ||
       sources.parameter[0].info->dtype!=LIE_WEIGHT_BF16 ||
       sources.parameter[0].info->bytes!=(uint64_t)sources.conv_rows*sources.conv_kernel*2)
        return fail(e,LIE_INVALID,"Invalid original single-device GDN channel geometry");
    if(out->separate_parameters>1 || (!out->separate_parameters && !valid_span(out->parameters,l.parameter_bytes,16)))return fail(e,LIE_INVALID,"Invalid CUDA GDN parameter destination");
    s=matrix_target(p,&out->input,&l.input_frag,e);if(s!=LIE_OK)return s;
    s=matrix_target(p,&out->output,&l.output_frag,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part input[4],output;lie_cuda_span channels,guard;
    s=gdn_channels(p,&sources,&channels,&guard,e);if(s!=LIE_OK)goto failed;
    s=affine_select(p,sources.matrix[0],channels,guard,input,e);if(s!=LIE_OK)goto failed;
    for(unsigned i=1;i<4;++i) {s=affine(p,sources.matrix[i],input+i,e);if(s!=LIE_OK)goto failed;}
    s=stack_pack(p,input,4,LIE_CUDA_WEIGHT_FRAGMENT,&out->input,e);if(s!=LIE_OK)goto failed;
    lie_cuda_span legacy[4];const size_t offsets[]={l.conv_offset,l.a_log_offset,l.dt_bias_offset,l.norm_offset};
    lie_cuda_span *parameters[4];
    for(unsigned i=0;i<4;++i)parameters[i]=parameter_output(out->parameters,out->parameter_arrays,out->separate_parameters,i,offsets[i],
        (size_t)sources.parameter[i].info->bytes*((i==1 || i==2)?2:1),legacy+i);
    s=conv_select(p,sources.parameter,sources.conv_rows,sources.conv_kernel,channels,guard,parameters[0],e);if(s!=LIE_OK)goto failed;
    s=affine(p,sources.matrix[4],&output,e);if(s!=LIE_OK)goto failed;
    s=norm(p,sources.parameter+1,LIE_QWEN_NORM_SCALE,parameters[1],e);if(s!=LIE_OK)goto failed;
    s=norm(p,sources.parameter+2,LIE_QWEN_NORM_SCALE,parameters[2],e);if(s!=LIE_OK)goto failed;
    s=raw_copy(p,sources.parameter+3,parameters[3],e);if(s!=LIE_OK)goto failed;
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
        if(!p->resident.allocate && !valid_span(out->norms[i],l.norm_bytes[i],4))return fail(e,LIE_INVALID,"Invalid preallocated CUDA MTP norm destination");
        s=matrix_target(p,out->fc+i,l.fc_frag+i,e);if(s!=LIE_OK)return s;
    }
    for(unsigned i=0;i<2;++i) {s=norm(p,sources.norm+i,mode,out->norms+i,e);if(s!=LIE_OK)goto failed;}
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
    if(out->separate_parameters>1 || (!out->separate_parameters && !valid_span(out->parameters,l.parameter_bytes,16)))return fail(e,LIE_INVALID,"Invalid CUDA attention parameter destination");
    s=matrix_target(p,&out->input,&l.input_frag,e);if(s!=LIE_OK)return s;
    s=matrix_target(p,&out->output,&l.output_frag,e);if(s!=LIE_OK)return s;
    lie_cuda_weight_stack_part input[4],output;
    for(unsigned i=0;i<4;++i) {s=affine(p,sources.matrix[i],input+i,e);if(s!=LIE_OK)goto failed;}
    s=stack_pack(p,input,4,LIE_CUDA_WEIGHT_FRAGMENT,&out->input,e);if(s!=LIE_OK)goto failed;
    s=affine(p,sources.matrix[4],&output,e);if(s!=LIE_OK)goto failed;
    const size_t offsets[]={l.q_offset,l.k_offset,l.iq_offset,l.ik_offset};
    for(unsigned i=0;i<4;++i) {
        lie_cuda_span legacy;lie_cuda_span *parameter=parameter_output(out->parameters,out->parameter_arrays,out->separate_parameters,i,offsets[i],(size_t)sources.parameter[i].info->bytes*2,&legacy);
        s=norm(p,sources.parameter+i,mode,parameter,e);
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
    if(s!=LIE_OK)return s;
    s=matrix_target(p,out,&l,e);
    if(s!=LIE_OK)return s;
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
    if(out->separate_parameters==1) {out->parameter_arrays[4]=frequencies;return LIE_OK;}
    if(out->separate_parameters>1 || !valid_span(out->parameters,l.parameter_bytes,16))return fail(e,LIE_INVALID,"Invalid original CUDA RoPE destination");
    cudaError_t code=cudaMemcpyAsync((unsigned char*)out->parameters.data+l.inv_offset,frequencies.data,
        32*4,cudaMemcpyDeviceToDevice,(cudaStream_t)p->stream);
    if(code==cudaSuccess)return LIE_OK;
    p->failed=1;
    return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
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
    /* Flattened expert tables can exceed one million rows (512 * 2560 for
     * the original down projection). Keep the shared affine layout bound. */
    if(!experts || experts>1023 || rows>UINT32_MAX-127)return fail(e,LIE_RESOURCE_LIMIT,"Complete routed CUDA expert array exceeds preparation bounds");
    for(unsigned i=0;i<3;++i)if(component[i].offset || component[i].tensor.bytes!=component[i].bytes*experts)
        return fail(e,LIE_INVALID,"Routed affine view is not the first plane of the complete expert tensor");
    for(unsigned i=0;i+2<MAX_LOANS;++i)if(!p->loans[i] && !p->loans[i+1] && !p->loans[i+2]) {
        lie_cuda_weight_stack_part selected;s=lie_cuda_weight_source_affine(p->source,a,p->loans+i,&selected,e);if(s!=LIE_OK)return s;
        *out=(lie_cuda_weight_stack_part){(uint32_t)rows,lie_cuda_weight_tensor_span(p->loans[i]),
            lie_cuda_weight_tensor_span(p->loans[i+1]),lie_cuda_weight_tensor_span(p->loans[i+2])};return LIE_OK;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight preparation full expert slots exhausted");
}
static lie_status moe_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_moe_weights *host,
    lie_cuda_span *router,lie_cuda_span *gate_up,lie_cuda_span *down,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host)return fail(e,LIE_INVALID,"Missing original CUDA MoE weight binding");
    lie_qwen_moe_weight_layout l;s=lie_qwen_moe_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_moe_sources sources;s=lie_qwen_moe_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(!router || !gate_up || !down || (!p->resident.allocate &&
       (!valid_span(*router,l.router_bytes,2) || !valid_span(*gate_up,(uint64_t)l.gate_up_expert_bytes*l.experts,4) ||
        !valid_span(*down,(uint64_t)l.down_expert_bytes*l.experts,4))))
        return fail(e,LIE_INVALID,"Invalid preallocated original CUDA MoE destinations");
    lie_cuda_span gate_rows;s=take_component(p,&sources.router,&gate_rows,e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_stack_part shared_gate;s=affine(p,sources.shared_gate,&shared_gate,e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_dequantize_args deq={.abi_version=1,.struct_bytes=sizeof(deq),.rows=1,.columns=l.dims,
        .stream=p->stream,.words=shared_gate.words,.scales=shared_gate.scales,.biases=shared_gate.biases};
    s=allocate(p,(uint64_t)l.dims*4,&deq.product,e);if(s!=LIE_OK)goto failed;
    s=allocate(p,(uint64_t)l.dims*4,&deq.sum,e);if(s!=LIE_OK)goto failed;
    s=allocate(p,(uint64_t)l.dims*2,&deq.output,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_weight_dequantize_enqueue(&deq,e);if(s!=LIE_OK)goto failed;
    s=resident(p,l.router_bytes,router,e);if(s!=LIE_OK)goto failed;
    lie_cuda_span cat_guard;s=allocate(p,4,&cat_guard,e);if(s!=LIE_OK)goto failed;
    cudaError_t code=cudaMemsetAsync(cat_guard.data,0,4,(cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    lie_cuda_cat_input rows[2]={{gate_rows,sources.routed_experts,l.dims,0},{deq.output,1,l.dims,0}};
    lie_cuda_cat_args cat={1,sizeof(cat),2,0,2,p->multiprocessors,rows,p->stream,*router,cat_guard};
    s=lie_cuda_cat_enqueue(&cat,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,cat_guard,e);if(s!=LIE_OK)goto failed;
    s=retire_loans(p,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,deq.product,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,deq.sum,e);if(s!=LIE_OK)goto failed;
    s=release_temporary(p,deq.output,e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_stack_part tables[3];
    for(unsigned i=0;i<3;++i) {
        lie_cuda_weight_stack_part parts[2];
        s=affine_whole(p,sources.routed[i],sources.routed_experts,parts,e);if(s!=LIE_OK)goto failed;
        s=affine(p,sources.shared[i],parts+1,e);if(s!=LIE_OK)goto failed;
        s=stack_raw(p,parts,2,i==2?l.width:l.dims,tables+i,e);if(s!=LIE_OK)goto failed;
        /* Python's table(...) returns the concatenated planes, then drops
         * these six input tensors before the next projection is formed.
         * Ordered retirement keeps their queued same-stream copies valid. */
        s=retire_loans(p,e);if(s!=LIE_OK)goto failed;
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
        .input={packed[0],packed[1]}};
    s=resident(p,(uint64_t)l.gate_up_expert_bytes*l.experts,gate_up,e);if(s!=LIE_OK)goto failed;stack.output=*gate_up;
    s=lie_cuda_expert_stack_enqueue(&stack,e);if(s!=LIE_OK)goto failed;
    s=resident(p,(uint64_t)l.down_expert_bytes*l.experts,down,e);if(s!=LIE_OK)goto failed;
    a.rows=l.dims;a.columns=l.width;a.words=tables[2].words;a.scales=tables[2].scales;a.biases=tables[2].biases;a.output=*down;
    s=lie_cuda_expert_pack_enqueue(&a,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s==LIE_OK)return s;
failed:
    p->failed=1;return s;
}
lie_status lie_cuda_qwen_modelopt_ple_check(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_ple_view *host,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !host->ngram)return fail(e,LIE_INVALID,"Missing ModelOpt PLE hash view");
    p->verified_modelopt_ple=NULL;
    lie_qwen_ngram_info ni;s=lie_qwen_ngram_get_info(host->ngram,&ni,e);if(s!=LIE_OK)return s;
    const uint64_t *expected[]={ni.multipliers,ni.offsets,ni.sizes};
    for(unsigned i=0;i<3;++i) {
        const lie_weight_component *c=host->constant+i;
        uint32_t count=i?ni.heads:ni.n;
        if(!c->info || c->info->dtype!=LIE_WEIGHT_I64 ||
           c->info->bytes!=(uint64_t)count*8 ||
           c->info->bytes>sizeof(p->constant_bytes[i]))
            return fail(e,LIE_INVALID,"Invalid ModelOpt PLE I64 hash source");
        lie_cuda_span device;s=take_component(p,c,&device,e);if(s!=LIE_OK)goto failed;
        p->host_pending=1;
        cudaError_t code=cudaMemcpyAsync(p->constant_bytes[i],device.data,(size_t)c->info->bytes,
            cudaMemcpyDeviceToHost,(cudaStream_t)p->stream);
        if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
        code=cudaStreamSynchronize((cudaStream_t)p->stream);
        if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
        p->host_pending=0;
        for(uint32_t j=0;j<count;++j) {
            uint64_t value=0;
            for(unsigned k=0;k<8;++k)value|=(uint64_t)p->constant_bytes[i][(size_t)j*8+k]<<(k*8);
            if(value!=expected[i][j]) {s=fail(e,LIE_INVALID,"ModelOpt PLE hash constants differ from derived values");goto failed;}
        }
    }
    s=retire_all(p,e);if(s!=LIE_OK)goto failed;
    p->verified_modelopt_ple=host;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_modelopt_ple_check_table(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_ple_view *host,lie_qwen_ple_weights *table,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || host!=p->verified_modelopt_ple || !table ||
       lie_qwen_ple_weights_ngram(table)!=host->ngram)
        return fail(e,LIE_INVALID,"ModelOpt mapped table lacks the checked PLE view");
    lie_qwen_ple_constant_views views={0};
    for(uint32_t i=0;i<3;++i) {
        views.data[i]=p->constant_bytes[i];
        views.bytes[i]=(size_t)host->constant[i].info->bytes;
    }
    return lie_qwen_ple_weights_check_views(table,&views,e);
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
static lie_status ple_scale_component(lie_cuda_qwen_weight_prepare *p,
    const lie_weight_component *component,float *out,lie_error *e) {
    if(!component->info) {*out=1.f;return LIE_OK;}
    const uint32_t casts[]={0,LIE_LPOINT_BOOL_F32,LIE_LPOINT_U8_F32,LIE_LPOINT_I8_F32,
        LIE_LPOINT_U16_F32,LIE_LPOINT_I16_F32,LIE_LPOINT_F16_F32,LIE_LPOINT_BF16_F32,
        LIE_LPOINT_U32_F32,LIE_LPOINT_I32_F32,0,LIE_LPOINT_U64_F32,LIE_LPOINT_I64_F32,LIE_LPOINT_F64_F32,
        LIE_LPOINT_F8_E4M3_F32};
    lie_weight_dtype dtype=component->info->dtype;
    if(dtype<LIE_WEIGHT_BOOL || dtype>LIE_WEIGHT_F8_E4M3)return fail(e,LIE_INVALID,"Unsupported PLE table scale dtype");
    lie_cuda_span input;lie_status s=take_component(p,component,&input,e);if(s!=LIE_OK)goto failed;
    lie_cuda_span value=input;
    if(dtype!=LIE_WEIGHT_F32) {
        lie_cuda_span guard;s=allocate(p,4,&guard,e);if(s!=LIE_OK)goto failed;
        s=allocate(p,4,&value,e);if(s!=LIE_OK)goto failed;
        cudaError_t code=cudaMemsetAsync(guard.data,0,4,(cudaStream_t)p->stream);
        if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
        lie_cuda_logprob_pointwise_args cast={.abi_version=1,.struct_bytes=sizeof(cast),.op=casts[dtype],
            .rows=1,.columns=1,.stream=p->stream,.inputs={input},.output=value,.guard=guard};
        s=lie_cuda_logprob_pointwise_enqueue(&cast,e);if(s!=LIE_OK)goto failed;
    }
    p->host_pending=1;
    cudaError_t code=cudaMemcpyAsync(&p->table_scale_value,value.data,4,cudaMemcpyDeviceToHost,(cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    code=cudaStreamSynchronize((cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    p->host_pending=0;
    if(!isfinite(p->table_scale_value)) {s=fail(e,LIE_INVALID,"Nonfinite PLE table scale");goto failed;}
    s=retire_all(p,e);if(s!=LIE_OK)goto failed;
    *out=p->table_scale_value;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_ple_scale(lie_cuda_qwen_weight_prepare *p,const lie_qwen_ple_weights *host,float *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || !lie_qwen_ple_weights_checked(host))return fail(e,LIE_INVALID,"Original PLE scale requires verified constants and a destination");
    lie_qwen_ple_sources sources;s=lie_qwen_ple_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    return ple_scale_component(p,&sources.table_scale,out,e);
}
lie_status lie_cuda_qwen_modelopt_ple_scale(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_ple_view *host,uint32_t which,float *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || host!=p->verified_modelopt_ple || which>1 ||
       (which==1 && host->kind!=LIE_QWEN_PLE_NVFP4))
        return fail(e,LIE_INVALID,"ModelOpt PLE scale requires checked view and valid scalar selection");
    return ple_scale_component(p,which?&host->table_scale_2:&host->table_scale,out,e);
}
lie_status lie_cuda_qwen_modelopt_ple_prepare(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_ple_view *host,lie_qwen_norm_mode mode,
    lie_cuda_qwen_modelopt_ple_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || host!=p->verified_modelopt_ple ||
       (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) ||
       !host->key.info || !host->value.info ||
       host->key.info->rank!=2 || host->value.info->rank!=2 ||
       host->key.info->shape[1]!=host->value.info->shape[1] ||
       host->key.info->shape[0]>UINT32_MAX || host->value.info->shape[0]>UINT32_MAX ||
       host->key.info->shape[1]>UINT32_MAX)
        return fail(e,LIE_INVALID,"Invalid checked ModelOpt PLE projection geometry");
    const uint32_t key_rows=(uint32_t)host->key.info->shape[0];
    const uint32_t value_rows=(uint32_t)host->value.info->shape[0];
    const uint32_t columns=(uint32_t)host->key.info->shape[1];
    uint32_t conv_count;
    s=modelopt_value_count(&host->parameter[3],&conv_count,e);if(s!=LIE_OK)return s;
    if(!key_rows || !value_rows || !columns ||
       (uint64_t)key_rows*columns>UINT32_MAX ||
       (uint64_t)value_rows*columns>UINT32_MAX ||
       conv_count%key_rows || conv_count/key_rows>32 ||
       conv_count/key_rows==0)
        return fail(e,LIE_INVALID,"Invalid ModelOpt PLE projection or convolution extent");
    const uint32_t taps=conv_count/key_rows;
    s=modelopt_direct_bf16(p,&host->parameter[3],conv_count,&out->conv,e);if(s!=LIE_OK)goto failed;
    s=modelopt_direct_bf16(p,&host->key,key_rows*columns,&out->key,e);if(s!=LIE_OK)goto failed;
    s=modelopt_direct_bf16(p,&host->value,value_rows*columns,&out->value,e);if(s!=LIE_OK)goto failed;
    lie_cuda_span *norms[]={&out->norm_key,&out->norm_query,&out->norm_conv};
    for(unsigned i=0;i<3;++i) {
        uint32_t count;s=modelopt_value_count(&host->parameter[i],&count,e);if(s!=LIE_OK)goto failed;
        if(count!=key_rows) {s=fail(e,LIE_INVALID,"ModelOpt PLE norm width differs from stream width");goto failed;}
        s=modelopt_plain_norm(p,&host->parameter[i],count,mode,norms[i],e);
        if(s!=LIE_OK)goto failed;
    }
    s=retire_all(p,e);if(s!=LIE_OK)goto failed;
    out->key_rows=key_rows;out->value_rows=value_rows;
    out->columns=columns;out->conv_taps=taps;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_moe_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_moe_weights *host,
    lie_cuda_span router,lie_cuda_span gate_up,lie_cuda_span down,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(p->resident.allocate)return fail(e,LIE_INVALID,"Persistent MoE preparation requires caller-owned output fields");
    return moe_prepare(p,host,&router,&gate_up,&down,e);
}
lie_status lie_cuda_qwen_moe_prepare_resident(lie_cuda_qwen_weight_prepare *p,const lie_qwen_moe_weights *host,
    lie_cuda_qwen_layer_weights *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original MoE persistent output fields");
    return moe_prepare(p,host,&out->router,&out->gate_up,&out->down,e);
}
lie_status lie_cuda_qwen_ple_prepare(lie_cuda_qwen_weight_prepare *p,const lie_qwen_ple_weights *host,
    lie_qwen_norm_mode mode,lie_cuda_qwen_ple_weights *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!host || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) || !lie_qwen_ple_weights_checked(host))
        return fail(e,LIE_INVALID,"Original CUDA PLE preparation requires verified constants and valid destinations");
    lie_qwen_ple_weight_layout l;s=lie_qwen_ple_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    lie_qwen_ple_sources sources;s=lie_qwen_ple_weights_sources(host,&sources,e);if(s!=LIE_OK)return s;
    if(out->separate_parameters>1 || (!out->separate_parameters && !valid_span(out->parameters,l.parameter_bytes,16)))return fail(e,LIE_INVALID,"Invalid CUDA PLE parameters");
    s=matrix_target(p,&out->key,&l.key_frag,e);if(s!=LIE_OK)return s;
    s=matrix_target(p,&out->value,&l.value_frag,e);if(s!=LIE_OK)return s;
    lie_cuda_span legacy_conv;lie_cuda_span *conv=parameter_output(out->parameters,out->parameter_arrays,out->separate_parameters,3,l.conv_offset,(size_t)sources.parameter[3].info->bytes,&legacy_conv);
    s=raw_copy(p,sources.parameter+3,conv,e);if(s!=LIE_OK)goto failed;
    lie_cuda_weight_stack_part part;s=affine(p,sources.key,&part,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&part,LIE_CUDA_WEIGHT_FRAGMENT,&out->key,e);if(s!=LIE_OK)goto failed;
    s=affine(p,sources.value,&part,e);if(s!=LIE_OK)goto failed;
    s=pack(p,&part,LIE_CUDA_WEIGHT_FRAGMENT,&out->value,e);if(s!=LIE_OK)goto failed;
    const size_t offsets[]={0,l.query_norm_offset,l.conv_norm_offset};
    for(unsigned i=0;i<3;++i) {
        lie_cuda_span legacy;lie_cuda_span *parameter=parameter_output(out->parameters,out->parameter_arrays,out->separate_parameters,i,offsets[i],(size_t)sources.parameter[i].info->bytes*2,&legacy);
        s=norm(p,sources.parameter+i,mode,parameter,e);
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
    s=lie_cuda_qwen_moe_prepare_resident(p,host->moe,out,e);if(s!=LIE_OK)goto failed;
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
    s=matrix_target(p,&out->head,&view.fragment,e);if(s!=LIE_OK)return s;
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
static lie_status norm_mean(lie_cuda_qwen_weight_prepare *p,const lie_weight_component *component,
    lie_cuda_span guard,double *mean,lie_error *e) {
    if(!component->info || component->info->dtype!=LIE_WEIGHT_BF16 || !component->info->bytes ||
       component->info->bytes%2 || component->info->bytes/2>1048576)
        return fail(e,LIE_INVALID,"Unsupported original Qwen norm calibration vector");
    uint32_t count=(uint32_t)(component->info->bytes/2);
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        lie_status s=lie_cuda_weight_source_component(p->source,component,p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_span f32,scalar,scratch={0};s=allocate(p,(uint64_t)count*4,&f32,e);if(s!=LIE_OK)return s;
        lie_cuda_logprob_pointwise_args cast={.abi_version=1,.struct_bytes=sizeof(cast),.op=LIE_LPOINT_BF16_F32,
            .rows=1,.columns=count,.stream=p->stream,.inputs={lie_cuda_weight_tensor_span(p->loans[i])},.output=f32,.guard=guard};
        s=lie_cuda_logprob_pointwise_enqueue(&cast,e);if(s!=LIE_OK)return s;
        s=lie_cuda_weight_tensor_retire(p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_reduce_sizes sizes;s=lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MEAN_F32,1,count,&p->reduction_device,&sizes,e);if(s!=LIE_OK)return s;
        s=allocate(p,4,&scalar,e);if(s!=LIE_OK)return s;
        if(sizes.scratch_bytes) {s=allocate(p,sizes.scratch_bytes,&scratch,e);if(s!=LIE_OK)return s;}
        lie_cuda_reduce_args a={.abi_version=1,.struct_bytes=sizeof(a),.op=LIE_CUDA_REDUCE_MEAN_F32,
            .rows=1,.columns=count,.device=p->reduction_device,.stream=p->stream,
            .input=f32,.values=scalar,.scratch=scratch,.guard=guard};
        s=lie_cuda_reduce_enqueue(&a,e);if(s!=LIE_OK)return s;
        s=release_temporary(p,f32,e);if(s!=LIE_OK)return s;
        /* Python float(mean) performs this concrete HOST retirement for each
         * layer. Embedded destination survives any uncertain copy/wait error. */
        p->host_pending=1;
        cudaError_t code=cudaMemcpyAsync(&p->calibration_value,scalar.data,4,cudaMemcpyDeviceToHost,(cudaStream_t)p->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        code=cudaStreamSynchronize((cudaStream_t)p->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        p->host_pending=0;
        *mean=(double)p->calibration_value;
        s=release_temporary(p,scalar,e);if(s!=LIE_OK)return s;
        return scratch.data?release_temporary(p,scratch,e):LIE_OK;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"CUDA norm calibration source slots exhausted");
}
static lie_status modelopt_norm_mean(lie_cuda_qwen_weight_prepare *p,
    const lie_weight_component *component,lie_cuda_span guard,double *mean,lie_error *e) {
    uint32_t count;lie_status s=modelopt_value_count(component,&count,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<MAX_LOANS;++i)if(!p->loans[i]) {
        s=lie_cuda_weight_source_component(p->source,component,p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_span f32={0},scalar={0},scratch={0};
        s=allocate(p,(uint64_t)count*4,&f32,e);if(s!=LIE_OK)return s;
        lie_cuda_weight_plain_f32_args cast={.abi_version=1,.struct_bytes=sizeof(cast),
            .count=count,.dtype=component->info->dtype,.stream=p->stream,
            .input=lie_cuda_weight_tensor_span(p->loans[i]),.output=f32};
        s=lie_cuda_weight_plain_f32_enqueue(&cast,e);if(s!=LIE_OK)return s;
        s=lie_cuda_weight_tensor_retire(p->loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_reduce_sizes sizes;
        s=lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MEAN_F32,1,count,&p->reduction_device,&sizes,e);
        if(s!=LIE_OK)return s;
        s=allocate(p,4,&scalar,e);if(s!=LIE_OK)return s;
        if(sizes.scratch_bytes) {s=allocate(p,sizes.scratch_bytes,&scratch,e);if(s!=LIE_OK)return s;}
        lie_cuda_reduce_args reduce={.abi_version=1,.struct_bytes=sizeof(reduce),
            .op=LIE_CUDA_REDUCE_MEAN_F32,.rows=1,.columns=count,
            .device=p->reduction_device,.stream=p->stream,
            .input=f32,.values=scalar,.scratch=scratch,.guard=guard};
        s=lie_cuda_reduce_enqueue(&reduce,e);if(s!=LIE_OK)return s;
        s=release_temporary(p,f32,e);if(s!=LIE_OK)return s;
        /* Python float(mean) synchronizes once for every selected layer. */
        p->host_pending=1;
        cudaError_t code=cudaMemcpyAsync(&p->calibration_value,scalar.data,4,
            cudaMemcpyDeviceToHost,(cudaStream_t)p->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        code=cudaStreamSynchronize((cudaStream_t)p->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        p->host_pending=0;*mean=(double)p->calibration_value;
        s=release_temporary(p,scalar,e);if(s!=LIE_OK)return s;
        return scratch.data?release_temporary(p,scratch,e):LIE_OK;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt norm calibration source slots exhausted");
}
lie_status lie_cuda_qwen_modelopt_norm_calibrate(lie_cuda_qwen_weight_prepare *p,
    const lie_qwen_modelopt_text_weights *model,lie_qwen_norm_convention *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *c=lie_qwen_modelopt_text_weights_config(model);
    if(!c || !out || c->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       c->layers>LIE_QWEN_MLX_LAYERS || p->rope.data)
        return fail(e,LIE_INVALID,"Invalid ModelOpt GPU norm calibration request or order");
    if(!c->layers)return lie_qwen_norm_classify_means(NULL,0,0,out,e);
    lie_cuda_span guard={0};s=allocate(p,4,&guard,e);if(s!=LIE_OK)goto failed;
    cudaError_t code=cudaMemsetAsync(guard.data,0,4,(cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    double means[LIE_QWEN_MLX_LAYERS];uint64_t payload=0;
    for(uint32_t i=0;i<c->layers;++i) {
        const lie_qwen_modelopt_layer_view *layer=lie_qwen_modelopt_text_weights_layer(model,i);
        if(!layer || !layer->hc[0].norm.info ||
           layer->hc[0].norm.info->bytes>UINT64_MAX-payload) {
            s=fail(e,LIE_INVALID,"ModelOpt norm calibration layer or payload is invalid");goto failed;
        }
        s=modelopt_norm_mean(p,&layer->hc[0].norm,guard,means+i,e);if(s!=LIE_OK)goto failed;
        payload+=layer->hc[0].norm.info->bytes;
    }
    lie_qwen_norm_convention convention;
    s=lie_qwen_norm_classify_means(means,c->layers,payload,&convention,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s!=LIE_OK)goto failed;
    *out=convention;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_norm_calibrate(lie_cuda_qwen_weight_prepare *p,const lie_qwen_model_weights *model,
    lie_qwen_norm_convention *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(model);
    if(!c || !out || c->layers>LIE_QWEN_MLX_LAYERS || p->rope.data)
        return fail(e,LIE_INVALID,"Invalid original Qwen GPU calibration request or order");
    if(!c->layers)return lie_qwen_norm_classify_means(NULL,0,0,out,e);
    lie_cuda_span guard;s=allocate(p,4,&guard,e);if(s!=LIE_OK)goto failed;
    cudaError_t code=cudaMemsetAsync(guard.data,0,4,(cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    double means[LIE_QWEN_MLX_LAYERS];uint64_t payload=0;
    for(uint32_t i=0;i<c->layers;++i) {
        const lie_qwen_layer_weights *layer=lie_qwen_model_weights_layer(model,i);lie_qwen_hc_sources sources;
        if(!layer) {s=fail(e,LIE_INVALID,"Missing original Qwen calibration layer");goto failed;}
        s=lie_qwen_hc_weights_sources(layer->hc[0],&sources,e);if(s!=LIE_OK)goto failed;
        if(!sources.norm.info || sources.norm.info->bytes>UINT64_MAX-payload) {
            s=fail(e,LIE_INVALID,"Original Qwen calibration payload overflows");goto failed;
        }
        s=norm_mean(p,&sources.norm,guard,means+i,e);if(s!=LIE_OK)goto failed;
        payload+=sources.norm.info->bytes;
    }
    lie_qwen_norm_convention convention;s=lie_qwen_norm_classify_means(means,c->layers,payload,&convention,e);if(s!=LIE_OK)goto failed;
    s=retire_all(p,e);if(s!=LIE_OK)goto failed;*out=convention;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_rope_prepare(lie_cuda_qwen_weight_prepare *p,double theta,lie_cuda_span *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!out || out->data || out->bytes || p->rope.data || !isfinite(theta) || theta<1 || theta>1e12)
        return fail(e,LIE_INVALID,"Invalid original global Qwen RoPE request");
    /* Original weights.py uses CPU F64 arange, negation, division and pow,
     * then a distinct F32 conversion and blocking GPU transfer, before MTP.
     * These are small cold-loading constants, never a CPU model forward. */
    double indices[32],negative[32],exponents[32],powers[32];
    for(unsigned i=0;i<32;++i)indices[i]=(double)i;
    for(unsigned i=0;i<32;++i)negative[i]=-indices[i];
    for(unsigned i=0;i<32;++i)exponents[i]=negative[i]/32.0;
    for(unsigned i=0;i<32;++i)powers[i]=pow(theta,exponents[i]);
    for(unsigned i=0;i<32;++i)p->rope_host[i]=(float)powers[i];
    p->rope.bytes=sizeof(p->rope_host);
    s=lie_cuda_memory_allocate(p->memory,p->rope.bytes,&p->rope.data,e);if(s!=LIE_OK)goto failed;
    p->host_pending=1;
    cudaError_t code=cudaMemcpyAsync(p->rope.data,p->rope_host,sizeof(p->rope_host),cudaMemcpyHostToDevice,(cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    code=cudaStreamSynchronize((cudaStream_t)p->stream);
    if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
    p->host_pending=0;p->rope_ready=1;*out=p->rope;return LIE_OK;
failed:p->failed=1;return s;
}
lie_status lie_cuda_qwen_weight_prepare_snapshot(lie_cuda_qwen_weight_prepare *p,lie_cuda_qwen_weight_prepare_state *out,lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight preparation snapshot");
    lie_cuda_qwen_weight_prepare_state state={.host_copy_pending=p->host_pending,.failed=p->failed,.metadata_bytes=sizeof(*p),
        .persistent_loans=p->rope.data!=NULL,.rope_ready=p->rope_ready,.rope_bytes=p->rope.data?p->rope.bytes:0};
    for(unsigned i=0;i<MAX_LOANS;++i)state.source_loans+=p->loans[i]!=NULL;
    for(unsigned i=0;i<MAX_TEMPORARIES;++i)state.temporary_loans+=p->temporary[i].data!=NULL;
    *out=state;return LIE_OK;
}
lie_status lie_cuda_qwen_rope_transfer(lie_cuda_qwen_weight_prepare *p,lie_cuda_span *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!out || out->data || out->bytes || !p->resident.adopt || !p->rope_ready || p->host_pending || !p->rope.data)
        return fail(e,LIE_INVALID,"Original global frequencies are not ready for persistent transfer");
    lie_cuda_span value=p->rope;s=p->resident.adopt(p->resident.context,&p->rope,e);if(s!=LIE_OK)return s;
    p->rope_ready=0;*out=value;return LIE_OK;
}
lie_status lie_cuda_qwen_weight_prepare_limits(lie_cuda_qwen_weight_prepare *p,uint32_t *sm,uint32_t *grid_y,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!sm || !grid_y || sm==grid_y)return fail(e,LIE_INVALID,"Invalid CUDA weight preparation device limits output");
    *sm=p->multiprocessors;*grid_y=p->max_grid_y;return LIE_OK;
}
lie_status lie_cuda_qwen_weight_prepare_close(lie_cuda_qwen_weight_prepare **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight preparation close handle");
    lie_cuda_qwen_weight_prepare *p=*out;if(!p)return LIE_OK;
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(p->host_pending) {
        cudaError_t code=cudaStreamSynchronize((cudaStream_t)p->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        p->host_pending=0;
    }
    s=retire_all(p,e);if(s!=LIE_OK)return s;
    if(p->rope.data) {
        s=lie_cuda_memory_retire(p->memory,(lie_cache_buffer){p->rope.data,p->rope.bytes},e);if(s!=LIE_OK)return s;
        p->rope=(lie_cuda_span){0};p->rope_ready=0;
    }
    if(p->pinned) {s=lie_cuda_memory_unpin(p->memory,e);if(s!=LIE_OK)return s;p->pinned=0;}
    free(p);*out=NULL;return LIE_OK;
}
