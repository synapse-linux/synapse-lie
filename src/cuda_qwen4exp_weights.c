/* SPDX-License-Identifier: MIT */
#include "cuda_qwen4exp_weights_internal.h"
#include "lie/cuda_memory.h"
#include "lie/cuda_ds4_retype_q8.h"
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
#include "cuda_qwen4exp_moe_internal.h"
#endif
#ifndef LIE_DS4_HC_Q8_PHASE_MASK
#define LIE_DS4_HC_Q8_PHASE_MASK 0
#endif
#define HC_Q8_LIMIT (6u*LIE_QWEN4EXP_Q2_LAYERS+2u)
typedef struct { uint32_t index; uint64_t offset,bytes; } hc_q8_entry;
typedef struct { hc_q8_entry entries[HC_Q8_LIMIT]; uint32_t count; uint64_t bytes; } hc_q8_plan;
uint32_t lie_cuda_qwen4exp_hc_q8_variant(void) {return LIE_DS4_HC_Q8_PHASE_MASK;}
#include "lie/cuda_modelopt_prefill8w.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_ds4_dense_prefill.h"
#include "lie/gguf_source.h"
#include "lie/weight_decode.h"
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
#include "cuda_native_f32_exact_internal.h"
#endif
#ifdef LIE_SPARK_Q8_GDN_PREFILL
#include "cuda_q8_gdn_prefill.h"
#endif
#ifdef LIE_SPARK_F16_HC_COMPLETE
#include "cuda_spark_hc_complete.h"
#endif
#ifdef LIE_SPARK_HC_F16_SUBSET_DIAGNOSTIC
#include "cuda_hc_f16_subset_internal.h"
#include "cuda_hc_f16_subset_prefill_internal.h"
#endif
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LIE_QWEN4EXP_CSCALE_LIMIT 148u
#define LIE_QWEN4EXP_BF16_VIEW_LIMIT (2u*LIE_QWEN4EXP_Q2_LAYERS+1u)

typedef struct {
    uint32_t tensor_index,rank;
    uint64_t elements,offset,bytes;
} cscale_entry;

typedef struct {
    cscale_entry entries[LIE_QWEN4EXP_CSCALE_LIMIT];
    uint32_t count;
    uint64_t bytes,max_source_bytes;
} cscale_plan;

typedef struct {
    uint32_t tensor_index,rank;
    uint64_t elements,offset,bytes;
} bf16_view_entry;

typedef struct {
    uint32_t tensor_index,n,npad,k,ready,denied;
    lie_cuda_span allocation,fp8_weights,group_scales;
    void *stream;
} fp8_prefill_entry;

typedef struct {
    lie_cuda_span allocation;
    lie_expert_pack_layout gate_up,down;
    uint64_t pair_bytes;
    uint32_t experts,ready;
} packed_expert_entry;

typedef struct {
    lie_cuda_span allocation;
    uint32_t ready;
} packed_gate_up_entry;

typedef struct {
    bf16_view_entry entries[LIE_QWEN4EXP_BF16_VIEW_LIMIT];
    uint32_t count;
    uint64_t bytes,max_source_bytes,max_elements;
} bf16_view_plan;

typedef struct {
    uint32_t indices[5],count;
    uint64_t offsets[5],bytes;
    lie_cuda_span storage;
    lie_cuda_span packed_joint;
    uint32_t packed_joint_columns;
#ifdef LIE_SPARK_Q8_GDN_PREFILL
    lie_cuda_span gdn_prefill_operands;
#endif
} projection_bundle;

struct lie_cuda_qwen4exp_weights {
    lie_qwen4exp_dispatch_profile profile;
    pthread_t owner;
    void *dense_prefill_handle;
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
    void *shared_pair_handle;
    lie_cuda_span shared_pair_cache;
#endif
#ifdef LIE_SPARK_HC_F16_SUBSET_DIAGNOSTIC
    lie_hc_f16_subset hc_f16_subset;
#endif
#ifdef LIE_SPARK_Q8_GDN_PREFILL
    lie_cuda_span gdn_prefill_arena;
    uint64_t gdn_prefill_reserved_bytes;
    void *gdn_prefill_stream;
#ifdef LIE_SPARK_Q8_GDN_OUTPUT_PREFILL
    struct {
        uint32_t tensor;
        lie_cuda_span operands;
    } gdn_output[LIE_QWEN4EXP_Q2_LAYERS];
    uint32_t gdn_output_count;
#endif
    struct {
        lie_cuda_span staging;
        cudaGraph_t graph;
        uint32_t open;
    } gdn_prefill_capture;
#endif
    const lie_qwen4exp_gguf *model;
    lie_direct_reader *reader;
    lie_cuda_memory *memory;
    lie_cuda_weight_source *source;
    lie_cuda_weight_tensor *pending;
    lie_cuda_span *spans;
    lie_cuda_span *packed_dense;
    uint32_t *order;
    cscale_entry *cscales;
    bf16_view_entry *bf16_views;
    fp8_prefill_entry *fp8_prefill;
    lie_cuda_span cscale_arena;
    hc_q8_plan hc_q8;
    lie_cuda_span hc_q8_arena;
    uint32_t hc_q8_ready;
    lie_cuda_span bf16_arena;
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    lie_native_f32_exact native_f32;
    uint8_t *native_f32_lookup;
    const struct lie_cuda_qwen4exp_runtime *native_f32_runtime;
    uint64_t native_f32_workspace_debit;
#endif
    /* One raw allocation per eligible GDN qkv/z/b/a or QSA q/k/v/iq/ik group.
     * Original Q8/F32 encodings and spans[] remain
     * exact original tensor views; only storage owns retirement. */
    projection_bundle projection_bundles[LIE_QWEN4EXP_Q2_LAYERS];
    fp8_prefill_entry fp8_projection[LIE_QWEN4EXP_Q2_LAYERS];
    packed_expert_entry packed_experts[LIE_QWEN4EXP_Q2_LAYERS];
    packed_gate_up_entry packed_gate_up[LIE_QWEN4EXP_Q2_LAYERS];
    packed_gate_up_entry packed_down[LIE_QWEN4EXP_Q2_LAYERS];
    uint32_t projection_bundle_count;
    uint32_t tensor_count,resident_count,loaded_count,loaded,failed;
    uint32_t cscale_count,cscale_ready,cscale_mode;
    uint32_t bf16_count,bf16_ready;
    uint64_t source_bytes,cscale_bytes,bf16_bytes,resident_bytes,loaded_bytes;
    uint64_t resident_budget_bytes,fp8_prefill_budget_bytes,fp8_prefill_bytes;
    uint64_t packed_expert_bytes;
    uint64_t packed_dense_bytes,packed_dense_reserved_bytes;
    uint64_t packed_joint_bytes,packed_joint_reserved_bytes;
    uint64_t packed_reserved_bytes,packed_source_bytes;
    uint32_t packed_gate_up_kind;
    uint32_t packed_resident;
    uint32_t packed_dense_decode;
    uint32_t packed_joint_decode;
    uint64_t ple_file_bytes,metadata_bytes;
};

typedef struct {
    const lie_gguf_file *file;
    uint8_t *seen;
    uint32_t *order,count;
    uint64_t bytes;
    size_t ple_index;
} collect_state;

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status fail_tensor(lie_error *e,lie_status s,
    const lie_gguf_tensor_info *info,const char *message) {
    if(e) {
        size_t bytes=info?info->name_bytes:0;
        if(bytes>80u)bytes=80u;
        const char *name=info&&info->name?info->name:"<unnamed>";
        snprintf(e->message,sizeof(e->message),"Qwen4Exp tensor %.*s: %s (GGUF type %u)",
            (int)bytes,name,message,info?info->type:UINT32_MAX);
    }
    return s;
}
static int owner(const lie_cuda_qwen4exp_weights *w) {
    return w && pthread_equal(w->owner,pthread_self());
}
static int add_bytes(uint64_t *total,uint64_t bytes) {
    if(bytes>UINT64_MAX-*total)return 0;
    *total+=bytes;return 1;
}
static lie_status hc_q8_add(hc_q8_plan *p,const lie_qwen4exp_tensor *t,lie_error *e) {
    if(!t||!t->info||t->info->type!=LIE_GGUF_F16)return LIE_OK;
    const lie_gguf_tensor_info *v=t->info;
    if(v->rank!=2u||v->dimensions[0]>UINT32_MAX||v->dimensions[1]>UINT32_MAX||
       t->index>UINT32_MAX||p->count>=HC_Q8_LIMIT)
        return fail(e,LIE_INVALID,"Invalid HC Q8 source tensor");
    for(uint32_t i=0;i<p->count;++i)if(p->entries[i].index==t->index)return LIE_OK;
    lie_cuda_ds4_retype_q8_args a={.abi_version=LIE_CUDA_DS4_RETYPE_Q8_ABI,
        .struct_bytes=sizeof(a),.rows=(uint32_t)v->dimensions[1],.columns=(uint32_t)v->dimensions[0]};
    lie_cuda_ds4_retype_q8_sizes z;
    lie_status s=lie_cuda_ds4_retype_q8_plan(&a,&z,e);if(s!=LIE_OK)return s;
    if(z.source_bytes!=v->data_bytes)return fail(e,LIE_INVALID,"HC Q8 source extent mismatch");
    hc_q8_entry entry={(uint32_t)t->index,p->bytes,z.output_bytes};
    if(!add_bytes(&p->bytes,z.output_bytes))return fail(e,LIE_RESOURCE_LIMIT,"HC Q8 storage overflows");
    p->entries[p->count++]=entry;return LIE_OK;
}
static lie_status collect_hc_q8(const lie_qwen4exp_gguf *model,hc_q8_plan *out,lie_error *e) {
    memset(out,0,sizeof(*out));
    if(!LIE_DS4_HC_Q8_PHASE_MASK)return LIE_OK;
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    const lie_qwen4exp_global *g=lie_qwen4exp_gguf_global(model);
    if(!c||!g||c->trunk_layers>LIE_QWEN4EXP_Q2_LAYERS)return fail(e,LIE_INVALID,"Missing HC Q8 catalogue");
    lie_status s=LIE_OK;
    for(uint32_t i=0;i<c->trunk_layers;++i) {
        const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(model,i);
        if(!l)return fail(e,LIE_INVALID,"Missing HC Q8 layer");
        const lie_qwen4exp_tensor *t[]={&l->attn_down,&l->attn_up,&l->attn_inject,&l->ffn_down,&l->ffn_up,&l->ffn_inject};
        for(uint32_t j=0;j<6u;++j)if((s=hc_q8_add(out,t[j],e))!=LIE_OK)return s;
    }
    s=hc_q8_add(out,&g->hc_head_down,e);if(s!=LIE_OK)return s;
    s=hc_q8_add(out,&g->hc_head_up,e);if(s!=LIE_OK)return s;
    /* Four-byte sticky fault, aligned after all two-byte Q8 blocks. */
    if(out->count) {
        if(!add_bytes(&out->bytes,(4u-out->bytes%4u)%4u)||!add_bytes(&out->bytes,4u))
            return fail(e,LIE_RESOURCE_LIMIT,"HC Q8 fault storage overflows");
    }
    return LIE_OK;
}
static int dense_pack_eligible(const lie_qwen4exp_gguf *model,
    uint32_t index,const lie_gguf_tensor_info *info) {
    const lie_qwen4exp_global *g=lie_qwen4exp_gguf_global(model);
    return g&&(index!=g->embedding.index||g->output_tied)&&
        info&&info->type==LIE_GGUF_Q8_0&&
        info->rank==2u&&info->dimensions[0]<=UINT32_MAX&&
        info->dimensions[1]>=64u&&info->dimensions[1]<=UINT32_MAX;
}
static lie_status collect_projection_bundles(const lie_qwen4exp_gguf *model,
    uint32_t tensor_count,projection_bundle *bundles,uint32_t *count,
    lie_error *e) {
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    if(!c || c->trunk_layers>LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp projection bundle catalogue");
    const uint32_t gdn_fields[]={0,1,5,6},gdn_columns[]={10240,6144,48,48};
    const uint32_t qsa_fields[]={0,1,2,6,7},qsa_columns[]={12288,512,512,512,128};
    uint32_t n=0;
    for(uint32_t layer=0;layer<c->trunk_layers;++layer) {
        const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(model,layer);
        if(!l)return fail(e,LIE_INVALID,"Missing Qwen4Exp projection bundle layer");
        uint32_t recurrent=l->kind==LIE_QWEN4EXP_RECURRENT;
        if(!recurrent && l->kind!=LIE_QWEN4EXP_QSA_ATTENTION)continue;
        const uint32_t *fields=recurrent?gdn_fields:qsa_fields;
        const uint32_t *columns=recurrent?gdn_columns:qsa_columns;
        const lie_qwen4exp_tensor *tensors=recurrent?l->recurrent:l->attention;
        const uint32_t parts=recurrent?4u:5u;
        uint32_t eligible=1;
        for(uint32_t j=0;j<parts;++j) {
            const lie_gguf_tensor_info *info=tensors[fields[j]].info;
            if(!info || (info->type!=LIE_GGUF_Q8_0 &&
                         !(recurrent && j>=2u && info->type==LIE_GGUF_F32)))eligible=0;
        }
        if(!eligible)continue;
        if(recurrent && tensors[5].info->type!=tensors[6].info->type)continue;
        projection_bundle b={.count=parts};
        for(uint32_t j=0;j<parts;++j) {
            const lie_qwen4exp_tensor *t=&tensors[fields[j]];
            uint64_t bytes=t->info->type==LIE_GGUF_Q8_0?
                (uint64_t)columns[j]*(2560u/32u)*34u:(uint64_t)columns[j]*2560u*4u;
            if(t->index>=tensor_count || t->info->rank!=2 ||
               t->info->dimensions[0]!=2560u || t->info->dimensions[1]!=columns[j] ||
               t->info->data_bytes!=bytes || b.bytes%16u)
                return fail(e,LIE_INVALID,"Invalid original typed projection bundle");
            for(uint32_t k=0;k<j;++k)if(b.indices[k]==t->index)
                return fail(e,LIE_INVALID,"Qwen4Exp projection bundle repeats a tensor");
            for(uint32_t k=0;k<n;++k)for(uint32_t m=0;m<bundles[k].count;++m)
                if(bundles[k].indices[m]==t->index)
                    return fail(e,LIE_INVALID,"Qwen4Exp projection bundles share a tensor");
            b.indices[j]=(uint32_t)t->index;b.offsets[j]=b.bytes;
            if(!add_bytes(&b.bytes,bytes))
                return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp projection bundle bytes overflow");
        }
        bundles[n++]=b;
    }
    *count=n;return LIE_OK;
}
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
static lie_status native_f32_collect(const lie_qwen4exp_gguf *model,
    const projection_bundle *bundles,uint32_t bundle_count,
    lie_native_f32_exact *out,lie_error *e) {
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    if(!c||!file||c->trunk_layers>LIE_QWEN4EXP_Q2_LAYERS||
       bundle_count>LIE_QWEN4EXP_Q2_LAYERS||(bundle_count&&!bundles))
        return fail(e,LIE_INVALID,"Missing native FP32 source catalogue");
    lie_native_f32_exact_entry entries[LIE_NATIVE_F32_EXACT_LIMIT]={0};
    uint32_t count=0u;
    for(uint32_t i=0;i<c->trunk_layers;++i) {
        const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(model,i);
        if(!l)return fail(e,LIE_INVALID,"Missing native FP32 source layer");
        const lie_qwen4exp_tensor *t=&l->router;
        const lie_gguf_tensor_info *v=t->info;
        if(!v||v->type!=LIE_GGUF_F32||v->rank!=2u||
           v->dimensions[0]!=2560u||v->dimensions[1]!=512u)continue;
        if(t->index>UINT32_MAX||lie_gguf_file_tensor_at(file,t->index)!=v||
           v->data_bytes!=UINT64_C(2560)*512u*4u)
            return fail(e,LIE_INVALID,"Native FP32 router source identity differs");
        entries[count++]=(lie_native_f32_exact_entry){
            .indices={(uint32_t)t->index,0u},.parts=1u,.n=512u};
    }
    for(uint32_t i=0;i<bundle_count;++i) {
        const projection_bundle *b=&bundles[i];
        if(b->count!=4u)continue;
        uint32_t eligible=1u;
        for(uint32_t j=2u;j<4u;++j) {
            const lie_gguf_tensor_info *v=lie_gguf_file_tensor_at(file,b->indices[j]);
            if(!v||v->type!=LIE_GGUF_F32) {eligible=0u;continue;}
            if(v->rank!=2u||v->dimensions[0]!=2560u||v->dimensions[1]!=48u||
               v->data_bytes!=UINT64_C(2560)*48u*4u||
               (j==3u&&b->offsets[3]!=b->offsets[2]+v->data_bytes))
                return fail(e,LIE_INVALID,"Native FP32 GDN source extent differs");
        }
        if(eligible)entries[count++]=(lie_native_f32_exact_entry){
            .indices={b->indices[2],b->indices[3]},.parts=2u,.n=96u};
    }
    return lie_native_f32_exact_plan(entries,count,out,e);
}
static lie_status native_f32_check(void *opaque,lie_error *e) {
    lie_cuda_qwen4exp_weights *w=opaque;
    return lie_gguf_file_check(lie_qwen4exp_gguf_file(w->model),e);
}
static lie_status native_f32_read(void *opaque,uint32_t index,void *out,
    size_t bytes,lie_error *e) {
    lie_cuda_qwen4exp_weights *w=opaque;
    return lie_gguf_tensor_read(lie_qwen4exp_gguf_file(w->model),index,0,out,bytes,e);
}
static lie_status native_f32_allocate(void *opaque,uint64_t bytes,void **out,lie_error *e) {
    return lie_cuda_memory_allocate(((lie_cuda_qwen4exp_weights *)opaque)->memory,bytes,out,e);
}
static lie_status native_f32_upload(void *opaque,lie_cuda_span destination,
    const void *source,lie_error *e) {
    lie_cuda_qwen4exp_weights *w=opaque;
    cudaStream_t stream=lie_cuda_weight_source_stream(w->source);
    if(!stream)return fail(e,LIE_INVALID,"Missing native FP32 exact weight upload stream");
    const cudaError_t submitted=cudaMemcpyAsync(destination.data,source,(size_t)destination.bytes,
        cudaMemcpyHostToDevice,stream);
    /* Reuse of the host staging block and later graph capture both require
     * the copy to finish. This runs only during owner startup. */
    const cudaError_t drained=cudaStreamSynchronize(stream);
    const cudaError_t code=submitted==cudaSuccess?drained:submitted;
    return code==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
static lie_status native_f32_retire(void *opaque,lie_cuda_span allocation,lie_error *e) {
    return lie_cuda_memory_retire(((lie_cuda_qwen4exp_weights *)opaque)->memory,
        (lie_cache_buffer){allocation.data,allocation.bytes},e);
}
static const lie_native_f32_exact_ops native_f32_ops={native_f32_check,native_f32_read,
    native_f32_allocate,native_f32_upload,native_f32_retire};
lie_status lie_cuda_qwen4exp_weights_native_f32_price(const lie_qwen4exp_gguf *model,
    uint64_t *device_bytes,uint64_t *host_bytes,lie_error *e) {
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    const size_t tensors=file?lie_gguf_tensor_count(file):0;
    if(!device_bytes||!host_bytes||!tensors||tensors>UINT32_MAX)
        return fail(e,LIE_INVALID,"Missing native FP32 exact memory price input");
    projection_bundle bundles[LIE_QWEN4EXP_Q2_LAYERS];
    uint32_t bundle_count;
    lie_status s=collect_projection_bundles(model,(uint32_t)tensors,bundles,&bundle_count,e);
    if(s!=LIE_OK)return s;
    lie_native_f32_exact plan;
    s=native_f32_collect(model,bundles,bundle_count,&plan,e);
    if(s!=LIE_OK)return s;
    *device_bytes=plan.bytes;
    /* Index storage, bounded stack planning and one full/compact pair. */
    *host_bytes=plan.bytes?tensors+plan.max_source_bytes+plan.max_compact_bytes+
        3u*sizeof(lie_native_f32_exact):0;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_weights_native_f32_prepare(lie_cuda_qwen4exp_weights *w,
    uint64_t admitted_bytes,uint64_t workspace_debit,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing native FP32 exact weight owner");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Native FP32 exact storage belongs to another creator");
    if(!w->loaded||w->failed||w->native_f32_lookup||w->native_f32_workspace_debit||
       !admitted_bytes||workspace_debit<admitted_bytes)
        return fail(e,LIE_INVALID,"Invalid native FP32 exact preparation state");
    lie_status s=native_f32_collect(w->model,w->projection_bundles,w->projection_bundle_count,
        &w->native_f32,e);
    if(s!=LIE_OK)return s;
    uint64_t combined=w->resident_bytes;
    if(w->native_f32.bytes!=admitted_bytes||
       !add_bytes(&combined,w->packed_expert_bytes)||
       !add_bytes(&combined,w->fp8_prefill_budget_bytes)||
       !add_bytes(&combined,admitted_bytes)||combined>w->resident_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Native FP32 exact storage differs from admitted weights");
    w->native_f32_lookup=calloc(w->tensor_count,1u);
    if(!w->native_f32_lookup) {
        w->native_f32_workspace_debit=workspace_debit;
        return LIE_OK;
    }
    for(uint32_t i=0;i<w->native_f32.count;++i)
        w->native_f32_lookup[w->native_f32.entries[i].indices[0]]=(uint8_t)(i+1u);
    lie_error error={0};
    s=lie_native_f32_exact_prepare(&w->native_f32,&native_f32_ops,w,&error);
    if(s==LIE_RESOURCE_LIMIT&&!w->native_f32.allocation.data) {
        free(w->native_f32_lookup);
        w->native_f32_lookup=NULL;
        w->native_f32_workspace_debit=workspace_debit;
        return LIE_OK;
    }
    if(s!=LIE_OK) {
        if(e)*e=error;
        w->failed=1;
        return s;
    }
    w->resident_bytes+=admitted_bytes;
    w->loaded_bytes+=admitted_bytes;
    w->native_f32_workspace_debit=workspace_debit;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_weights_native_f32_claim(lie_cuda_qwen4exp_weights *w,
    const struct lie_cuda_qwen4exp_runtime *runtime,uint64_t debit,uint32_t *resident,
    lie_error *e) {
    if(!w||!runtime||!resident)return fail(e,LIE_INVALID,"Missing native FP32 runtime loan input");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Native FP32 runtime loan belongs to another creator");
    if(!w->loaded||w->failed||debit!=w->native_f32_workspace_debit||
       (w->native_f32_lookup&&!w->native_f32.ready))
        return fail(e,LIE_INVALID,"Native FP32 runtime debit differs from weight admission");
    if(w->native_f32_lookup&&w->native_f32_runtime)
        return fail(e,LIE_RESOURCE_LIMIT,"Native FP32 cache already has a runtime owner");
    *resident=w->native_f32_lookup!=NULL;
    if(*resident)w->native_f32_runtime=runtime;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_weights_native_f32_reclaim(lie_cuda_qwen4exp_weights *w,
    const struct lie_cuda_qwen4exp_runtime *runtime,lie_error *e) {
    if(!w||!runtime)return fail(e,LIE_INVALID,"Missing native FP32 reclaim input");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Native FP32 cache belongs to another creator");
    if(w->native_f32_runtime!=runtime||!w->native_f32_lookup||w->profile.capturing)
        return fail(e,LIE_INVALID,"Native FP32 reclaim requires the sole runtime loan outside capture");
    const uint64_t bytes=w->native_f32.bytes;
    if(bytes>w->resident_bytes||bytes>w->loaded_bytes)
        return fail(e,LIE_BACKEND_FAILED,"Native FP32 reclaim exceeds resident weight accounting");
    lie_status s=lie_native_f32_exact_close(&w->native_f32,&native_f32_ops,w,e);
    if(s!=LIE_OK)return s;
    free(w->native_f32_lookup);
    w->native_f32_lookup=NULL;
    w->native_f32_runtime=NULL;
    w->resident_bytes-=bytes;
    w->loaded_bytes-=bytes;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_weights_native_f32_release(lie_cuda_qwen4exp_weights *w,
    const struct lie_cuda_qwen4exp_runtime *runtime,lie_error *e) {
    if(!w||!runtime)return fail(e,LIE_INVALID,"Missing native FP32 runtime release input");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Native FP32 runtime loan belongs to another creator");
    if(w->native_f32_runtime!=runtime)
        return fail(e,LIE_INVALID,"Native FP32 runtime release has a different owner");
    w->native_f32_runtime=NULL;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_weights_native_f32_exact(
    const lie_cuda_qwen4exp_tensor_view *v,lie_cuda_span *out,lie_error *e) {
    if(!v||!out||!v->owner||!v->source)
        return fail(e,LIE_INVALID,"Missing native FP32 exact source identity");
    const lie_cuda_qwen4exp_weights *w=v->owner;
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Native FP32 exact view belongs to another creator");
    if(!w->loaded||w->failed)return fail(e,LIE_INVALID,"Native FP32 exact query requires a completed load");
    const lie_qwen4exp_tensor *t=v->source;const lie_gguf_tensor_info *info=t->info;
    if(t->index>=w->tensor_count||!info||
       lie_gguf_file_tensor_at(lie_qwen4exp_gguf_file(w->model),t->index)!=info||
       info->type!=LIE_GGUF_F32||info->rank!=2u||
       v->type!=LIE_GGUF_F32||v->rank!=2u||
       !v->encoded.data||v->encoded.data!=w->spans[t->index].data||
       w->spans[t->index].bytes!=info->data_bytes||
       v->dimensions[0]!=info->dimensions[0]||
       memcmp(v->dimensions+2,info->dimensions+2,(LIE_GGUF_RANK_LIMIT-2u)*sizeof(uint64_t))||
       v->packed_only||v->fp8_prefill_budget_bytes||
       v->hc_q8.data||v->hc_q8.bytes||v->hc_q8_phase_mask||
       v->packed_q8_codes.data||v->packed_q8_codes.bytes||v->packed_q8_scales.data||v->packed_q8_scales.bytes||
       v->packed_joint_q8_codes.data||v->packed_joint_q8_codes.bytes||
       v->packed_joint_q8_scales.data||v->packed_joint_q8_scales.bytes||v->packed_joint_q8_columns)
        return fail(e,LIE_INVALID,"Native FP32 exact view differs from original resident source");
    const lie_native_f32_exact *p=&w->native_f32;
    if(!w->native_f32_lookup) {
        *out=(lie_cuda_span){0};
        return LIE_OK;
    }
    if(!p->ready)
        return fail(e,LIE_BACKEND_FAILED,"Native FP32 exact source index is not prepared");
    const uint32_t slot=w->native_f32_lookup[t->index];
    if(slot&&v->dimensions[1]!=info->dimensions[1]) {
        if(slot>p->count)return fail(e,LIE_BACKEND_FAILED,"Native FP32 exact index is invalid");
        const lie_native_f32_exact_entry *entry=&p->entries[slot-1u];
        if(entry->parts!=2u||entry->indices[0]!=t->index||
           v->dimensions[1]!=entry->n||v->encoded.bytes!=2u*info->data_bytes)
            return fail(e,LIE_INVALID,"Native FP32 exact joined view has invalid extent");
    } else if(v->dimensions[1]!=info->dimensions[1]||v->encoded.bytes!=info->data_bytes)
        return fail(e,LIE_INVALID,"Native FP32 exact view has invalid extent");
    if(slot) {
        if(slot>p->count)return fail(e,LIE_BACKEND_FAILED,"Native FP32 exact index is invalid");
        const lie_native_f32_exact_entry *entry=&p->entries[slot-1u];
        if(entry->indices[0]!=t->index)return fail(e,LIE_BACKEND_FAILED,"Native FP32 source index changed");
        /* An individual alpha/beta child is a valid raw view, but only the
         * actually reached joined N96 projection owns a compact entry. */
        if(v->dimensions[1]!=entry->n){*out=(lie_cuda_span){0};return LIE_OK;}
        if(entry->parts==2u) {
            const uint32_t second=entry->indices[1];
            const lie_gguf_tensor_info *child=lie_gguf_file_tensor_at(lie_qwen4exp_gguf_file(w->model),second);
            if(second>=w->tensor_count||!child||child->type!=LIE_GGUF_F32||child->rank!=2u||
               child->dimensions[0]!=2560u||child->dimensions[1]!=48u||
               child->data_bytes!=info->data_bytes||w->spans[second].bytes!=child->data_bytes||
               (uintptr_t)v->encoded.data>UINTPTR_MAX-info->data_bytes||
               (uintptr_t)w->spans[second].data!=(uintptr_t)v->encoded.data+info->data_bytes)
                return fail(e,LIE_INVALID,"Native FP32 exact joined source is not adjacent");
        }
        const uint64_t bytes=(uint64_t)entry->n*2560u*2u;
        if(v->dimensions[0]!=2560u||v->encoded.bytes!=2u*bytes||
           !p->allocation.data||p->allocation.bytes!=p->bytes||
           entry->offset>p->bytes||bytes>p->bytes-entry->offset)
            return fail(e,LIE_BACKEND_FAILED,"Native FP32 exact storage exceeds its admission");
        if(entry->eligible) {
            *out=(lie_cuda_span){(unsigned char *)p->allocation.data+(size_t)entry->offset,bytes};
            return LIE_OK;
        }
    }
    *out=(lie_cuda_span){0};return LIE_OK;
}
#endif
static projection_bundle *find_projection_bundle(lie_cuda_qwen4exp_weights *w,
    uint32_t index) {
    for(uint32_t i=0;i<w->projection_bundle_count;++i)for(unsigned j=0;j<w->projection_bundles[i].count;++j)
        if(w->projection_bundles[i].indices[j]==index)return &w->projection_bundles[i];
    return NULL;
}
static lie_status projection_q8_prefix(const lie_gguf_file *file,
    const projection_bundle *b,uint32_t *columns,uint64_t *raw_bytes,
    lie_error *e) {
    uint64_t n=0u,bytes=0u;
    for(uint32_t j=0;j<b->count;++j) {
        const lie_gguf_tensor_info *t=lie_gguf_file_tensor_at(file,b->indices[j]);
        if(!t||t->type!=LIE_GGUF_Q8_0)break;
        if(t->rank!=2u||t->dimensions[0]!=2560u||
           t->dimensions[1]>UINT32_MAX-n||b->offsets[j]!=bytes||
           t->data_bytes>UINT64_MAX-bytes)
            return fail(e,LIE_INVALID,"Invalid Qwen4Exp joint Q8 prefix");
        n+=t->dimensions[1];bytes+=t->data_bytes;
    }
    if(n<64u||bytes!=n*(2560u/32u)*34u)
        return fail(e,LIE_INVALID,"Qwen4Exp joint Q8 prefix has invalid extent");
    *columns=(uint32_t)n;*raw_bytes=bytes;return LIE_OK;
}
#ifdef LIE_SPARK_Q8_GDN_PREFILL
static int gdn_prefill_bundle(const lie_gguf_file *file,const projection_bundle *bundle) {
    if(bundle->count!=4u)return 0;
    uint32_t columns=0;
    uint64_t raw_bytes=0;
    return projection_q8_prefix(file,bundle,&columns,&raw_bytes,NULL)==LIE_OK&&
        columns==LIE_Q8_GDN_PREFILL_N&&raw_bytes==LIE_Q8_GDN_PREFILL_RAW_BYTES;
}

#ifdef LIE_SPARK_Q8_GDN_OUTPUT_PREFILL
static const lie_qwen4exp_tensor *gdn_output_tensor(const lie_qwen4exp_gguf *model,uint32_t layer) {
    const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(model,layer);
    if(!l||l->kind!=LIE_QWEN4EXP_RECURRENT)return NULL;
    const lie_qwen4exp_tensor *tensor=&l->recurrent[8];
    const lie_gguf_tensor_info *info=tensor->info;
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    if(!info||tensor->index>=lie_gguf_tensor_count(file)||
       lie_gguf_file_tensor_at(file,tensor->index)!=info||
       info->type!=LIE_GGUF_Q8_0||info->rank!=2u||
       info->dimensions[0]!=LIE_Q8_GDN_OUTPUT_K||info->dimensions[1]!=LIE_Q8_GDN_OUTPUT_N||
       info->data_bytes!=lie_cuda_q8_gdn_raw_bytes(LIE_Q8_GDN_OUTPUT_N,LIE_Q8_GDN_OUTPUT_K))
        return NULL;
    return tensor;
}
#endif

static uint64_t gdn_prefill_bytes(const lie_qwen4exp_gguf *model,
    const projection_bundle *bundles,uint32_t count) {
    const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(model,0u);
    if(!layer||!layer->gate_experts.info||!layer->down_experts.info||
       layer->gate_experts.info->type!=LIE_GGUF_IQ2_XXS||
       layer->down_experts.info->type!=LIE_GGUF_Q2_K)return 0;
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    uint64_t result=0;
    for(uint32_t i=0;i<count;++i)
        if(gdn_prefill_bundle(file,&bundles[i]))result+=LIE_Q8_GDN_PREFILL_OPERAND_BYTES;
#ifdef LIE_SPARK_Q8_GDN_OUTPUT_PREFILL
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(model);
    for(uint32_t i=0;i<config->trunk_layers;++i)
        if(gdn_output_tensor(model,i))
            result+=lie_cuda_q8_gdn_operand_bytes(LIE_Q8_GDN_OUTPUT_N,LIE_Q8_GDN_OUTPUT_K);
#endif
    return result?result+LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES:0;
}
#endif

static lie_status upload_projection_bundle_tensor(lie_cuda_qwen4exp_weights *w,
    projection_bundle *b,uint32_t index,const lie_gguf_tensor_info *info,
    lie_error *e) {
    if(!b->storage.data) {
        b->storage.bytes=b->bytes;
        lie_status s=lie_cuda_memory_allocate(w->memory,b->bytes,&b->storage.data,e);
        if(s!=LIE_OK)return s;
        uintptr_t base=(uintptr_t)b->storage.data;
        if(!base || base%16u || b->bytes>UINTPTR_MAX-base)
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp projection bundle allocation is invalid");
        const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
        for(uint32_t j=0;j<b->count;++j) {
            const lie_gguf_tensor_info *t=lie_gguf_file_tensor_at(file,b->indices[j]);
            w->spans[b->indices[j]]=(lie_cuda_span){
                (void *)(base+b->offsets[j]),t->data_bytes};
        }
    }
    return lie_cuda_weight_source_upload(w->source,info->name,w->spans[index],e);
}
static lie_status collect_tensor(collect_state *s,const lie_qwen4exp_tensor *t,lie_error *e) {
    if(!t || t->index==SIZE_MAX || !t->info)
        return fail(e,LIE_INVALID,"Qwen4Exp AR profile contains an unbound tensor");
    if(t->index>=lie_gguf_tensor_count(s->file) ||
       lie_gguf_file_tensor_at(s->file,t->index)!=t->info)
        return fail(e,LIE_INVALID,"Qwen4Exp tensor descriptor is outside its pinned GGUF");
    if(t->index==s->ple_index || s->seen[t->index])return LIE_OK;
    if(s->count==lie_gguf_tensor_count(s->file) || !add_bytes(&s->bytes,t->info->data_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp resident tensor plan overflows");
    s->seen[t->index]=1;s->order[s->count++]=(uint32_t)t->index;return LIE_OK;
}
static lie_status collect_all(const lie_qwen4exp_gguf *model,uint8_t *seen,
    uint32_t *order,collect_state *state,lie_error *e) {
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    const lie_qwen4exp_global *g=lie_qwen4exp_gguf_global(model);
    if(!file || !c || !g)return fail(e,LIE_INVALID,"Missing validated Qwen4Exp model catalogue");
    *state=(collect_state){.file=file,.seen=seen,.order=order,.ple_index=g->ple_table.index};
    lie_status s;
#define ADD(t) do { s=collect_tensor(state,&(t),e);if(s!=LIE_OK)return s; } while(0)
    ADD(g->embedding);ADD(g->output);ADD(g->hc_head_norm);ADD(g->hc_head_down);ADD(g->hc_head_up);
    for(uint32_t i=0;i<c->trunk_layers;++i) {
        const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(model,i);
        if(!l)return fail(e,LIE_INVALID,"Qwen4Exp AR layer catalogue is incomplete");
        ADD(l->attn_norm);ADD(l->attn_down);ADD(l->attn_up);ADD(l->attn_inject);
        ADD(l->ffn_norm);ADD(l->ffn_down);ADD(l->ffn_up);ADD(l->ffn_inject);
        ADD(l->router);ADD(l->gate_experts);ADD(l->up_experts);ADD(l->down_experts);
        ADD(l->shared_router);ADD(l->shared_gate);ADD(l->shared_up);ADD(l->shared_down);
        if(l->kind==LIE_QWEN4EXP_RECURRENT) {
            for(size_t j=0;j<sizeof(l->recurrent)/sizeof(l->recurrent[0]);++j)ADD(l->recurrent[j]);
        } else if(l->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            for(size_t j=0;j<sizeof(l->attention)/sizeof(l->attention[0]);++j)ADD(l->attention[j]);
        } else return fail(e,LIE_INVALID,"Qwen4Exp layer has an unknown attention kind");
        if(i==c->ple_layer)for(size_t j=0;j<sizeof(l->ple)/sizeof(l->ple[0]);++j)ADD(l->ple[j]);
    }
#undef ADD
    return LIE_OK;
}

static int tensor_elements(const lie_gguf_tensor_info *info,uint64_t *out) {
    if(!info || !out || !info->rank || info->rank>LIE_GGUF_RANK_LIMIT)return 0;
    uint64_t n=1;
    for(uint32_t i=0;i<info->rank;++i) {
        if(!info->dimensions[i] || info->dimensions[i]>UINT64_MAX/n)return 0;
        n*=info->dimensions[i];
    }
    *out=n;return 1;
}

static int cscale_source_bytes(const lie_gguf_tensor_info *info,uint64_t elements,
                               uint64_t *out) {
    if(info->type==LIE_GGUF_F32) {
        if(elements>UINT64_MAX/4u)return 0;
        *out=elements*4u;return 1;
    }
    if(info->type==LIE_GGUF_F16 || info->type==LIE_GGUF_BF16) {
        if(elements>UINT64_MAX/2u)return 0;
        *out=elements*2u;return 1;
    }
    if(info->type==LIE_GGUF_Q8_0 && elements%32u==0 && elements/32u<=UINT64_MAX/34u) {
        *out=elements/32u*34u;return 1;
    }
    return 0;
}

static lie_status add_cscale(cscale_plan *plan,const lie_gguf_file *file,
    const lie_qwen4exp_tensor *tensor,lie_error *e) {
    if(!plan || !file || !tensor || !tensor->info ||
       tensor->index>=lie_gguf_tensor_count(file) ||
       lie_gguf_file_tensor_at(file,tensor->index)!=tensor->info)
        return fail(e,LIE_INVALID,"Qwen4Exp cscale descriptor is outside its pinned GGUF");
    for(uint32_t i=0;i<plan->count;++i)
        if(plan->entries[i].tensor_index==tensor->index)return LIE_OK;
    if(plan->count>=LIE_QWEN4EXP_CSCALE_LIMIT)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp cscale tensor count exceeds its fixed profile bound");
    const lie_gguf_tensor_info *info=tensor->info;
    uint64_t elements,source_bytes,gamma_bytes;
    if((info->rank!=1 && info->rank!=2) || !tensor_elements(info,&elements) ||
       !cscale_source_bytes(info,elements,&source_bytes) ||
       source_bytes!=info->data_bytes || info->data_bytes>SIZE_MAX ||
       elements>UINT64_MAX/sizeof(float) || elements>SIZE_MAX/sizeof(float))
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp cscale tensor has an unsupported source encoding or shape");
    gamma_bytes=elements*sizeof(float);
    if(gamma_bytes>UINT64_MAX-plan->bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp cscale arena size overflows");
    plan->entries[plan->count++]=(cscale_entry){.tensor_index=(uint32_t)tensor->index,
        .rank=info->rank,.elements=elements,.offset=plan->bytes,.bytes=gamma_bytes};
    plan->bytes+=gamma_bytes;
    if(source_bytes>plan->max_source_bytes)plan->max_source_bytes=source_bytes;
    return LIE_OK;
}

static lie_status collect_cscales(const lie_qwen4exp_gguf *model,
    cscale_plan *plan,lie_error *e) {
    if(!model || !plan)return fail(e,LIE_INVALID,"Invalid Qwen4Exp cscale plan request");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(model);
    const lie_qwen4exp_global *global=lie_qwen4exp_gguf_global(model);
    if(!file || !config || !global || config->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Qwen4Exp cscale plan requires the validated 48-layer model");
    memset(plan,0,sizeof(*plan));
    lie_status s=add_cscale(plan,file,&global->hc_head_norm,e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<config->trunk_layers;++i) {
        const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(model,i);
        if(!layer)return fail(e,LIE_INVALID,"Qwen4Exp cscale layer catalogue is incomplete");
        s=add_cscale(plan,file,&layer->attn_norm,e);if(s!=LIE_OK)return s;
        s=add_cscale(plan,file,&layer->ffn_norm,e);if(s!=LIE_OK)return s;
        if(layer->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            const uint32_t which[]={4,5,8,9};
            for(size_t j=0;j<sizeof(which)/sizeof(which[0]);++j) {
                s=add_cscale(plan,file,&layer->attention[which[j]],e);
                if(s!=LIE_OK)return s;
            }
        } else if(layer->kind!=LIE_QWEN4EXP_RECURRENT) {
            return fail(e,LIE_INVALID,"Qwen4Exp cscale layer has an unknown schedule kind");
        }
        if(i==config->ple_layer) {
            for(uint32_t j=2;j<=4;++j) {
                s=add_cscale(plan,file,&layer->ple[j],e);if(s!=LIE_OK)return s;
            }
        }
    }
    if(plan->count!=1u+2u*LIE_QWEN4EXP_Q2_LAYERS+4u*config->full_attention_layers+3u)
        return fail(e,LIE_INVALID,"Qwen4Exp cscale profile has an unexpected tensor count");
    return LIE_OK;
}

static cscale_entry *find_cscale(cscale_entry *entries,uint32_t count,uint32_t index) {
    for(uint32_t i=0;i<count;++i)
        if(entries[i].tensor_index==index)return &entries[i];
    return NULL;
}
static int tensor_encoding(uint32_t type,lie_weight_encoding *encoding) {
    if(!encoding)return 0;
    switch(type) {
        case LIE_GGUF_F32:*encoding=LIE_WEIGHT_ENCODING_F32;return 1;
        case LIE_GGUF_F16:*encoding=LIE_WEIGHT_ENCODING_F16;return 1;
        case LIE_GGUF_BF16:*encoding=LIE_WEIGHT_ENCODING_BF16;return 1;
        case LIE_GGUF_Q8_0:*encoding=LIE_WEIGHT_ENCODING_Q8_0;return 1;
        default:return 0;
    }
}
static lie_status add_bf16_view(bf16_view_plan *plan,const lie_gguf_file *file,
    const lie_qwen4exp_tensor *tensor,lie_error *e) {
    if(!plan || !file || !tensor || !tensor->info ||
       tensor->index>=lie_gguf_tensor_count(file) ||
       lie_gguf_file_tensor_at(file,tensor->index)!=tensor->info)
        return fail(e,LIE_INVALID,"Qwen4Exp BF16 cast descriptor is outside its pinned GGUF");
    for(uint32_t i=0;i<plan->count;++i)
        if(plan->entries[i].tensor_index==tensor->index)return LIE_OK;
    lie_weight_encoding encoding;
    uint64_t elements=1;
    const lie_gguf_tensor_info *info=tensor->info;
    if(!tensor_encoding(info->type,&encoding) || !info->rank ||
       info->rank>LIE_GGUF_RANK_LIMIT || info->data_bytes>SIZE_MAX)
        return fail_tensor(e,LIE_UNSUPPORTED,info,
            "source encoding cannot be cast to BF16");
    for(uint32_t i=0;i<info->rank;++i) {
        if(!info->dimensions[i] || info->dimensions[i]>UINT64_MAX/elements)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp BF16 cast element count overflows");
        elements*=info->dimensions[i];
    }
    if(elements>SIZE_MAX || elements>UINT64_MAX/sizeof(uint16_t) ||
       plan->count>=LIE_QWEN4EXP_BF16_VIEW_LIMIT)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp BF16 cast plan exceeds its fixed bound");
    size_t encoded_bytes=0;
    if(lie_weight_row_bytes(encoding,(size_t)elements,&encoded_bytes)!=LIE_WEIGHT_OK ||
       encoded_bytes!=info->data_bytes)
        return fail_tensor(e,LIE_UNSUPPORTED,info,
            "BF16 cast source encoding has invalid extent");
    /* A BF16 source is already the exact TensorFold runtime representation. */
    uint64_t bytes=info->type==LIE_GGUF_BF16?0:elements*sizeof(uint16_t);
    if(bytes>UINT64_MAX-plan->bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp BF16 cast arena size overflows");
    plan->entries[plan->count++]=(bf16_view_entry){.tensor_index=(uint32_t)tensor->index,
        .rank=info->rank,.elements=elements,.offset=plan->bytes,.bytes=bytes};
    plan->bytes+=bytes;
    if(bytes) {
        if(info->data_bytes>plan->max_source_bytes)plan->max_source_bytes=info->data_bytes;
        if(elements>plan->max_elements)plan->max_elements=elements;
    }
    return LIE_OK;
}
static lie_status collect_bf16_views(const lie_qwen4exp_gguf *model,
    bf16_view_plan *plan,lie_error *e) {
    if(!model || !plan)return fail(e,LIE_INVALID,"Invalid Qwen4Exp BF16 cast plan request");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(model);
    if(!file || !config || config->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Qwen4Exp BF16 cast plan requires the validated 48-layer model");
    memset(plan,0,sizeof(*plan));
    uint32_t targets=0;
    for(uint32_t i=0;i<config->trunk_layers;++i) {
        const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(model,i);
        if(!layer)return fail(e,LIE_INVALID,"Qwen4Exp BF16 cast layer catalogue is incomplete");
        if(layer->kind==LIE_QWEN4EXP_RECURRENT) {
            lie_status s=add_bf16_view(plan,file,&layer->recurrent[2],e);if(s!=LIE_OK)return s;
            s=add_bf16_view(plan,file,&layer->recurrent[7],e);if(s!=LIE_OK)return s;
            targets+=2u;
        } else if(layer->kind!=LIE_QWEN4EXP_QSA_ATTENTION) {
            return fail(e,LIE_INVALID,"Qwen4Exp BF16 cast profile has an unknown layer kind");
        }
        if(i==config->ple_layer) {
            lie_status s=add_bf16_view(plan,file,&layer->ple[5],e);if(s!=LIE_OK)return s;
            ++targets;
        }
    }
    if(targets!=config->recurrent_layers*2u+1u || plan->count!=targets ||
       (plan->bytes && (!plan->max_source_bytes || !plan->max_elements)))
        return fail(e,LIE_INVALID,"Qwen4Exp BF16 cast profile has an unexpected tensor count");
    return LIE_OK;
}
static bf16_view_entry *find_bf16_view(bf16_view_entry *entries,uint32_t count,
    uint32_t index) {
    for(uint32_t i=0;i<count;++i)
        if(entries[i].tensor_index==index)return &entries[i];
    return NULL;
}
static uint32_t packed_source_kind(const lie_cuda_qwen4exp_weights *w,uint32_t index) {
    if(!w->packed_resident)return 0u;
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(w->model);
    for(uint32_t i=0;i<c->trunk_layers;++i) {
        const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(w->model,i);
        if((w->packed_resident&1u)&&(index==l->gate_experts.index||index==l->up_experts.index))
            return w->packed_gate_up_kind;
        if((w->packed_resident&2u)&&index==l->down_experts.index)
            return LIE_EXPERT_PACK_Q2_DOWN;
    }
    return 0u;
}
static lie_status packed_resident_plan(const lie_qwen4exp_gguf *model,uint32_t mask,
    uint32_t kind,uint64_t *bytes,uint64_t *storage,lie_error *e) {
    *bytes=0u;*storage=0u;
    if(mask>3u)return fail(e,LIE_INVALID,"Invalid packed expert residency mask");
    if(!mask)return LIE_OK;
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    for(uint32_t i=0;i<c->trunk_layers;++i) {
        const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(model,i);
        const lie_qwen4exp_tensor *t[]={&l->gate_experts,&l->up_experts,&l->down_experts};
        for(uint32_t j=0;j<3u;++j)if(mask&(j==2u?2u:1u)) {
            if(!t[j]->info||t[j]->info->rank!=3u||
               t[j]->info->type!=(j==2u?LIE_GGUF_Q2_K:LIE_GGUF_IQ2_XXS)||
               !add_bytes(bytes,t[j]->info->data_bytes))
                return fail(e,LIE_INVALID,"Invalid original expert residency extent");
        }
        if(mask&1u) {
            lie_expert_pack_layout packed;
            const lie_gguf_tensor_info *info=l->gate_experts.info;
            if(info->dimensions[0]>UINT32_MAX||info->dimensions[1]>UINT32_MAX||
               !info->dimensions[2])return fail(e,LIE_INVALID,"Invalid IQ2 residency shape");
            lie_status st=lie_expert_pack_plan(kind,(uint32_t)info->dimensions[1],
                (uint32_t)info->dimensions[0],(uint32_t)info->dimensions[0],&packed,e);
            if(st!=LIE_OK)return st;
            if(packed.packed_bytes>UINT64_MAX/info->dimensions[2]||
               !add_bytes(storage,packed.packed_bytes*info->dimensions[2]))
                return fail(e,LIE_RESOURCE_LIMIT,"Packed IQ2 residency overflows");
        }
        if((mask&2u)&&!add_bytes(storage,l->down_experts.info->data_bytes))
            return fail(e,LIE_RESOURCE_LIMIT,"Packed Q2 residency overflows");
    }
    return LIE_OK;
}
static lie_status plan_internal(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_weights_options *o,lie_cuda_qwen4exp_weights_sizes *out,
    uint32_t gdn_admitted,uint64_t *gdn_bytes,lie_error *e) {
    if(!model || !o || !out || o->abi_version!=LIE_CUDA_QWEN4EXP_WEIGHTS_ABI ||
       o->struct_bytes!=sizeof(*o) || !o->resident_budget_bytes || !o->metadata_budget_bytes||
       !lie_expert_iq2_pair_tile_bytes(o->packed_gate_up_kind) ||
       o->packed_resident>3u || o->packed_dense_decode>1u ||
       o->packed_joint_decode>3u ||
       (o->packed_joint_decode&&!o->packed_dense_decode))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp CUDA weight plan request");
    /* The weight owner also protects callers that construct options directly. */
    if(o->fp8_prefill_budget_bytes || LIE_DS4_HC_Q8_PHASE_MASK)
        return fail(e,LIE_UNSUPPORTED,"Lossy model weight requantization is prohibited");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    lie_status s=lie_gguf_file_check(file,e);if(s!=LIE_OK)return s;
    size_t n=lie_gguf_tensor_count(file);
    if(!n || n>LIE_GGUF_TENSOR_LIMIT || n>UINT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp GGUF tensor count exceeds the CUDA catalogue bound");
    uint8_t *seen=calloc(n,1);uint32_t *order=calloc(n,sizeof(*order));
    if(!seen || !order) {free(seen);free(order);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp weight planning scratch");}
    collect_state cs={0};s=collect_all(model,seen,order,&cs,e);
    if(s!=LIE_OK) {free(seen);free(order);return s;}
    uint64_t packed_dense_bytes=0u;
    if(o->packed_dense_decode)for(uint32_t i=0;i<cs.count;++i) {
        const uint32_t index=order[i];
        const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,index);
        if(!dense_pack_eligible(model,index,info))continue;
        lie_cuda_q8_0_pack_sizes layout;
        s=lie_cuda_q8_0_pack_plan((uint32_t)info->dimensions[1],
            (uint32_t)info->dimensions[0],&layout,e);
        if(s!=LIE_OK||!add_bytes(&packed_dense_bytes,layout.code_bytes)||
           !add_bytes(&packed_dense_bytes,layout.scale_bytes)) {
            free(seen);free(order);
            return s!=LIE_OK?s:fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp packed dense budget overflows");
        }
    }
    cscale_plan scales={0};s=collect_cscales(model,&scales,e);
    if(s!=LIE_OK) {free(seen);free(order);return s;}
    bf16_view_plan casts={0};s=collect_bf16_views(model,&casts,e);
    if(s!=LIE_OK) {free(seen);free(order);return s;}
    projection_bundle bundles[LIE_QWEN4EXP_Q2_LAYERS];uint32_t bundle_count=0;
    s=collect_projection_bundles(model,(uint32_t)n,bundles,&bundle_count,e);
    if(s!=LIE_OK) {free(seen);free(order);return s;}
    uint64_t packed_joint_bytes=0u;
    for(uint32_t i=0;i<bundle_count;++i) {
        const projection_bundle *b=&bundles[i];
        const uint32_t bit=b->count==4u?1u:2u;
        if(!(o->packed_joint_decode&bit))continue;
        uint32_t columns=0u;uint64_t raw_bytes=0u;
        lie_cuda_q8_0_pack_sizes layout;
        s=projection_q8_prefix(file,b,&columns,&raw_bytes,e);
        if(s==LIE_OK)s=lie_cuda_q8_0_pack_plan(columns,2560u,&layout,e);
        if(s!=LIE_OK||raw_bytes>b->bytes||
           !add_bytes(&packed_joint_bytes,layout.code_bytes)||
           !add_bytes(&packed_joint_bytes,layout.scale_bytes)) {
            free(seen);free(order);
            return s!=LIE_OK?s:fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp packed joint budget overflows");
        }
    }
    uint64_t metadata=sizeof(lie_cuda_qwen4exp_weights),source_metadata;
#ifdef LIE_SPARK_HC_F16_SUBSET_DIAGNOSTIC
    if(!add_bytes(&metadata,2u*sizeof(lie_hc_f16_subset)+LIE_HC_F16_SUBSET_CHUNK)) {
        free(seen);free(order);
        return fail(e,LIE_RESOURCE_LIMIT,"HC F16 subset metadata exceeds the weight plan");
    }
#endif
    if((uint64_t)n>UINT64_MAX/sizeof(lie_cuda_span) ||
       !add_bytes(&metadata,(uint64_t)n*sizeof(lie_cuda_span)) ||
       !add_bytes(&metadata,(uint64_t)cs.count*sizeof(uint32_t)) ||
       !add_bytes(&metadata,(uint64_t)scales.count*sizeof(cscale_entry)) ||
       !add_bytes(&metadata,scales.bytes) ||
       !add_bytes(&metadata,scales.max_source_bytes) ||
       !add_bytes(&metadata,(uint64_t)casts.count*sizeof(bf16_view_entry)) ||
       !add_bytes(&metadata,(uint64_t)n*sizeof(fp8_prefill_entry)) ||
       (o->packed_dense_decode&&!add_bytes(&metadata,(uint64_t)n*sizeof(lie_cuda_span))) ||
       !add_bytes(&metadata,casts.bytes) ||
       !add_bytes(&metadata,casts.max_source_bytes)) {
        free(seen);free(order);
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp CUDA weight or cscale staging plan overflows");
    }
    uint64_t ple_bytes=0;const lie_qwen4exp_global *g=lie_qwen4exp_gguf_global(model);
    if(g->ple_table.index>=n || !g->ple_table.info ||
       lie_gguf_file_tensor_at(file,g->ple_table.index)!=g->ple_table.info ||
       g->ple_table.info->type!=LIE_GGUF_BF16)
        { free(seen);free(order);return fail(e,LIE_INVALID,"Qwen4Exp PLE source descriptor is invalid"); }
    ple_bytes=g->ple_table.info->data_bytes;
    uint64_t max_tensor_bytes=0;
    for(uint32_t i=0;i<cs.count;++i) {
        const lie_gguf_tensor_info *t=lie_gguf_file_tensor_at(file,order[i]);
        if(t->data_bytes>max_tensor_bytes)max_tensor_bytes=t->data_bytes;
    }
    s=lie_cuda_weight_source_plan(&(lie_cuda_weight_source_options){
        .max_loans=2,.metadata_budget_bytes=UINT64_MAX},&source_metadata,e);
    if(s!=LIE_OK) {free(seen);free(order);return s;}
    if(!add_bytes(&metadata,source_metadata)) {
        free(seen);free(order);return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp CUDA weight metadata plan overflows");
    }
    free(seen);free(order);
    hc_q8_plan hc={0};s=collect_hc_q8(model,&hc,e);if(s!=LIE_OK)return s;
    uint64_t resident_bytes=cs.bytes;
    uint64_t packed_bytes=0,packed_storage=0;
    s=packed_resident_plan(model,o->packed_resident,
        o->packed_gate_up_kind?o->packed_gate_up_kind:LIE_EXPERT_PACK_IQ2_PAIR,
        &packed_bytes,&packed_storage,e);if(s!=LIE_OK)return s;
    if(packed_bytes>cs.bytes)return fail(e,LIE_INVALID,"Packed residency exceeds original expert extents");
    resident_bytes-=packed_bytes;
    if(!add_bytes(&resident_bytes,packed_storage))
        return fail(e,LIE_RESOURCE_LIMIT,"Expanded packed residency overflows");
    if(!add_bytes(&resident_bytes,scales.bytes) ||
       !add_bytes(&resident_bytes,casts.bytes) ||
       !add_bytes(&resident_bytes,packed_dense_bytes) ||
       !add_bytes(&resident_bytes,packed_joint_bytes) ||
       !add_bytes(&resident_bytes,hc.bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp total resident weight plan overflows");
#ifdef LIE_SPARK_F16_HC_COMPLETE
    if(!add_bytes(&resident_bytes,LIE_HC_GATE_BYTES))
        return fail(e,LIE_RESOURCE_LIMIT,"HC complete-tile prefill module exceeds the weight plan");
#endif
    uint64_t admitted_bytes=resident_bytes;
    if(!add_bytes(&admitted_bytes,o->fp8_prefill_budget_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp FP8 prefill admission overflows");
    if(o->fp8_prefill_budget_bytes>SIZE_MAX ||
       scales.bytes>SIZE_MAX || scales.max_source_bytes>SIZE_MAX ||
       casts.bytes>SIZE_MAX || casts.max_source_bytes>SIZE_MAX ||
       casts.max_elements>SIZE_MAX/sizeof(uint16_t))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp cscale preparation exceeds the host address space");
    if(admitted_bytes>o->resident_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp AR weights exceed the admitted resident budget");
    if(metadata>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp CUDA weight metadata exceeds its budget");
    uint64_t gdn_charge=0;
#ifdef LIE_SPARK_Q8_GDN_PREFILL
    const uint64_t gdn_resident=gdn_admitted?gdn_prefill_bytes(model,bundles,bundle_count):0u;
    if(gdn_resident&&gdn_resident<=UINT64_MAX-LIE_Q8_GDN_PREFILL_CAPTURE_BYTES) {
        const uint64_t requested=gdn_resident+LIE_Q8_GDN_PREFILL_CAPTURE_BYTES;
        if(requested<=o->resident_budget_bytes-admitted_bytes) {
            gdn_charge=requested;
            resident_bytes+=gdn_charge;
        }
    }
#else
    (void)gdn_admitted;
#endif
    lie_cuda_qwen4exp_weights_sizes result={.tensor_count=(uint32_t)n,
        .resident_tensor_count=cs.count,.cscale_tensor_count=scales.count,
        .bf16_tensor_count=casts.count,.source_bytes=cs.bytes,.cscale_bytes=scales.bytes,
        .bf16_view_bytes=casts.bytes,.resident_bytes=resident_bytes,
        .ple_file_bytes=ple_bytes,
        .metadata_bytes=metadata,.max_tensor_bytes=max_tensor_bytes,
        .fp8_prefill_budget_bytes=o->fp8_prefill_budget_bytes,
        .packed_resident_bytes=packed_bytes,.packed_resident_storage_bytes=packed_storage,
        .packed_dense_decode_bytes=packed_dense_bytes,
        .packed_joint_decode_bytes=packed_joint_bytes,
        .hc_q8_bytes=hc.bytes,.hc_q8_phase_mask=LIE_DS4_HC_Q8_PHASE_MASK};
    if(gdn_bytes)*gdn_bytes=gdn_charge;
    *out=result;return LIE_OK;
}

uint32_t lie_cuda_qwen4exp_weights_gate_up_kind(const lie_cuda_qwen4exp_weights *w) {
    return w?w->packed_gate_up_kind:0u;
}
lie_status lie_cuda_qwen4exp_weights_dense_prefill_handle(
    lie_cuda_qwen4exp_weights *w,void **out,lie_error *e) {
    if(!w||!out)return fail(e,LIE_INVALID,"Missing DS4 prefill handle owner");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"DS4 prefill handle belongs to another creator");
    *out=w->dense_prefill_handle;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_plan(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_weights_options *o,lie_cuda_qwen4exp_weights_sizes *out,lie_error *e) {
    return lie_cuda_qwen4exp_weights_plan_gdn(model,o,out,NULL,e);
}
lie_status lie_cuda_qwen4exp_weights_plan_gdn(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_weights_options *o,lie_cuda_qwen4exp_weights_sizes *out,
    uint64_t *gdn_bytes,lie_error *e) {
    return plan_internal(model,o,out,1u,gdn_bytes,e);
}
lie_status lie_cuda_qwen4exp_weights_create(const lie_qwen4exp_gguf *model,
    lie_direct_reader *reader,lie_cuda_memory *memory,const lie_cuda_qwen4exp_weights_options *o,
    lie_cuda_qwen4exp_weights **out,lie_error *e) {
    return lie_cuda_qwen4exp_weights_create_gdn(model,reader,memory,o,1u,out,e);
}
lie_status lie_cuda_qwen4exp_weights_create_gdn(const lie_qwen4exp_gguf *model,
    lie_direct_reader *reader,lie_cuda_memory *memory,const lie_cuda_qwen4exp_weights_options *o,
    uint32_t gdn_admitted,lie_cuda_qwen4exp_weights **out,lie_error *e) {
    if(!out || *out || !reader || !memory)return fail(e,LIE_INVALID,"Invalid Qwen4Exp CUDA weight owner destination");
    lie_cuda_qwen4exp_weights_sizes z;
    uint64_t gdn_charge=0;
    lie_status s=plan_internal(model,o,&z,gdn_admitted,&gdn_charge,e);
    if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_weights *w=calloc(1,sizeof(*w));
    if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp CUDA weight owner");
    s=collect_hc_q8(model,&w->hc_q8,e);if(s!=LIE_OK){free(w);return s;}
    w->owner=pthread_self();w->model=model;w->reader=reader;w->memory=memory;
    w->tensor_count=z.tensor_count;w->resident_count=z.resident_tensor_count;
    w->cscale_count=z.cscale_tensor_count;w->source_bytes=z.source_bytes;
    w->bf16_count=z.bf16_tensor_count;w->bf16_bytes=z.bf16_view_bytes;
    w->cscale_bytes=z.cscale_bytes;
    w->resident_bytes=z.resident_bytes-z.packed_resident_storage_bytes-
        z.packed_dense_decode_bytes-z.packed_joint_decode_bytes-z.hc_q8_bytes;
#ifdef LIE_SPARK_F16_HC_COMPLETE
    w->resident_bytes-=LIE_HC_GATE_BYTES;
#endif
    w->packed_reserved_bytes=z.packed_resident_storage_bytes;
    w->packed_source_bytes=z.packed_resident_bytes;w->packed_resident=o->packed_resident;
    w->packed_gate_up_kind=o->packed_gate_up_kind?o->packed_gate_up_kind:LIE_EXPERT_PACK_IQ2_PAIR;
    w->packed_dense_reserved_bytes=z.packed_dense_decode_bytes;
    w->packed_dense_decode=o->packed_dense_decode;
    w->packed_joint_reserved_bytes=z.packed_joint_decode_bytes;
    w->packed_joint_decode=o->packed_joint_decode;
    w->resident_budget_bytes=o->resident_budget_bytes;
    w->fp8_prefill_budget_bytes=o->fp8_prefill_budget_bytes;
    w->ple_file_bytes=z.ple_file_bytes;w->metadata_bytes=z.metadata_bytes;
    w->spans=calloc(w->tensor_count,sizeof(*w->spans));w->order=calloc(w->resident_count,sizeof(*w->order));
    w->cscales=calloc(w->cscale_count,sizeof(*w->cscales));
    w->bf16_views=calloc(w->bf16_count,sizeof(*w->bf16_views));
    w->fp8_prefill=calloc(w->tensor_count,sizeof(*w->fp8_prefill));
    if(w->packed_dense_decode)
        w->packed_dense=calloc(w->tensor_count,sizeof(*w->packed_dense));
    uint8_t *seen=calloc(w->tensor_count,1);
    if(!w->spans || !w->order || !w->cscales ||
       (w->bf16_count && !w->bf16_views) || !w->fp8_prefill ||
       (w->packed_dense_decode&&!w->packed_dense) || !seen) {
        free(seen);free(w->spans);free(w->order);free(w->cscales);free(w->bf16_views);free(w->fp8_prefill);free(w->packed_dense);free(w);
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp resident tensor catalogue");
    }
    collect_state cs={0};s=collect_all(model,seen,w->order,&cs,e);free(seen);
    if(s!=LIE_OK) {free(w->spans);free(w->order);free(w->cscales);free(w->bf16_views);free(w->fp8_prefill);free(w->packed_dense);free(w);return s;}
    cscale_plan scales={0};s=collect_cscales(model,&scales,e);
    if(s!=LIE_OK) {free(w->spans);free(w->order);free(w->cscales);free(w->bf16_views);free(w->fp8_prefill);free(w->packed_dense);free(w);return s;}
    bf16_view_plan casts={0};s=collect_bf16_views(model,&casts,e);
    if(s!=LIE_OK) {free(w->spans);free(w->order);free(w->cscales);free(w->bf16_views);free(w->fp8_prefill);free(w->packed_dense);free(w);return s;}
    if(cs.count!=w->resident_count || cs.bytes!=w->source_bytes ||
       scales.count!=w->cscale_count || scales.bytes!=w->cscale_bytes ||
       casts.count!=w->bf16_count || casts.bytes!=w->bf16_bytes) {
        free(w->spans);free(w->order);free(w->cscales);free(w->bf16_views);free(w->fp8_prefill);free(w->packed_dense);free(w);
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp resident plan changed while creating its owner");
    }
    memcpy(w->cscales,scales.entries,(size_t)scales.count*sizeof(*w->cscales));
    if(casts.count)memcpy(w->bf16_views,casts.entries,(size_t)casts.count*sizeof(*w->bf16_views));
    s=collect_projection_bundles(model,w->tensor_count,w->projection_bundles,&w->projection_bundle_count,e);
    if(s!=LIE_OK) {
        free(w->spans);free(w->order);free(w->cscales);free(w->bf16_views);free(w->fp8_prefill);free(w->packed_dense);free(w);return s;
    }
#ifdef LIE_SPARK_Q8_GDN_PREFILL
    if(gdn_charge)
        w->gdn_prefill_reserved_bytes=gdn_charge-LIE_Q8_GDN_PREFILL_CAPTURE_BYTES;
#endif
    w->resident_bytes-=gdn_charge;
    lie_cuda_weight_source_options source_options={.max_loans=2,
        .metadata_budget_bytes=o->metadata_budget_bytes};
    *out=w;
    s=lie_cuda_weight_source_create_gguf(model,reader,memory,&source_options,&w->source,e);
    if(s!=LIE_OK) {w->failed=1;return s;}
    const lie_qwen4exp_global *globals=lie_qwen4exp_gguf_global(model);
    uint32_t needs_dense=globals&&globals->output.info&&
        globals->output.info->type==LIE_GGUF_Q4_0;
#ifdef LIE_DS4_CUBLAS_PREFILL_CANDIDATE
    needs_dense=1u;
#endif
#ifdef LIE_SPARK_Q8_GDN_PREFILL
    needs_dense|=w->gdn_prefill_reserved_bytes!=0u;
#endif
    if(needs_dense) {
        s=lie_cuda_ds4_dense_handle_create(&w->dense_prefill_handle,e);
        if(s!=LIE_OK){w->failed=1;return s;}
    }
    return LIE_OK;
}

static lie_status prepare_cscales(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(w->model);
    if(!file || !config || !w->cscales || !w->cscale_count ||
       !w->cscale_bytes || w->cscale_ready)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp cscale preparation state");
    uint64_t max_source=0;
    for(uint32_t i=0;i<w->cscale_count;++i) {
        const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,w->cscales[i].tensor_index);
        if(!info || info->data_bytes>SIZE_MAX)
            return fail(e,LIE_INVALID,"Qwen4Exp cscale source disappeared from its GGUF");
        if(info->data_bytes>max_source)max_source=info->data_bytes;
    }
    if(!max_source || max_source>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp cscale source scratch exceeds the host address space");
    float *staging=malloc((size_t)w->cscale_bytes);
    unsigned char *encoded=malloc((size_t)max_source);
    if(!staging || !encoded) {
        free(staging);free(encoded);
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded Qwen4Exp cscale staging");
    }
    for(uint32_t i=0;i<w->cscale_count;++i) {
        cscale_entry *entry=&w->cscales[i];
        const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,entry->tensor_index);
        lie_status s=lie_gguf_tensor_read(file,entry->tensor_index,0,encoded,
            (size_t)info->data_bytes,e);
        if(s!=LIE_OK) {free(staging);free(encoded);return s;}
        s=lie_qwen4exp_norm_decode(info->type,encoded,(size_t)info->data_bytes,
            (size_t)entry->elements,staging+(size_t)(entry->offset/sizeof(float)),
            (size_t)entry->elements,e);
        if(s!=LIE_OK) {free(staging);free(encoded);return s;}
    }
    free(encoded);
    float means[LIE_QWEN4EXP_NORM_SAMPLE_LAYERS];
    for(uint32_t i=0;i<config->trunk_layers;++i) {
        const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(w->model,i);
        cscale_entry *entry=layer?find_cscale(w->cscales,w->cscale_count,
            (uint32_t)layer->attn_norm.index):NULL;
        if(!entry) {
            free(staging);
            return fail(e,LIE_INVALID,"Qwen4Exp attention HC norm is missing from the cscale plan");
        }
        lie_status mean_status=lie_qwen4exp_norm_mean(
            staging+(size_t)(entry->offset/sizeof(float)),(size_t)entry->elements,
            &means[i],e);
        if(mean_status!=LIE_OK) {free(staging);return mean_status;}
    }
    lie_qwen4exp_norm_mode mode;
    lie_status s=lie_qwen4exp_norm_classify(means,&mode,e);
    if(s!=LIE_OK) {free(staging);return s;}
    for(uint32_t i=0;i<w->cscale_count;++i) {
        cscale_entry *entry=&w->cscales[i];
        float *values=staging+(size_t)(entry->offset/sizeof(float));
        s=lie_qwen4exp_norm_prepare(values,(size_t)entry->elements,mode,
            values,(size_t)entry->elements,e);
        if(s!=LIE_OK) {free(staging);return s;}
    }
    void *device=NULL;
    s=lie_cuda_memory_allocate(w->memory,w->cscale_bytes,&device,e);
    if(s!=LIE_OK) {free(staging);return s;}
    if(!device) {
        free(staging);
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp cscale allocator returned an empty device span");
    }
    w->cscale_arena=(lie_cuda_span){device,w->cscale_bytes};
    cudaError_t code=cudaMemcpy(device,staging,(size_t)w->cscale_bytes,cudaMemcpyHostToDevice);
    free(staging);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    w->cscale_mode=(uint32_t)mode;
    w->cscale_ready=1;
    if(!add_bytes(&w->loaded_bytes,w->cscale_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp loaded cscale byte accounting overflows");
    return LIE_OK;
}

static lie_status prepare_bf16_views(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    if(!file || (w->bf16_count && !w->bf16_views) || !w->bf16_count || w->bf16_ready)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp BF16 cast preparation state");
    if(!w->bf16_bytes) {
        for(uint32_t i=0;i<w->bf16_count;++i)
            if(w->bf16_views[i].bytes)
                return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp BF16 view plan omits its cast arena bytes");
        w->bf16_ready=1;
        return LIE_OK;
    }
    uint64_t max_source=0;
    for(uint32_t i=0;i<w->bf16_count;++i) {
        if(!w->bf16_views[i].bytes)continue;
        const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,w->bf16_views[i].tensor_index);
        if(!info || info->data_bytes>SIZE_MAX)
            return fail(e,LIE_INVALID,"Qwen4Exp BF16 cast source disappeared from its GGUF");
        if(info->data_bytes>max_source)max_source=info->data_bytes;
    }
    if(!max_source || max_source>SIZE_MAX || w->bf16_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp BF16 cast staging exceeds the host address space");
    uint16_t *staging=malloc((size_t)w->bf16_bytes);
    unsigned char *encoded=malloc((size_t)max_source);
    if(!staging || !encoded) {
        free(staging);free(encoded);
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded Qwen4Exp BF16 cast staging");
    }
    for(uint32_t i=0;i<w->bf16_count;++i) {
        bf16_view_entry *entry=&w->bf16_views[i];
        if(!entry->bytes)continue;
        const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,entry->tensor_index);
        lie_weight_encoding encoding;
        if(!info || !tensor_encoding(info->type,&encoding) ||
           entry->offset>w->bf16_bytes || entry->bytes>w->bf16_bytes-entry->offset ||
           entry->offset%sizeof(uint16_t) || entry->bytes!=entry->elements*sizeof(uint16_t)) {
            free(staging);free(encoded);
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp BF16 cast plan differs from its source catalogue");
        }
        lie_status s=lie_gguf_tensor_read(file,entry->tensor_index,0,encoded,
            (size_t)info->data_bytes,e);
        if(s!=LIE_OK) {free(staging);free(encoded);return s;}
        lie_weight_status decoded=lie_weight_decode_bf16_exact(encoding,encoded,
            (size_t)info->data_bytes,(size_t)entry->elements,
            staging+(size_t)(entry->offset/sizeof(uint16_t)),(size_t)entry->elements);
        if(decoded!=LIE_WEIGHT_OK) {
            free(staging);free(encoded);
            if(decoded==LIE_WEIGHT_INEXACT)
                return fail_tensor(e,LIE_UNSUPPORTED,info,
                    "Lossy model weight conversion to BF16 is prohibited");
            if(decoded==LIE_WEIGHT_NONFINITE)
                return fail_tensor(e,LIE_INVALID,info,
                    "GDN/PLE convolution source contains a non-finite value");
            if(decoded==LIE_WEIGHT_BUFFER_SMALL)
                return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp BF16 cast output buffer is too small");
            return fail_tensor(e,LIE_UNSUPPORTED,info,
                "GDN/PLE convolution source cannot be cast to BF16");
        }
    }
    free(encoded);
    void *device=NULL;
    lie_status s=lie_cuda_memory_allocate(w->memory,w->bf16_bytes,&device,e);
    if(s!=LIE_OK) {free(staging);return s;}
    if(!device) {
        free(staging);
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp BF16 cast allocator returned an empty device span");
    }
    w->bf16_arena=(lie_cuda_span){device,w->bf16_bytes};
    cudaError_t code=cudaMemcpy(device,staging,(size_t)w->bf16_bytes,cudaMemcpyHostToDevice);
    free(staging);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    w->bf16_ready=1;
    if(!add_bytes(&w->loaded_bytes,w->bf16_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp loaded BF16 cast byte accounting overflows");
    return LIE_OK;
}

#ifdef LIE_SPARK_HC_F16_SUBSET_DIAGNOSTIC
static lie_status hc_f16_subset_collect(const lie_qwen4exp_gguf *model,
    lie_hc_f16_subset *out,lie_error *e) {
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    const lie_qwen4exp_global *g=lie_qwen4exp_gguf_global(model);
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    if(!c||!g||!file||!c->trunk_layers||c->trunk_layers>LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Missing HC F16 subset catalogue");
    lie_hc_f16_subset pending={0};
    for(uint32_t i=0;i<=c->trunk_layers;++i) {
        const lie_qwen4exp_layer *l=i<c->trunk_layers?
            lie_qwen4exp_gguf_layer(model,i):NULL;
        if(i<c->trunk_layers&&!l)
            return fail(e,LIE_INVALID,"Missing HC F16 subset layer");
        const lie_qwen4exp_tensor *t[]={l?&l->attn_down:&g->hc_head_down,
            l?&l->ffn_down:NULL};
        for(uint32_t j=0;j<(l?2u:1u);++j) {
            const lie_gguf_tensor_info *v=t[j]->info;
            if(!v||t[j]->index>UINT32_MAX||
               lie_gguf_file_tensor_at(file,t[j]->index)!=v)
                return fail(e,LIE_INVALID,"HC F16 subset descriptor identity mismatch");
            /* Other original types/geometries retain the general consumer. */
            if(v->type!=LIE_GGUF_F16||v->rank!=2u||
               v->dimensions[0]!=10240u||v->dimensions[1]!=320u)continue;
            if(v->data_bytes!=LIE_HC_F16_SUBSET_BYTES)
                return fail(e,LIE_INVALID,"HC F16 subset source extent mismatch");
            for(uint32_t k=0;k<pending.count;++k)
                if(pending.entries[k].index==t[j]->index)
                    return fail(e,LIE_INVALID,"Duplicate HC F16 subset descriptor");
            if(pending.count>=LIE_HC_F16_SUBSET_LIMIT)
                return fail(e,LIE_RESOURCE_LIMIT,"HC F16 subset catalogue exceeds its bound");
            pending.entries[pending.count++]=(lie_hc_f16_subset_entry){
                .index=(uint32_t)t[j]->index,.bytes=v->data_bytes};
        }
    }
    *out=pending;return LIE_OK;
}
static lie_status hc_f16_subset_check(void *opaque,lie_error *e) {
    return lie_gguf_file_check(opaque,e);
}
static lie_status hc_f16_subset_read(void *opaque,uint32_t index,uint64_t offset,
    void *out,size_t bytes,lie_error *e) {
    return lie_gguf_tensor_read(opaque,index,offset,out,bytes,e);
}
static lie_status prepare_hc_f16_subset(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(w->model,0u);
    if(!layer||!layer->gate_experts.info||!layer->down_experts.info||
       layer->gate_experts.info->type!=LIE_GGUF_IQ2_XXS||
       layer->down_experts.info->type!=LIE_GGUF_Q2_K)return LIE_OK;
    lie_hc_f16_subset plan={0};
    lie_status s=hc_f16_subset_collect(w->model,&plan,e);if(s!=LIE_OK)return s;
    if(!plan.count)return LIE_OK;
    unsigned char *scratch=malloc(LIE_HC_F16_SUBSET_CHUNK);
    if(!scratch)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded HC F16 subset scratch");
    const lie_hc_f16_subset_ops ops={hc_f16_subset_check,hc_f16_subset_read};
    s=lie_hc_f16_subset_prepare(&w->hc_f16_subset,plan.entries,plan.count,
        scratch,LIE_HC_F16_SUBSET_CHUNK,&ops,
        (void *)lie_qwen4exp_gguf_file(w->model),e);
    free(scratch);
    if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<w->hc_f16_subset.count;++i)
        if(w->hc_f16_subset.entries[i].eligible)
            return lie_cuda_hc_f16_subset_prefill_prepare(e);
    return LIE_OK;
}
#endif

static lie_status prepare_hc_q8(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    if(!w->hc_q8.count)return LIE_OK;
    lie_status s=lie_cuda_memory_allocate(w->memory,w->hc_q8.bytes,&w->hc_q8_arena.data,e);
    if(s!=LIE_OK)return s;
    w->hc_q8_arena.bytes=w->hc_q8.bytes;
    w->resident_bytes+=w->hc_q8.bytes;w->loaded_bytes+=w->hc_q8.bytes;
    void *stream=lie_cuda_weight_source_stream(w->source);
    lie_cuda_span fault={(unsigned char *)w->hc_q8_arena.data+w->hc_q8.bytes-4u,4u};
    cudaError_t code=cudaMemsetAsync(fault.data,0,4u,(cudaStream_t)stream);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    for(uint32_t i=0;i<w->hc_q8.count&&s==LIE_OK;++i) {
        const hc_q8_entry *v=&w->hc_q8.entries[i];
        const lie_gguf_tensor_info *t=lie_gguf_file_tensor_at(file,v->index);
        lie_cuda_ds4_retype_q8_args a={.abi_version=LIE_CUDA_DS4_RETYPE_Q8_ABI,
            .struct_bytes=sizeof(a),.rows=(uint32_t)t->dimensions[1],.columns=(uint32_t)t->dimensions[0],
            .stream=stream,.f16=w->spans[v->index],.fault=fault,
            .q8={(unsigned char *)w->hc_q8_arena.data+v->offset,v->bytes}};
        s=lie_cuda_ds4_retype_q8_enqueue(&a,e);
    }
    uint32_t host_fault=0;
    if(s==LIE_OK) {
        code=cudaMemcpyAsync(&host_fault,fault.data,4u,cudaMemcpyDeviceToHost,(cudaStream_t)stream);
        if(code!=cudaSuccess)s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    }
    /* Startup only: drain even on partial submission before the stack fault
     * or any owner allocation can be released. Nothing waits in inference. */
    code=cudaStreamSynchronize((cudaStream_t)stream);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(s!=LIE_OK)return s;
    if(host_fault)return fail(e,LIE_BACKEND_FAILED,"HC Q8 source contains non-finite weights");
    w->hc_q8_ready=1u;return LIE_OK;
}
static lie_status prepare_packed_dense(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    if(!w->packed_dense_decode)return LIE_OK;
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    void *stream=lie_cuda_weight_source_stream(w->source);
    for(uint32_t i=0;i<w->resident_count;++i) {
        const uint32_t index=w->order[i];
        const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,index);
        if(!dense_pack_eligible(w->model,index,info))continue;
        lie_cuda_q8_0_pack_sizes layout;
        lie_status s=lie_cuda_q8_0_pack_plan((uint32_t)info->dimensions[1],
            (uint32_t)info->dimensions[0],&layout,e);
        if(s!=LIE_OK)return s;
        const uint64_t bytes=layout.code_bytes+layout.scale_bytes;
        void *device=NULL;
        s=lie_cuda_memory_allocate(w->memory,bytes,&device,e);
        if(s!=LIE_OK)return s;
        w->packed_dense[index]=(lie_cuda_span){device,bytes};
        w->packed_dense_bytes+=bytes;
        w->resident_bytes+=bytes;w->loaded_bytes+=bytes;
        lie_cuda_span codes={device,layout.code_bytes};
        lie_cuda_span scales={(uint8_t *)device+(size_t)layout.code_bytes,
            layout.scale_bytes};
        s=lie_cuda_q8_0_pack_enqueue(w->spans[index],
            (uint32_t)info->dimensions[1],(uint32_t)info->dimensions[0],
            codes,scales,stream,e);
        if(s!=LIE_OK)return s;
    }
    if(w->packed_dense_bytes!=w->packed_dense_reserved_bytes)
        return fail(e,LIE_BACKEND_FAILED,
            "Qwen4Exp packed dense storage differs from its admitted plan");
    return LIE_OK;
}

static lie_status prepare_packed_joint(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    if(!w->packed_joint_decode)return LIE_OK;
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    void *stream=lie_cuda_weight_source_stream(w->source);
    for(uint32_t i=0;i<w->projection_bundle_count;++i) {
        projection_bundle *b=&w->projection_bundles[i];
        const uint32_t bit=b->count==4u?1u:2u;
        if(!(w->packed_joint_decode&bit))continue;
        uint32_t columns=0u;uint64_t raw_bytes=0u;
        lie_cuda_q8_0_pack_sizes layout;
        lie_status s=projection_q8_prefix(file,b,&columns,&raw_bytes,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_q8_0_pack_plan(columns,2560u,&layout,e);
        if(s!=LIE_OK)return s;
        const uint64_t bytes=layout.code_bytes+layout.scale_bytes;
        void *device=NULL;
        s=lie_cuda_memory_allocate(w->memory,bytes,&device,e);
        if(s!=LIE_OK)return s;
        b->packed_joint=(lie_cuda_span){device,bytes};
        b->packed_joint_columns=columns;
        w->packed_joint_bytes+=bytes;
        w->resident_bytes+=bytes;w->loaded_bytes+=bytes;
        lie_cuda_span codes={device,layout.code_bytes};
        lie_cuda_span scales={(uint8_t *)device+(size_t)layout.code_bytes,
            layout.scale_bytes};
        s=lie_cuda_q8_0_pack_enqueue((lie_cuda_span){b->storage.data,raw_bytes},
            columns,2560u,codes,scales,stream,e);
        if(s!=LIE_OK)return s;
    }
    if(w->packed_joint_bytes!=w->packed_joint_reserved_bytes)
        return fail(e,LIE_BACKEND_FAILED,
            "Qwen4Exp packed joint storage differs from its admitted plan");
    return LIE_OK;
}

#ifdef LIE_SPARK_Q8_GDN_PREFILL
/* Use the historical Q8 operand-cache startup contract: capture a library
 * enqueue on the preparation stream, then destroy its graph definition.
 * Graph operations never instantiate or execute a dummy GEMM. */
static lie_status end_gdn_prefill_capture(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)lie_cuda_weight_source_stream(w->source);
    if(!w->gdn_prefill_capture.open)return LIE_OK;
    enum cudaStreamCaptureStatus state;
    cudaError_t code=cudaStreamIsCapturing(stream,&state);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(state==cudaStreamCaptureStatusNone) {
        w->gdn_prefill_capture.open=0u;
        return LIE_OK;
    }
    code=cudaStreamEndCapture(stream,&w->gdn_prefill_capture.graph);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    w->gdn_prefill_capture.open=0u;
    return LIE_OK;
}

static lie_status retire_gdn_prefill_capture(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    lie_status s=end_gdn_prefill_capture(w,e);
    if(s!=LIE_OK)return s;
    if(w->gdn_prefill_capture.graph) {
        const cudaError_t code=cudaGraphDestroy(w->gdn_prefill_capture.graph);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        w->gdn_prefill_capture.graph=NULL;
    }
    lie_cuda_span *staging=&w->gdn_prefill_capture.staging;
    if(staging->data) {
        s=lie_cuda_memory_retire(w->memory,(lie_cache_buffer){staging->data,staging->bytes},e);
        if(s!=LIE_OK)return s;
        *staging=(lie_cuda_span){0};
    }
    return LIE_OK;
}

static lie_status prepare_gdn_prefill_code(lie_cuda_qwen4exp_weights *w,
    lie_cuda_span operands,uint32_t n,uint32_t k,lie_error *e) {
    lie_cuda_span *staging=&w->gdn_prefill_capture.staging;
    const uint64_t input_bytes=(uint64_t)LIE_Q8_GDN_PREFILL_M*k*2u;
    const uint64_t output_bytes=(uint64_t)LIE_Q8_GDN_PREFILL_M*n*2u;
    const uint64_t bytes=input_bytes+output_bytes;
    lie_status s=lie_cuda_memory_allocate(w->memory,bytes,&staging->data,e);
    if(s!=LIE_OK)return s;
    if(!staging->data)return fail(e,LIE_BACKEND_FAILED,"Q8 GDN code capture staging is empty");
    staging->bytes=bytes;
    cudaStream_t stream=(cudaStream_t)lie_cuda_weight_source_stream(w->source);
    enum cudaStreamCaptureStatus state;
    cudaError_t code=cudaStreamIsCapturing(stream,&state);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(state!=cudaStreamCaptureStatusNone)
        return fail(e,LIE_RESOURCE_LIMIT,"Q8 GDN preparation found an existing stream capture");
    code=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    w->gdn_prefill_capture.open=1u;
    const lie_cuda_q8_0_mm_args a={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(a),
        .m=LIE_Q8_GDN_PREFILL_M,.n=n,.k=k,.input_stride=k,.mode=LIE_CUDA_QMM_PREFILL,.stream=stream,
        .x={staging->data,input_bytes},
        .output={(unsigned char *)staging->data+input_bytes,output_bytes}};
    const lie_cuda_span workspace={w->gdn_prefill_arena.data,LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES};
    s=lie_cuda_q8_gdn_prefill_enqueue(&a,w->dense_prefill_handle,operands,workspace,e);
    const lie_status ended=end_gdn_prefill_capture(w,s==LIE_OK?e:NULL);
    if(s!=LIE_OK)return s;
    if(ended!=LIE_OK)return ended;
    cudaGraph_t graph=w->gdn_prefill_capture.graph;
    if(!graph)return fail(e,LIE_BACKEND_FAILED,"Q8 GDN code capture returned no graph");
    cudaGraphNode_t nodes[64];
    size_t count=0;
    code=cudaGraphGetNodes(graph,NULL,&count);
    if(code!=cudaSuccess||!count||count>sizeof(nodes)/sizeof(*nodes))
        return fail(e,LIE_BACKEND_FAILED,"Invalid Q8 GDN code capture node count");
    const size_t expected=count;
    code=cudaGraphGetNodes(graph,nodes,&count);
    if(code!=cudaSuccess||count!=expected)
        return fail(e,LIE_BACKEND_FAILED,"Cannot collect Q8 GDN code capture nodes");
    for(size_t i=0;i<count;++i) {
        enum cudaGraphNodeType type;
        code=cudaGraphNodeGetType(nodes[i],&type);
        if(code!=cudaSuccess||type!=cudaGraphNodeTypeKernel)
            return fail(e,LIE_BACKEND_FAILED,"Expected a Q8 GDN kernel-only code capture");
    }
    return retire_gdn_prefill_capture(w,e);
}

static lie_status prepare_gdn_prefill(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    const uint64_t bytes=w->gdn_prefill_reserved_bytes;
    if(!bytes)return LIE_OK;
    lie_status s=lie_cuda_memory_allocate(w->memory,bytes,&w->gdn_prefill_arena.data,e);
    if(s!=LIE_OK)return s;
    if(!w->gdn_prefill_arena.data)return fail(e,LIE_BACKEND_FAILED,"Q8 GDN prefill allocation is empty");
    w->gdn_prefill_arena.bytes=bytes;
    w->resident_bytes+=bytes;
    w->loaded_bytes+=bytes;
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    void *stream=lie_cuda_weight_source_stream(w->source);
    uint64_t offset=LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES;
    lie_cuda_span first={0};
    for(uint32_t i=0;i<w->projection_bundle_count&&s==LIE_OK;++i) {
        projection_bundle *bundle=&w->projection_bundles[i];
        if(!gdn_prefill_bundle(file,bundle))continue;
        if(offset>bytes||LIE_Q8_GDN_PREFILL_OPERAND_BYTES>bytes-offset||
           bundle->storage.bytes<LIE_Q8_GDN_PREFILL_RAW_BYTES) {
            s=fail(e,LIE_BACKEND_FAILED,"Q8 GDN prefill bundle differs from its weight plan");
            break;
        }
        const lie_cuda_span raw={bundle->storage.data,LIE_Q8_GDN_PREFILL_RAW_BYTES};
        bundle->gdn_prefill_operands=(lie_cuda_span){
            (unsigned char *)w->gdn_prefill_arena.data+offset,LIE_Q8_GDN_PREFILL_OPERAND_BYTES};
        if(!first.data)first=bundle->gdn_prefill_operands;
        s=lie_cuda_q8_gdn_prefill_prepare(raw,bundle->gdn_prefill_operands,
            LIE_Q8_GDN_PREFILL_N,LIE_Q8_GDN_PREFILL_K,stream,e);
        offset+=LIE_Q8_GDN_PREFILL_OPERAND_BYTES;
    }
#ifdef LIE_SPARK_Q8_GDN_OUTPUT_PREFILL
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(w->model);
    const uint64_t output_bytes=lie_cuda_q8_gdn_operand_bytes(LIE_Q8_GDN_OUTPUT_N,LIE_Q8_GDN_OUTPUT_K);
    for(uint32_t layer=0;layer<config->trunk_layers&&s==LIE_OK;++layer) {
        const lie_qwen4exp_tensor *tensor=gdn_output_tensor(w->model,layer);
        if(!tensor)continue;
        if(offset>bytes||output_bytes>bytes-offset||w->gdn_output_count==LIE_QWEN4EXP_Q2_LAYERS) {
            s=fail(e,LIE_BACKEND_FAILED,"Q8 GDN output differs from the admitted weight plan");
            break;
        }
        lie_cuda_span operands={(unsigned char *)w->gdn_prefill_arena.data+offset,output_bytes};
        s=lie_cuda_q8_gdn_prefill_prepare(w->spans[tensor->index],operands,
            LIE_Q8_GDN_OUTPUT_N,LIE_Q8_GDN_OUTPUT_K,stream,e);
        w->gdn_output[w->gdn_output_count].tensor=(uint32_t)tensor->index;
        w->gdn_output[w->gdn_output_count++].operands=operands;
        offset+=output_bytes;
    }
#endif
    const cudaError_t drained=cudaStreamSynchronize((cudaStream_t)stream);
    if(s!=LIE_OK)return s;
    if(drained!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(drained));
    if(offset!=bytes)return fail(e,LIE_BACKEND_FAILED,"Q8 GDN prefill bytes differ from their admission");
    if(first.data)
        s=prepare_gdn_prefill_code(w,first,LIE_Q8_GDN_PREFILL_N,LIE_Q8_GDN_PREFILL_K,e);
#ifdef LIE_SPARK_Q8_GDN_OUTPUT_PREFILL
    if(s==LIE_OK&&w->gdn_output_count)
        s=prepare_gdn_prefill_code(w,w->gdn_output[0].operands,LIE_Q8_GDN_OUTPUT_N,LIE_Q8_GDN_OUTPUT_K,e);
#endif
    return s;
}

lie_status lie_cuda_qwen4exp_weights_gdn_prefill(lie_cuda_qwen4exp_weights *w,
    const lie_cuda_q8_0_mm_args *args,lie_error *e) {
    if(!w||!args||!w->gdn_prefill_arena.data||
       !lie_cuda_q8_gdn_prefill_shape(args->n,args->k)||
       args->weights.bytes!=lie_cuda_q8_gdn_raw_bytes(args->n,args->k))
        return LIE_UNSUPPORTED;
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Q8 GDN prefill belongs to another creator");
    if(!w->loaded||w->failed)return fail(e,LIE_BACKEND_FAILED,"Q8 GDN prefill weights are unavailable");
    if(w->gdn_prefill_stream&&w->gdn_prefill_stream!=args->stream)return LIE_UNSUPPORTED;
    lie_cuda_span operands={0};
    if(args->n==LIE_Q8_GDN_PREFILL_N) {
        for(uint32_t i=0;i<w->projection_bundle_count;++i) {
            const projection_bundle *bundle=&w->projection_bundles[i];
            if(bundle->storage.data==args->weights.data) {
                operands=bundle->gdn_prefill_operands;
                break;
            }
        }
    }
#ifdef LIE_SPARK_Q8_GDN_OUTPUT_PREFILL
    else for(uint32_t i=0;i<w->gdn_output_count;++i) {
        if(w->spans[w->gdn_output[i].tensor].data==args->weights.data) {
            operands=w->gdn_output[i].operands;
            break;
        }
    }
#endif
    if(!operands.data)return LIE_UNSUPPORTED;
    const lie_cuda_span workspace={w->gdn_prefill_arena.data,LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES};
    w->gdn_prefill_stream=args->stream;
    return lie_cuda_q8_gdn_prefill_enqueue(args,w->dense_prefill_handle,operands,workspace,e);
}
#endif

#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
static int shared_pair_source(const lie_qwen4exp_tensor *tensor) {
    const lie_gguf_tensor_info *info=tensor->info;
    return info&&info->rank==2u&&info->type==LIE_GGUF_Q8_0&&
        info->dimensions[0]==LIE_Q8_SHARED_PAIR_K&&info->dimensions[1]==LIE_Q8_SHARED_PAIR_N&&
        info->data_bytes==LIE_Q8_SHARED_PAIR_RAW_BYTES;
}

int lie_cuda_qwen4exp_weights_shared_pair_supported(const lie_qwen4exp_gguf *model) {
    const lie_qwen4exp_config *cfg=model?lie_qwen4exp_gguf_config(model):NULL;
    if(!cfg||cfg->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS||
       cfg->down_physical_width==cfg->expert_width)return 0;
    for(uint32_t i=0;i<cfg->trunk_layers;++i) {
        const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(model,i);
        if(!layer||!shared_pair_source(&layer->shared_gate)||!shared_pair_source(&layer->shared_up))
            return 0;
    }
    return 1;
}

static lie_cuda_span shared_pair_slice(lie_cuda_span arena,uint64_t offset,uint64_t bytes) {
    return (lie_cuda_span){(unsigned char *)arena.data+offset,bytes};
}

/* The existing GDN arena already owns the ordered cuBLAS loan. Capture and
 * discard a kernel-only graph to load the library code before the first
 * timed forward. The unused capture descriptors borrow GDN weight storage
 * as addresses only. There is deliberately no executable graph or launch. */
static lie_status shared_pair_prepare_code(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    const uint64_t scratch=LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES;
    const uint64_t operands=LIE_Q8_SHARED_PAIR_OPERAND_BYTES;
    const uint64_t input=LIE_Q8_SHARED_PAIR_INPUT_BYTES;
    const uint64_t logits=LIE_Q8_SHARED_PAIR_LOGIT_BYTES;
    const uint64_t activation=LIE_Q8_SHARED_PAIR_OUTPUT_BYTES;
    const lie_cuda_span arena=w->gdn_prefill_arena;
    if(arena.bytes<scratch+operands+input+logits+activation)
        return fail(e,LIE_INVALID,"Shared Q8 pair code capture does not fit the GDN arena");
    cudaStream_t stream=(cudaStream_t)lie_cuda_weight_source_stream(w->source);
    enum cudaStreamCaptureStatus state;
    cudaError_t code=cudaStreamIsCapturing(stream,&state);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(state!=cudaStreamCaptureStatusNone||w->gdn_prefill_capture.open||w->gdn_prefill_capture.graph)
        return fail(e,LIE_INVALID,"Shared Q8 pair code capture requires an idle source stream");
    code=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    w->gdn_prefill_capture.open=1u;
    const lie_cuda_q8_shared_pair_args args={.handle=w->shared_pair_handle,.stream=stream,
        .workspace=shared_pair_slice(arena,0,scratch),
        .operands=shared_pair_slice(arena,scratch,operands),
        .input=shared_pair_slice(arena,scratch+operands,input),
        .logits=shared_pair_slice(arena,scratch+operands+input,logits),
        .activation=shared_pair_slice(arena,scratch+operands+input+logits,activation)};
    lie_status s=lie_cuda_q8_shared_pair_enqueue(&args,e);
    const lie_status ended=end_gdn_prefill_capture(w,s==LIE_OK?e:NULL);
    if(s!=LIE_OK)return s;
    if(ended!=LIE_OK)return ended;
    cudaGraph_t graph=w->gdn_prefill_capture.graph;
    cudaGraphNode_t nodes[16];
    size_t count=0;
    if(!graph||cudaGraphGetNodes(graph,NULL,&count)!=cudaSuccess||count<2||
       count>sizeof(nodes)/sizeof(*nodes)||cudaGraphGetNodes(graph,nodes,&count)!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"Invalid shared Q8 pair code capture");
    for(size_t i=0;i<count;++i) {
        enum cudaGraphNodeType type;
        if(cudaGraphNodeGetType(nodes[i],&type)!=cudaSuccess||type!=cudaGraphNodeTypeKernel)
            return fail(e,LIE_BACKEND_FAILED,"Shared Q8 pair code capture contains a non-kernel node");
    }
    return retire_gdn_prefill_capture(w,e);
}

lie_status lie_cuda_qwen4exp_weights_shared_pair_prepare(lie_cuda_qwen4exp_weights *w,
    uint64_t bytes,lie_error *e) {
    const uint64_t reserved=LIE_QWEN4EXP_Q2_LAYERS*LIE_Q8_SHARED_PAIR_OPERAND_BYTES;
    if(!owner(w)||!w->loaded||w->failed||w->shared_pair_handle||
       !w->gdn_prefill_arena.data||!lie_cuda_qwen4exp_weights_shared_pair_supported(w->model)||
       (bytes&&bytes!=reserved))
        return fail(e,LIE_INVALID,"Invalid shared Q8 pair admission");
    lie_status s=lie_cuda_q8_shared_pair_handle_create(&w->shared_pair_handle,e);
    if(s!=LIE_OK)return s;
    s=shared_pair_prepare_code(w,e);
    if(s!=LIE_OK||!bytes)return s;
    lie_error optional={0};
    s=lie_cuda_memory_allocate(w->memory,bytes,&w->shared_pair_cache.data,&optional);
    if(s==LIE_RESOURCE_LIMIT&&!w->shared_pair_cache.data)return LIE_OK;
    if(w->shared_pair_cache.data) {
        w->shared_pair_cache.bytes=bytes;
        w->resident_bytes+=bytes;
        w->loaded_bytes+=bytes;
    }
    if(s!=LIE_OK) {
        if(e)*e=optional;
        return s;
    }
    if(!w->shared_pair_cache.data)return fail(e,LIE_BACKEND_FAILED,"Shared Q8 pair allocation is empty");
    void *stream=lie_cuda_weight_source_stream(w->source);
    for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS&&s==LIE_OK;++i) {
        const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(w->model,i);
        const uint64_t stride=LIE_Q8_SHARED_PAIR_OPERAND_BYTES;
        s=lie_cuda_q8_shared_pair_prepare(w->spans[layer->shared_gate.index],
            w->spans[layer->shared_up.index],shared_pair_slice(w->shared_pair_cache,i*stride,stride),
            stream,e);
    }
    const cudaError_t drained=cudaStreamSynchronize((cudaStream_t)stream);
    if(s!=LIE_OK)return s;
    return drained==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(drained));
}

uint64_t lie_cuda_qwen4exp_weights_shared_pair_resident(const lie_cuda_qwen4exp_weights *w) {
    return owner(w)?w->shared_pair_cache.bytes:0u;
}

lie_status lie_cuda_qwen4exp_weights_shared_pair_reclaim(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    if(!owner(w))return fail(e,LIE_INVALID,"Missing shared Q8 pair weight owner");
    if(!w->shared_pair_cache.data)return LIE_OK;
    const uint64_t bytes=w->shared_pair_cache.bytes;
    lie_status s=lie_cuda_memory_retire(w->memory,
        (lie_cache_buffer){w->shared_pair_cache.data,bytes},e);
    if(s!=LIE_OK)return s;
    w->shared_pair_cache=(lie_cuda_span){0};
    w->resident_bytes-=bytes;
    w->loaded_bytes-=bytes;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_weights_shared_pair_enqueue(const lie_cuda_qwen4exp_moe_args *a,lie_error *e) {
    lie_cuda_qwen4exp_weights *w=a->shared_gate.owner;
    if(!lie_qwen4exp_moe_shared_pair(a)||!owner(w)||w!=a->shared_up.owner||
       !w->loaded||w->failed||!w->shared_pair_handle||
       a->stream!=lie_cuda_weight_source_stream(w->source)||
       (w->gdn_prefill_stream&&w->gdn_prefill_stream!=a->stream))
        return fail(e,LIE_INVALID,"Shared Q8 pair is outside its admitted owner or stream");
    const uint32_t i=a->shared_pair_layer-1u;
    const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(w->model,i);
    if(!layer||a->shared_gate.source!=&layer->shared_gate||a->shared_up.source!=&layer->shared_up||
       a->shared_gate.encoded.data!=w->spans[layer->shared_gate.index].data||
       a->shared_up.encoded.data!=w->spans[layer->shared_up.index].data)
        return fail(e,LIE_INVALID,"Shared Q8 pair requires the original resident layer tensors");

    const uint64_t bytes=LIE_Q8_SHARED_PAIR_OPERAND_BYTES;
    lie_cuda_span operands;
    if(w->shared_pair_cache.data)operands=shared_pair_slice(w->shared_pair_cache,i*bytes,bytes);
    else {
        /* Shared down has not run. Reuse its dead output for exactly the
         * same BF16 operands when residency is declined or reclaimed. */
        operands=a->shared_down_output;
        lie_status s=lie_cuda_q8_shared_pair_prepare(a->shared_gate.encoded,
            a->shared_up.encoded,operands,a->stream,e);
        if(s!=LIE_OK)return s;
    }
    w->gdn_prefill_stream=a->stream;
    const lie_cuda_q8_shared_pair_args args={.handle=w->shared_pair_handle,.stream=a->stream,
        .operands=operands,.input=a->x,.logits=a->shared_gate_logits,.activation=a->shared_activations,
        .workspace=shared_pair_slice(w->gdn_prefill_arena,0,LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES),
        .guard=a->status,.swiglu_limit=a->swiglu_limit};
    lie_status s=lie_cuda_q8_shared_pair_enqueue(&args,e);
    if(s==LIE_OK) {
        const uint32_t path=w->shared_pair_cache.data?
            LIE_Q4_PATH_SHARED_Q8_PREFILL_RESIDENT:LIE_Q4_PATH_SHARED_Q8_PREFILL_TRANSIENT;
        const uint32_t profile[]={LIE_CUDA_QMM_PREFILL,LIE_GGUF_Q8_0,LIE_Q8_SHARED_PAIR_M,
            2u*LIE_Q8_SHARED_PAIR_N,LIE_Q8_SHARED_PAIR_K,path,LIE_Q4_FP8_DISABLED,0u,0u,0u};
        lie_qwen4exp_profile_record(&w->profile,profile);
    }
    return s;
}
#endif

lie_status lie_cuda_qwen4exp_weights_load(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    if(!owner(w))return fail(e,w?LIE_WRONG_OWNER:LIE_INVALID,"Qwen4Exp CUDA weights belong to another creator");
    if(w->failed || w->loaded || !w->source)return fail(e,LIE_INVALID,"Qwen4Exp CUDA weights are failed, loaded or unbound");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    for(uint32_t i=0;i<w->resident_count;++i) {
        uint32_t index=w->order[i];const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,index);
        if(packed_source_kind(w,index)) {++w->loaded_count;continue;}
        projection_bundle *bundle=find_projection_bundle(w,index);
        if(bundle) {
            lie_status s=upload_projection_bundle_tensor(w,bundle,index,info,e);
            if(s!=LIE_OK) {w->failed=1;return s;}
            ++w->loaded_count;
            if(!add_bytes(&w->loaded_bytes,info->data_bytes)) {
                w->failed=1;return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp bundled upload accounting overflows");
            }
            continue;
        }
        lie_cuda_weight_tensor *loan=NULL;lie_cuda_span span={0};
        lie_status s=lie_cuda_weight_source_take(w->source,info->name,&loan,e);
        if(s!=LIE_OK) {w->failed=1;return s;}
        w->pending=loan;
        s=lie_cuda_weight_tensor_detach(&w->pending,&span,e);
        if(s!=LIE_OK) {w->failed=1;return s;}
        if(!span.data || span.bytes!=info->data_bytes) {
            w->failed=1;
            if(span.data)w->spans[index]=span;
            return fail(e,LIE_BACKEND_FAILED,"Uploaded Qwen4Exp tensor extent differs from the GGUF catalogue");
        }
        w->spans[index]=span;++w->loaded_count;
        if(!add_bytes(&w->loaded_bytes,span.bytes)) {w->failed=1;return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp uploaded byte accounting overflows");}
    }
    lie_status s=lie_gguf_file_check(file,e);if(s!=LIE_OK) {w->failed=1;return s;}
    if(w->loaded_bytes!=w->source_bytes-w->packed_source_bytes || w->loaded_count!=w->resident_count) {
        w->failed=1;return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp source upload does not match its admitted plan");
    }
    s=prepare_cscales(w,e);if(s!=LIE_OK) {w->failed=1;return s;}
    s=prepare_bf16_views(w,e);if(s!=LIE_OK) {w->failed=1;return s;}
    if(w->loaded_bytes!=w->resident_bytes) {
        w->failed=1;return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp resident upload does not match its admitted plan");
    }
    s=prepare_hc_q8(w,e);if(s!=LIE_OK) {w->failed=1;return s;}
    s=prepare_packed_dense(w,e);if(s!=LIE_OK) {w->failed=1;return s;}
    s=prepare_packed_joint(w,e);if(s!=LIE_OK) {w->failed=1;return s;}
#ifdef LIE_SPARK_Q8_GDN_PREFILL
    s=prepare_gdn_prefill(w,e);if(s!=LIE_OK) {w->failed=1;return s;}
#endif
#ifdef LIE_SPARK_F16_HC_COMPLETE
    s=lie_cuda_hc_complete_prepare(e);if(s!=LIE_OK) {w->failed=1;return s;}
    w->resident_bytes+=LIE_HC_GATE_BYTES;
    w->loaded_bytes+=LIE_HC_GATE_BYTES;
#endif
#ifdef LIE_SPARK_HC_F16_SUBSET_DIAGNOSTIC
    s=prepare_hc_f16_subset(w,e);if(s!=LIE_OK) {w->failed=1;return s;}
#endif
    w->loaded=1;
    if(w->packed_resident) {
        const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(w->model);
        for(uint32_t i=0;i<c->trunk_layers;++i) {
            lie_cuda_span packed={0};
            if(w->packed_resident&1u)
                s=lie_cuda_qwen4exp_weights_packed_gate_up_view(w,i,&packed,e);
            if(s==LIE_OK&&(w->packed_resident&2u))
                s=lie_cuda_qwen4exp_weights_packed_down_view(w,i,&packed,e);
            if(s!=LIE_OK) {w->failed=1;return s;}
        }
        if(w->packed_expert_bytes!=w->packed_reserved_bytes) {
            w->failed=1;return fail(e,LIE_BACKEND_FAILED,"Packed residency differs from its admitted plan");
        }
    }
    return LIE_OK;
}
lie_cuda_span lie_cuda_qwen4exp_weights_span(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t) {
    lie_cuda_qwen4exp_tensor_view view={0};
    return lie_cuda_qwen4exp_weights_view(w,t,&view,NULL)==LIE_OK?view.encoded:(lie_cuda_span){0};
}
#ifdef LIE_SPARK_HC_F16_SUBSET_DIAGNOSTIC
lie_status lie_cuda_qwen4exp_weights_hc_f16_subset(
    const lie_cuda_qwen4exp_tensor_view *v,uint32_t *out,lie_error *e) {
    if(!v||!out||!v->owner||!v->source)
        return fail(e,LIE_INVALID,"Missing HC F16 subset view identity");
    const lie_cuda_qwen4exp_weights *w=v->owner;
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"HC F16 subset belongs to another creator");
    if(!w->loaded||w->failed)
        return fail(e,LIE_INVALID,"HC F16 subset requires a completed model load");
    const lie_qwen4exp_tensor *t=v->source;
    const lie_gguf_tensor_info *info=t->info;
    if(t->index>=w->tensor_count||!info||
       lie_gguf_file_tensor_at(lie_qwen4exp_gguf_file(w->model),t->index)!=info||
       v->encoded.data!=w->spans[t->index].data||
       v->encoded.bytes!=info->data_bytes||v->encoded.bytes!=w->spans[t->index].bytes||
       !v->encoded.data||v->type!=info->type||v->rank!=info->rank||
       memcmp(v->dimensions,info->dimensions,sizeof(v->dimensions))||v->packed_only||
       v->hc_q8.data||v->hc_q8.bytes||v->hc_q8_phase_mask)
        return fail(e,LIE_INVALID,"HC F16 subset view differs from original resident source");
    *out=lie_hc_f16_subset_has(&w->hc_f16_subset,(uint32_t)t->index);
    return LIE_OK;
}
#endif

lie_status lie_cuda_qwen4exp_weights_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *out,lie_error *e) {
    if(!w || !t || !t->info || !out || t->index>=w->tensor_count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp CUDA tensor view request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp CUDA weights belong to another creator");
    if(!w->loaded||w->failed)return fail(e,LIE_INVALID,"Qwen4Exp CUDA tensor view requires a completed load");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,t->index);
    if(info!=t->info)return fail(e,LIE_INVALID,"Qwen4Exp tensor view belongs to another model catalogue");
    const lie_qwen4exp_global *global=lie_qwen4exp_gguf_global(w->model);
    if(t->index==global->ple_table.index)
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp PLE table is file-backed and has no resident CUDA span");
    lie_cuda_span encoded=w->spans[t->index];
    const uint32_t packed=packed_source_kind(w,(uint32_t)t->index);
    if(packed?(encoded.data||encoded.bytes):(!encoded.data || encoded.bytes!=info->data_bytes))
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp resident tensor span differs from its GGUF descriptor");
    lie_cuda_qwen4exp_tensor_view value={.encoded=encoded,.type=info->type,
        .rank=info->rank,.owner=(lie_cuda_qwen4exp_weights *)w,.source=t,
        .fp8_prefill_budget_bytes=w->fp8_prefill_budget_bytes,
        .profile=&((lie_cuda_qwen4exp_weights *)w)->profile,.packed_only=packed};
    if(w->packed_dense&&w->packed_dense[t->index].data) {
        lie_cuda_q8_0_pack_sizes layout;
        lie_status s=lie_cuda_q8_0_pack_plan((uint32_t)info->dimensions[1],
            (uint32_t)info->dimensions[0],&layout,e);
        if(s!=LIE_OK)return s;
        lie_cuda_span allocation=w->packed_dense[t->index];
        if(allocation.bytes!=layout.code_bytes+layout.scale_bytes)
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp packed Q8 view differs from admitted extent");
        value.packed_q8_codes=(lie_cuda_span){allocation.data,layout.code_bytes};
        value.packed_q8_scales=(lie_cuda_span){
            (uint8_t *)allocation.data+(size_t)layout.code_bytes,layout.scale_bytes};
    }
    for(uint32_t i=0;i<w->projection_bundle_count;++i) {
        const projection_bundle *b=&w->projection_bundles[i];
        if(!b->packed_joint.data||b->indices[0]!=t->index)continue;
        lie_cuda_q8_0_pack_sizes layout;
        lie_status s=lie_cuda_q8_0_pack_plan(b->packed_joint_columns,2560u,
            &layout,e);
        if(s!=LIE_OK||b->packed_joint.bytes!=layout.code_bytes+layout.scale_bytes)
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp packed joint view differs from admitted extent");
        value.packed_joint_q8_codes=(lie_cuda_span){b->packed_joint.data,
            layout.code_bytes};
        value.packed_joint_q8_scales=(lie_cuda_span){
            (uint8_t *)b->packed_joint.data+(size_t)layout.code_bytes,
            layout.scale_bytes};
        value.packed_joint_q8_columns=b->packed_joint_columns;
        break;
    }
    if(w->hc_q8_ready)for(uint32_t i=0;i<w->hc_q8.count;++i) {
        const hc_q8_entry *v=&w->hc_q8.entries[i];
        if(v->index!=t->index)continue;
        value.hc_q8=(lie_cuda_span){(unsigned char *)w->hc_q8_arena.data+v->offset,v->bytes};
        value.hc_q8_phase_mask=LIE_DS4_HC_Q8_PHASE_MASK;break;
    }
    memcpy(value.dimensions,info->dimensions,sizeof(value.dimensions));
    *out=value;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_norm_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *out,lie_error *e) {
    if(!w || !t || !t->info || !out || t->index>=w->tensor_count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp cscale view request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp cscale arena belongs to another creator");
    if(!w->loaded || !w->cscale_ready || !w->cscale_arena.data)
        return fail(e,LIE_INVALID,"Qwen4Exp cscale view requires completed norm preparation");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,t->index);
    if(info!=t->info)
        return fail(e,LIE_INVALID,"Qwen4Exp cscale view belongs to another model catalogue");
    cscale_entry *entry=find_cscale(w->cscales,w->cscale_count,(uint32_t)t->index);
    if(!entry)
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp tensor has no prepared TensorFold cscale gamma");
    if(entry->offset>w->cscale_arena.bytes || entry->bytes>w->cscale_arena.bytes-entry->offset ||
       entry->offset>SIZE_MAX || !entry->bytes || entry->bytes!=entry->elements*sizeof(float))
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp cscale view exceeds its retained gamma arena");
    lie_cuda_qwen4exp_tensor_view value={
        .encoded={(unsigned char *)w->cscale_arena.data+(size_t)entry->offset,entry->bytes},
        .type=LIE_GGUF_F32,.rank=entry->rank,
        .profile=&((lie_cuda_qwen4exp_weights *)w)->profile};
    memcpy(value.dimensions,info->dimensions,sizeof(value.dimensions));
    *out=value;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_bf16_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *out,lie_error *e) {
    if(!w || !t || !t->info || !out || t->index>=w->tensor_count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp BF16 cast view request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp BF16 cast arena belongs to another creator");
    if(!w->loaded || !w->bf16_ready)
        return fail(e,LIE_INVALID,"Qwen4Exp BF16 cast view requires completed weight preparation");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,t->index);
    if(info!=t->info)
        return fail(e,LIE_INVALID,"Qwen4Exp BF16 cast view belongs to another model catalogue");
    bf16_view_entry *entry=find_bf16_view(w->bf16_views,w->bf16_count,(uint32_t)t->index);
    if(!entry)
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp tensor has no prepared TensorFold BF16 cast view");
    if(info->type==LIE_GGUF_BF16) {
        if(entry->bytes)
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp native BF16 source unexpectedly has a derived view");
        return lie_cuda_qwen4exp_weights_view(w,t,out,e);
    }
    if(!w->bf16_arena.data || !entry->bytes)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp BF16 cast arena is missing its planned view");
    if(entry->offset>w->bf16_arena.bytes || entry->bytes>w->bf16_arena.bytes-entry->offset ||
       entry->offset>SIZE_MAX || !entry->bytes || entry->rank!=info->rank ||
       entry->bytes!=entry->elements*sizeof(uint16_t))
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp BF16 cast view exceeds its retained arena");
    lie_cuda_qwen4exp_tensor_view value={
        .encoded={(unsigned char *)w->bf16_arena.data+(size_t)entry->offset,entry->bytes},
        .type=LIE_GGUF_BF16,.rank=entry->rank,
        .profile=&((lie_cuda_qwen4exp_weights *)w)->profile};
    memcpy(value.dimensions,info->dimensions,sizeof(value.dimensions));
    *out=value;return LIE_OK;
}
static lie_status fp8_prefill_stage(lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_span source,uint32_t n,uint32_t k,
    fp8_prefill_entry *entry,void *stream,
    lie_cuda_qwen4exp_fp8_prefill_view *out,lie_error *e) {
    if(!w || !t || !t->info || !stream || !out || t->index>=w->tensor_count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp FP8 prefill weight request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp FP8 prefill weights belong to another creator");
    if(!w->loaded || w->failed)
        return fail(e,LIE_INVALID,"Qwen4Exp FP8 prefill staging requires loaded original weights");
    if(!w->fp8_prefill_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp FP8 prefill staging was not admitted");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,t->index);
    if(info!=t->info)return fail(e,LIE_INVALID,"Qwen4Exp FP8 prefill tensor belongs to another model");
    if(info->type!=LIE_GGUF_Q8_0 || info->rank!=2 ||
       !info->dimensions[0] || !info->dimensions[1] ||
       info->dimensions[0]>UINT32_MAX || info->dimensions[1]>UINT32_MAX ||
       info->dimensions[1]>UINT32_MAX-127u || info->dimensions[0]%64u)
        return fail(e,LIE_UNSUPPORTED,"FP8 prefill staging requires a K64-aligned Q8_0 matrix");
    if(!n||n>UINT32_MAX-127u||!k||k%64u||!source.data||
       source.bytes!=(uint64_t)n*(k/32u)*34u)
        return fail(e,LIE_UNSUPPORTED,"FP8 prefill projection has an invalid Q8 extent");
    if(entry->ready||entry->denied||entry->allocation.data) {
        if(entry->denied) {
            lie_qwen4exp_profile_increment(&w->profile.fp8_budget_denials);
            return fail(e,LIE_RESOURCE_LIMIT,
                "Qwen4Exp FP8 prefill sidecar was skipped at the admitted budget");
        }
        if(!entry->ready)return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp FP8 prefill sidecar is incomplete");
        if(entry->stream!=stream)
            return fail(e,LIE_INVALID,"Qwen4Exp FP8 prefill sidecar must stay on its staging stream");
        *out=(lie_cuda_qwen4exp_fp8_prefill_view){entry->fp8_weights,
            entry->group_scales,entry->n,entry->npad,entry->k};
        lie_qwen4exp_profile_increment(&w->profile.fp8_hits);
        return LIE_OK;
    }
    const uint32_t npad=(n+127u)&~127u;
    lie_cuda_q8_0_stage_fp8_args stage={.abi_version=1u,
        .struct_bytes=sizeof(stage),.n=n,.npad=npad,.k=k,.stream=stream,
        .q8_0=source};
    lie_cuda_q8_0_stage_fp8_sizes sizes;
    lie_status s=lie_cuda_q8_0_stage_fp8_plan(&stage,&sizes,e);if(s!=LIE_OK)return s;
    if(sizes.fp8_bytes>UINT64_MAX-sizes.group_scale_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp FP8 prefill sidecar size overflows");
    const uint64_t allocation_bytes=sizes.fp8_bytes+sizes.group_scale_bytes;
    if(w->fp8_prefill_bytes>w->fp8_prefill_budget_bytes ||
       w->resident_bytes>w->resident_budget_bytes ||
       w->packed_expert_bytes>w->resident_budget_bytes-w->resident_bytes ||
       w->fp8_prefill_bytes>w->resident_budget_bytes-w->resident_bytes-w->packed_expert_bytes ||
       allocation_bytes>w->fp8_prefill_budget_bytes-w->fp8_prefill_bytes ||
       allocation_bytes>w->resident_budget_bytes-w->resident_bytes-w->packed_expert_bytes-w->fp8_prefill_bytes) {
        entry->tensor_index=(uint32_t)t->index;entry->denied=1u;
        lie_qwen4exp_profile_increment(&w->profile.fp8_budget_denials);
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp FP8 prefill sidecar exceeds its admitted budget");
    }
    void *allocation=NULL;
    s=lie_cuda_memory_allocate(w->memory,allocation_bytes,&allocation,e);
    if(s!=LIE_OK)return s;
    if(!allocation)return fail(e,LIE_BACKEND_FAILED,
        "Qwen4Exp FP8 prefill allocator returned an empty sidecar");
    entry->tensor_index=(uint32_t)t->index;entry->n=n;entry->npad=npad;entry->k=k;
    entry->allocation=(lie_cuda_span){allocation,allocation_bytes};entry->stream=stream;
    entry->fp8_weights=(lie_cuda_span){allocation,sizes.fp8_bytes};
    entry->group_scales=(lie_cuda_span){(unsigned char*)allocation+sizes.fp8_bytes,
        sizes.group_scale_bytes};
    stage.fp8=entry->fp8_weights;stage.group_scale=entry->group_scales;
    s=lie_cuda_q8_0_stage_fp8_enqueue(&stage,e);
    if(s!=LIE_OK) {
        lie_qwen4exp_profile_increment(&w->profile.fp8_stage_failures);
        lie_status retired=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){allocation,allocation_bytes},e);
        if(retired==LIE_OK)*entry=(fp8_prefill_entry){0};
        else w->fp8_prefill_bytes+=allocation_bytes;
        return retired==LIE_OK?s:retired;
    }
    entry->ready=1u;w->fp8_prefill_bytes+=allocation_bytes;
    lie_qwen4exp_profile_increment(&w->profile.fp8_stages);
    *out=(lie_cuda_qwen4exp_fp8_prefill_view){entry->fp8_weights,
        entry->group_scales,n,npad,k};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_fp8_prefill_view(
    lie_cuda_qwen4exp_weights *w,const lie_qwen4exp_tensor *t,void *stream,
    lie_cuda_qwen4exp_fp8_prefill_view *out,lie_error *e) {
    if(!w||!t||!t->info||t->index>=w->tensor_count||
       t->info->dimensions[0]>UINT32_MAX||t->info->dimensions[1]>UINT32_MAX)
        return fail(e,LIE_INVALID,"Invalid original FP8 prefill source");
    return fp8_prefill_stage(w,t,w->spans[t->index],
        (uint32_t)t->info->dimensions[1],(uint32_t)t->info->dimensions[0],
        &w->fp8_prefill[t->index],stream,out,e);
}
lie_status lie_cuda_qwen4exp_weights_fp8_prefill_projection_view(
    const lie_cuda_qwen4exp_tensor_view *v,void *stream,
    lie_cuda_qwen4exp_fp8_prefill_view *out,lie_error *e) {
    lie_cuda_qwen4exp_weights *w=v?v->owner:NULL;
    const lie_qwen4exp_tensor *t=v?v->source:NULL;
    if(!w||!t||!t->info||!out||!stream||t->index>=w->tensor_count)
        return fail(e,LIE_INVALID,"Missing FP8 projection source owner");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"FP8 projection belongs to another creator");
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    if(t->info!=lie_gguf_file_tensor_at(file,t->index))
        return fail(e,LIE_INVALID,"Foreign FP8 projection source catalogue");
    if(v->type!=LIE_GGUF_Q8_0||v->rank!=2u||!v->dimensions[0]||
       v->dimensions[0]>UINT32_MAX||!v->dimensions[1]||v->dimensions[1]>UINT32_MAX||
       v->dimensions[0]!=t->info->dimensions[0])
        return fail(e,LIE_UNSUPPORTED,"Unsupported FP8 projection geometry");
    const uint32_t k=(uint32_t)v->dimensions[0],n=(uint32_t)v->dimensions[1];
    if(v->encoded.data==w->spans[t->index].data&&
       v->encoded.bytes==w->spans[t->index].bytes&&
       v->encoded.bytes==t->info->data_bytes&&n==t->info->dimensions[1])
        return lie_cuda_qwen4exp_weights_fp8_prefill_view(w,t,stream,out,e);
    for(uint32_t i=0;i<w->projection_bundle_count;++i) {
        const projection_bundle *b=&w->projection_bundles[i];
        if(!b->count||b->indices[0]!=t->index||v->encoded.data!=b->storage.data)continue;
        uint64_t bytes=0,columns=0;
        for(uint32_t j=0;j<b->count;++j) {
            const lie_gguf_tensor_info *child=lie_gguf_file_tensor_at(file,b->indices[j]);
            if(!child||child->type!=LIE_GGUF_Q8_0)break;
            if(child->rank!=2u||child->dimensions[0]!=k||b->offsets[j]!=bytes||
               child->data_bytes>UINT64_MAX-bytes||child->dimensions[1]>UINT64_MAX-columns)
                return fail(e,LIE_INVALID,"Invalid registered FP8 projection bundle");
            bytes+=child->data_bytes;columns+=child->dimensions[1];
        }
        if(columns==n&&bytes==v->encoded.bytes&&bytes<=b->storage.bytes)
            return fp8_prefill_stage(w,t,v->encoded,n,k,&w->fp8_projection[i],stream,out,e);
    }
    return fail(e,LIE_UNSUPPORTED,"FP8 projection is not an admitted original or joined view");
}
static lie_status packed_layer_plan(lie_cuda_qwen4exp_weights *w,uint32_t layer,
    lie_expert_pack_layout *pair,lie_expert_pack_layout *down,
    uint32_t *experts,uint64_t *pair_bytes,uint64_t *total,lie_error *e) {
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(w->model);
    const lie_qwen4exp_layer *l=c&&layer<c->trunk_layers?
        lie_qwen4exp_gguf_layer(w->model,layer):NULL;
    if(!l || layer>=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp packed expert layer");
    const lie_gguf_tensor_info *g=l->gate_experts.info,*u=l->up_experts.info,
        *d=l->down_experts.info;
    if(!g || !u || !d || g->type!=LIE_GGUF_IQ2_XXS ||
       u->type!=LIE_GGUF_IQ2_XXS || d->type!=LIE_GGUF_Q2_K ||
       g->rank!=3u || u->rank!=3u || d->rank!=3u ||
       g->dimensions[0]!=u->dimensions[0] ||
       g->dimensions[1]!=u->dimensions[1] ||
       g->dimensions[2]!=u->dimensions[2] ||
       g->dimensions[0]!=d->dimensions[1] ||
       g->dimensions[1]!=c->expert_width ||
       g->dimensions[2]!=c->experts || d->dimensions[2]!=c->experts ||
       d->dimensions[0]!=c->down_physical_width ||
       g->dimensions[0]>UINT32_MAX || d->dimensions[0]>UINT32_MAX ||
       g->dimensions[1]>UINT32_MAX || d->dimensions[1]>UINT32_MAX)
        return fail(e,LIE_INVALID,"Packed expert descriptors differ from the original Q2 catalogue");
    lie_status s=lie_expert_pack_plan(w->packed_gate_up_kind,
        (uint32_t)g->dimensions[1],(uint32_t)g->dimensions[0],
        (uint32_t)g->dimensions[0],pair,e);
    if(s!=LIE_OK)return s;
    s=lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,
        (uint32_t)d->dimensions[1],(uint32_t)d->dimensions[0],
        c->down_logical_width,down,e);
    if(s!=LIE_OK)return s;
    const uint64_t n=c->experts;
    if(!n || n>UINT32_MAX || pair->source_bytes>UINT64_MAX/n ||
       down->source_bytes>UINT64_MAX/n ||
       g->data_bytes!=pair->source_bytes*n ||
       u->data_bytes!=pair->source_bytes*n ||
       d->data_bytes!=down->source_bytes*n ||
       pair->packed_bytes>UINT64_MAX/n || down->packed_bytes>UINT64_MAX/n)
        return fail(e,LIE_INVALID,"Packed expert extent differs from original GGUF bytes");
    *pair_bytes=pair->packed_bytes*n;
    if(down->packed_bytes*n>UINT64_MAX-*pair_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Packed expert layer extent overflows");
    *total=*pair_bytes+down->packed_bytes*n;
    *experts=(uint32_t)n;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_packed_gate_up_view(
    lie_cuda_qwen4exp_weights *w,uint32_t layer,lie_cuda_span *out,lie_error *e) {
    if(!w||!out)return fail(e,LIE_INVALID,"Invalid packed gate/up view request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Packed gate/up belongs to another creator");
    if(!w->loaded||w->failed)return fail(e,LIE_INVALID,"Packed gate/up requires loaded original weights");
    lie_expert_pack_layout pair,down;uint32_t experts;
    uint64_t pair_bytes,total;
    lie_status s=packed_layer_plan(w,layer,&pair,&down,&experts,&pair_bytes,&total,e);
    if(s!=LIE_OK)return s;
    packed_expert_entry *full=&w->packed_experts[layer];
    if(full->allocation.data) {
        if(!full->ready)return fail(e,LIE_BACKEND_FAILED,"Packed expert sidecar is incomplete");
        *out=(lie_cuda_span){full->allocation.data,full->pair_bytes};return LIE_OK;
    }
    packed_gate_up_entry *entry=&w->packed_gate_up[layer];
    if(entry->allocation.data) {
        if(!entry->ready)return fail(e,LIE_BACKEND_FAILED,
            "Packed gate/up sidecar is incomplete; release it before retry");
        *out=entry->allocation;return LIE_OK;
    }
    if(w->resident_bytes>w->resident_budget_bytes ||
       w->fp8_prefill_budget_bytes>w->resident_budget_bytes-w->resident_bytes ||
       w->packed_expert_bytes>w->resident_budget_bytes-w->resident_bytes-w->fp8_prefill_budget_bytes ||
       pair_bytes>w->resident_budget_bytes-w->resident_bytes-w->fp8_prefill_budget_bytes-w->packed_expert_bytes ||
       pair_bytes>SIZE_MAX || pair.host_staging_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Packed gate/up exceeds admitted resident or staging budget");
    unsigned char *scratch=malloc((size_t)pair.host_staging_bytes);
    if(!scratch)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded gate/up staging");
    void *device=NULL;
    s=lie_cuda_memory_allocate(w->memory,pair_bytes,&device,e);
    if(s!=LIE_OK) {free(scratch);return s;}
    if(!device) {free(scratch);return fail(e,LIE_BACKEND_FAILED,
        "Packed gate/up allocator returned an empty sidecar");}
    entry->allocation=(lie_cuda_span){device,pair_bytes};
    w->packed_expert_bytes+=pair_bytes;
    const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(w->model,layer);
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    for(uint32_t expert=0;expert<experts;++expert) {
        unsigned char *src0=scratch,*src1=src0+(size_t)pair.source_bytes;
        unsigned char *packed=src1+(size_t)pair.source_bytes;
        s=lie_gguf_tensor_read(file,l->gate_experts.index,
            (uint64_t)expert*pair.source_bytes,src0,(size_t)pair.source_bytes,e);
        if(s!=LIE_OK)break;
        s=lie_gguf_tensor_read(file,l->up_experts.index,
            (uint64_t)expert*pair.source_bytes,src1,(size_t)pair.source_bytes,e);
        if(s!=LIE_OK)break;
        s=lie_expert_pack(&pair,src0,src1,packed,(size_t)pair.packed_bytes,e);
        if(s!=LIE_OK)break;
        cudaError_t code=cudaMemcpy((unsigned char *)device+(uint64_t)expert*pair.packed_bytes,
            packed,(size_t)pair.packed_bytes,cudaMemcpyHostToDevice);
        if(code!=cudaSuccess){s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));break;}
    }
    free(scratch);
    if(s!=LIE_OK) {
        lie_status retired=lie_cuda_qwen4exp_weights_packed_gate_up_release(w,layer,e);
        return retired==LIE_OK?s:retired;
    }
    entry->ready=1u;*out=entry->allocation;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_packed_gate_up_release(
    lie_cuda_qwen4exp_weights *w,uint32_t layer,lie_error *e) {
    if(!w||layer>=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Invalid packed gate/up release request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Packed gate/up belongs to another creator");
    packed_gate_up_entry *entry=&w->packed_gate_up[layer];
    if(!entry->allocation.data)return LIE_OK;
    lie_status s=lie_cuda_memory_retire(w->memory,
        (lie_cache_buffer){entry->allocation.data,entry->allocation.bytes},e);
    if(s!=LIE_OK)return s;
    w->packed_expert_bytes-=entry->allocation.bytes;
    *entry=(packed_gate_up_entry){0};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_packed_down_view(
    lie_cuda_qwen4exp_weights *w,uint32_t layer,lie_cuda_span *out,lie_error *e) {
    if(!w||!out)return fail(e,LIE_INVALID,"Invalid packed down view request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Packed down belongs to another creator");
    if(!w->loaded||w->failed)return fail(e,LIE_INVALID,"Packed down requires loaded original weights");
    lie_expert_pack_layout pair,down;uint32_t experts;
    uint64_t pair_bytes,total;
    lie_status s=packed_layer_plan(w,layer,&pair,&down,&experts,&pair_bytes,&total,e);
    if(s!=LIE_OK)return s;
    packed_expert_entry *full=&w->packed_experts[layer];
    if(full->allocation.data) {
        if(!full->ready)return fail(e,LIE_BACKEND_FAILED,"Packed expert sidecar is incomplete");
        *out=(lie_cuda_span){(unsigned char *)full->allocation.data+full->pair_bytes,
            full->allocation.bytes-full->pair_bytes};
        return LIE_OK;
    }
    packed_gate_up_entry *entry=&w->packed_down[layer];
    if(entry->allocation.data) {
        if(!entry->ready)return fail(e,LIE_BACKEND_FAILED,
            "Packed down sidecar is incomplete; release it before retry");
        *out=entry->allocation;return LIE_OK;
    }
    const uint64_t bytes=total-pair_bytes;
    if(w->resident_bytes>w->resident_budget_bytes ||
       w->fp8_prefill_budget_bytes>w->resident_budget_bytes-w->resident_bytes ||
       w->packed_expert_bytes>w->resident_budget_bytes-w->resident_bytes-w->fp8_prefill_budget_bytes ||
       bytes>w->resident_budget_bytes-w->resident_bytes-w->fp8_prefill_budget_bytes-w->packed_expert_bytes ||
       bytes>SIZE_MAX || down.host_staging_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Packed down exceeds admitted resident or staging budget");
    unsigned char *scratch=malloc((size_t)down.host_staging_bytes);
    if(!scratch)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded down staging");
    void *device=NULL;
    s=lie_cuda_memory_allocate(w->memory,bytes,&device,e);
    if(s!=LIE_OK){free(scratch);return s;}
    if(!device){free(scratch);return fail(e,LIE_BACKEND_FAILED,
        "Packed down allocator returned an empty sidecar");}
    entry->allocation=(lie_cuda_span){device,bytes};
    w->packed_expert_bytes+=bytes;
    const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(w->model,layer);
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
    for(uint32_t expert=0;expert<experts;++expert) {
        unsigned char *packed=scratch+(size_t)down.source_bytes;
        s=lie_gguf_tensor_read(file,l->down_experts.index,
            (uint64_t)expert*down.source_bytes,scratch,(size_t)down.source_bytes,e);
        if(s!=LIE_OK)break;
        s=lie_expert_pack(&down,scratch,NULL,packed,(size_t)down.packed_bytes,e);
        if(s!=LIE_OK)break;
        cudaError_t code=cudaMemcpy((unsigned char *)device+(uint64_t)expert*down.packed_bytes,
            packed,(size_t)down.packed_bytes,cudaMemcpyHostToDevice);
        if(code!=cudaSuccess){s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));break;}
    }
    free(scratch);
    if(s!=LIE_OK) {
        lie_status retired=lie_cuda_qwen4exp_weights_packed_down_release(w,layer,e);
        return retired==LIE_OK?s:retired;
    }
    entry->ready=1u;*out=entry->allocation;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_packed_down_release(
    lie_cuda_qwen4exp_weights *w,uint32_t layer,lie_error *e) {
    if(!w||layer>=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Invalid packed down release request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Packed down belongs to another creator");
    packed_gate_up_entry *entry=&w->packed_down[layer];
    if(!entry->allocation.data)return LIE_OK;
    lie_status s=lie_cuda_memory_retire(w->memory,
        (lie_cache_buffer){entry->allocation.data,entry->allocation.bytes},e);
    if(s!=LIE_OK)return s;
    w->packed_expert_bytes-=entry->allocation.bytes;
    *entry=(packed_gate_up_entry){0};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_packed_experts_view(
    lie_cuda_qwen4exp_weights *w,uint32_t layer,
    lie_cuda_qwen4exp_packed_experts_view *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid packed expert view request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Packed experts belong to another creator");
    if(!w->loaded || w->failed)
        return fail(e,LIE_INVALID,"Packed experts require loaded original weights");
    lie_expert_pack_layout pair,down;
    uint32_t experts;uint64_t pair_bytes,total;
    lie_status s=packed_layer_plan(w,layer,&pair,&down,&experts,&pair_bytes,&total,e);
    if(s!=LIE_OK)return s;
    packed_expert_entry *entry=&w->packed_experts[layer];
    if(entry->allocation.data) {
        if(!entry->ready)
            return fail(e,LIE_BACKEND_FAILED,"Packed expert sidecar is incomplete; release it before retry");
    } else {
        /* FP8 ceiling is reserved even when its sidecars have not been built. */
        if(w->resident_bytes>w->resident_budget_bytes ||
           w->fp8_prefill_budget_bytes>w->resident_budget_bytes-w->resident_bytes ||
           w->packed_expert_bytes>w->resident_budget_bytes-w->resident_bytes-w->fp8_prefill_budget_bytes ||
           total>w->resident_budget_bytes-w->resident_bytes-w->fp8_prefill_budget_bytes-w->packed_expert_bytes ||
           total>SIZE_MAX || pair.host_staging_bytes>SIZE_MAX ||
           down.host_staging_bytes>SIZE_MAX)
            return fail(e,LIE_RESOURCE_LIMIT,"Packed expert layer exceeds the admitted resident or host staging budget");
        const uint64_t scratch_bytes=pair.host_staging_bytes>down.host_staging_bytes?
            pair.host_staging_bytes:down.host_staging_bytes;
        unsigned char *scratch=malloc((size_t)scratch_bytes);
        if(!scratch)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded packed expert staging");
        void *device=NULL;
        s=lie_cuda_memory_allocate(w->memory,total,&device,e);
        if(s!=LIE_OK) {free(scratch);return s;}
        if(!device) {free(scratch);return fail(e,LIE_BACKEND_FAILED,
            "Packed expert allocator returned an empty sidecar");}
        entry->allocation=(lie_cuda_span){device,total};entry->gate_up=pair;
        entry->down=down;entry->pair_bytes=pair_bytes;entry->experts=experts;
        w->packed_expert_bytes+=total;
        const lie_qwen4exp_layer *l=lie_qwen4exp_gguf_layer(w->model,layer);
        const lie_gguf_file *file=lie_qwen4exp_gguf_file(w->model);
        for(uint32_t expert=0;expert<experts;++expert) {
            unsigned char *src0=scratch,*src1=src0+(size_t)pair.source_bytes;
            unsigned char *packed=src1+(size_t)pair.source_bytes;
            s=lie_gguf_tensor_read(file,l->gate_experts.index,
                (uint64_t)expert*pair.source_bytes,src0,(size_t)pair.source_bytes,e);
            if(s!=LIE_OK)break;
            s=lie_gguf_tensor_read(file,l->up_experts.index,
                (uint64_t)expert*pair.source_bytes,src1,(size_t)pair.source_bytes,e);
            if(s!=LIE_OK)break;
            s=lie_expert_pack(&pair,src0,src1,packed,(size_t)pair.packed_bytes,e);
            if(s!=LIE_OK)break;
            cudaError_t code=cudaMemcpy((unsigned char *)device+(uint64_t)expert*pair.packed_bytes,
                packed,(size_t)pair.packed_bytes,cudaMemcpyHostToDevice);
            if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));break;}
            packed=src0+(size_t)down.source_bytes;
            s=lie_gguf_tensor_read(file,l->down_experts.index,
                (uint64_t)expert*down.source_bytes,src0,(size_t)down.source_bytes,e);
            if(s!=LIE_OK)break;
            s=lie_expert_pack(&down,src0,NULL,packed,(size_t)down.packed_bytes,e);
            if(s!=LIE_OK)break;
            code=cudaMemcpy((unsigned char *)device+pair_bytes+(uint64_t)expert*down.packed_bytes,
                packed,(size_t)down.packed_bytes,cudaMemcpyHostToDevice);
            if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));break;}
        }
        free(scratch);
        if(s!=LIE_OK) {
            lie_status retired=lie_cuda_qwen4exp_weights_packed_experts_release(w,layer,e);
            return retired==LIE_OK?s:retired;
        }
        entry->ready=1u;
    }
    *out=(lie_cuda_qwen4exp_packed_experts_view){
        .gate_up={entry->allocation.data,entry->pair_bytes},
        .down={(unsigned char *)entry->allocation.data+entry->pair_bytes,
               entry->allocation.bytes-entry->pair_bytes},
        .gate_up_layout=entry->gate_up,.down_layout=entry->down,
        .experts=entry->experts,.layer=layer};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_packed_experts_release(
    lie_cuda_qwen4exp_weights *w,uint32_t layer,lie_error *e) {
    if(!w || layer>=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Invalid packed expert release request");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Packed experts belong to another creator");
    packed_expert_entry *entry=&w->packed_experts[layer];
    if(!entry->allocation.data)return LIE_OK;
    lie_status s=lie_cuda_memory_retire(w->memory,
        (lie_cache_buffer){entry->allocation.data,entry->allocation.bytes},e);
    if(s!=LIE_OK)return s;
    w->packed_expert_bytes-=entry->allocation.bytes;
    *entry=(packed_expert_entry){0};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_snapshot(const lie_cuda_qwen4exp_weights *w,
    lie_cuda_qwen4exp_weights_state *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid Qwen4Exp CUDA weight snapshot");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp CUDA weights belong to another creator");
    *out=(lie_cuda_qwen4exp_weights_state){.loaded=w->loaded,.failed=w->failed,
        .cscale_ready=w->cscale_ready,.cscale_mode=w->cscale_mode,
        .cscale_tensors=w->cscale_count,.bf16_tensors=w->bf16_count,
        .bf16_views_ready=w->bf16_ready,.cscale_bytes=w->cscale_bytes,
        .bf16_view_bytes=w->bf16_bytes,
        .loaded_tensors=w->loaded_count,.resident_tensors=w->resident_count,
        .resident_bytes=w->resident_bytes+w->fp8_prefill_bytes+w->packed_expert_bytes,
        .loaded_bytes=w->loaded_bytes+w->fp8_prefill_bytes+w->packed_expert_bytes,
        .ple_file_bytes=w->ple_file_bytes,
        .fp8_prefill_budget_bytes=w->fp8_prefill_budget_bytes,
        .fp8_prefill_bytes=w->fp8_prefill_bytes,
        .packed_expert_bytes=w->packed_expert_bytes,.packed_resident=w->packed_resident,
        .packed_dense_decode_bytes=w->packed_dense_bytes,
        .packed_joint_decode_bytes=w->packed_joint_bytes,
        .hc_q8_bytes=w->hc_q8_arena.bytes,.hc_q8_phase_mask=LIE_DS4_HC_Q8_PHASE_MASK};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_profile_snapshot(const lie_cuda_qwen4exp_weights *w,
    lie_qwen4exp_dispatch_profile *out,lie_error *e) {
    if(!w||!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp dispatch profile");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp dispatch profile belongs to another creator");
    *out=w->profile;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_profile_reset(lie_cuda_qwen4exp_weights *w,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing Qwen4Exp dispatch profile");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp dispatch profile belongs to another creator");
    if(w->profile.capturing)return fail(e,LIE_INVALID,"Cannot reset a capturing Qwen4Exp profile");
    memset(&w->profile,0,sizeof(w->profile));return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_profile_capture(lie_cuda_qwen4exp_weights *w,
    uint32_t capturing,lie_error *e) {
    if(!w||capturing>1u)return fail(e,LIE_INVALID,"Invalid Qwen4Exp profile capture scope");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp dispatch profile belongs to another creator");
    w->profile.capturing=capturing;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_close(lie_cuda_qwen4exp_weights **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp CUDA weight close handle");
    lie_cuda_qwen4exp_weights *w=*out;if(!w)return LIE_OK;
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"Qwen4Exp CUDA weights belong to another creator");
    /* Runtime/stream consumers must already be drained by the resource owner. */
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    if(w->native_f32_runtime)
        return fail(e,LIE_INVALID,"Qwen4Exp weights still have a native FP32 runtime loan");
    lie_status exact_retired=lie_native_f32_exact_close(&w->native_f32,&native_f32_ops,w,e);
    if(exact_retired!=LIE_OK)return exact_retired;
#endif
#ifdef LIE_SPARK_Q8_GDN_PREFILL
    lie_status capture_retired=retire_gdn_prefill_capture(w,e);
    if(capture_retired!=LIE_OK)return capture_retired;
#endif
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
    lie_status pair_closed=lie_cuda_q8_shared_pair_handle_close(&w->shared_pair_handle,e);
    if(pair_closed!=LIE_OK)return pair_closed;
    pair_closed=lie_cuda_qwen4exp_weights_shared_pair_reclaim(w,e);
    if(pair_closed!=LIE_OK)return pair_closed;
#endif
    if(w->dense_prefill_handle) {
        lie_status closed=lie_cuda_ds4_dense_handle_close(&w->dense_prefill_handle,e);
        if(closed!=LIE_OK)return closed;
    }
#ifdef LIE_SPARK_Q8_GDN_PREFILL
    if(w->gdn_prefill_arena.data) {
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){w->gdn_prefill_arena.data,w->gdn_prefill_arena.bytes},e);
        if(s!=LIE_OK)return s;
        w->gdn_prefill_arena=(lie_cuda_span){0};
    }
#endif
    if(w->pending) {
        lie_status s=lie_cuda_weight_tensor_retire(&w->pending,e);if(s!=LIE_OK)return s;
    }
    if(w->hc_q8_arena.data) {
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){w->hc_q8_arena.data,w->hc_q8_arena.bytes},e);
        if(s!=LIE_OK)return s;
        w->hc_q8_arena=(lie_cuda_span){0};w->hc_q8_ready=0;
    }
    if(w->packed_dense)for(uint32_t i=0;i<w->tensor_count;++i) {
        lie_cuda_span *span=&w->packed_dense[i];
        if(!span->data)continue;
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){span->data,span->bytes},e);
        if(s!=LIE_OK)return s;
        *span=(lie_cuda_span){0};
    }
    for(uint32_t i=0;i<w->resident_count;++i) {
        uint32_t index=w->order[i];lie_cuda_span *span=&w->spans[index];
        if(find_projection_bundle(w,index))continue;
        if(!span->data)continue;
        lie_status s=lie_cuda_memory_retire(w->memory,(lie_cache_buffer){span->data,span->bytes},e);
        if(s!=LIE_OK)return s;
        *span=(lie_cuda_span){0};
    }
    for(uint32_t i=0;i<w->projection_bundle_count;++i) {
        projection_bundle *b=&w->projection_bundles[i];
        if(b->packed_joint.data) {
            lie_status s=lie_cuda_memory_retire(w->memory,
                (lie_cache_buffer){b->packed_joint.data,b->packed_joint.bytes},e);
            if(s!=LIE_OK)return s;
            b->packed_joint=(lie_cuda_span){0};b->packed_joint_columns=0u;
        }
        if(!b->storage.data)continue;
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){b->storage.data,b->storage.bytes},e);
        if(s!=LIE_OK)return s;
        b->storage=(lie_cuda_span){0};
        for(uint32_t j=0;j<b->count;++j)w->spans[b->indices[j]]=(lie_cuda_span){0};
    }
    if(w->cscale_arena.data) {
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){w->cscale_arena.data,w->cscale_arena.bytes},e);
        if(s!=LIE_OK)return s;
        w->cscale_arena=(lie_cuda_span){0};
    }
    if(w->bf16_arena.data) {
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){w->bf16_arena.data,w->bf16_arena.bytes},e);
        if(s!=LIE_OK)return s;
        w->bf16_arena=(lie_cuda_span){0};
    }
    for(uint32_t i=0;i<w->tensor_count;++i) {
        fp8_prefill_entry *entry=&w->fp8_prefill[i];
        if(!entry->allocation.data)continue;
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){entry->allocation.data,entry->allocation.bytes},e);
        if(s!=LIE_OK)return s;
        *entry=(fp8_prefill_entry){0};
    }
    for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
        fp8_prefill_entry *entry=&w->fp8_projection[i];
        if(!entry->allocation.data)continue;
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){entry->allocation.data,entry->allocation.bytes},e);
        if(s!=LIE_OK)return s;
        *entry=(fp8_prefill_entry){0};
    }
    for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
        lie_status s=lie_cuda_qwen4exp_weights_packed_gate_up_release(w,i,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_weights_packed_down_release(w,i,e);
        if(s!=LIE_OK)return s;
    }
    for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
        lie_status s=lie_cuda_qwen4exp_weights_packed_experts_release(w,i,e);
        if(s!=LIE_OK)return s;
    }
    lie_status s=lie_cuda_weight_source_close(&w->source,e);if(s!=LIE_OK)return s;
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    free(w->native_f32_lookup);
#endif
    free(w->spans);free(w->order);free(w->cscales);free(w->bf16_views);free(w->fp8_prefill);free(w->packed_dense);free(w);*out=NULL;return LIE_OK;
}
