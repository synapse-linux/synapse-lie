/* SPDX-License-Identifier: MIT */
/* C17 owner for the complete original-weight Antirez Qwen4Exp AR window. */
#include "lie/cuda_qwen4exp_runtime.h"
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
#include "cuda_qwen4exp_weights_internal.h"
#endif
#include "lie/cuda_qwen4exp_graph_contract.h"
#include "lie/cuda_reduce.h"
#include "lie/cuda_graph_context.h"
#include "lie/cuda_completion.h"
#include "lie/cuda_sampling_streams.h"
#include "lie/cuda_grammar_mask.h"
#include "qwen4exp_descriptor_snapshot.h"
#include "qwen4exp_workspace_bind_internal.h"
#include "cuda_qsa_prefill_variants.h"
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
#include "cuda_native_f32_exact_internal.h"
#endif
#if LIE_SPARK_QSA_REFINE_PREFILL
#include "cuda_qsa_refine_arena.h"
#endif
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    lie_cuda_graph_capture prefix,suffix;
    uint32_t parity,cache_capacity,context_bucket,state_slot;
    const void *ple_host;
} qwen4exp_decode_graph;

struct lie_cuda_qwen4exp_runtime {
    pthread_t owner;
    int device;
    const lie_qwen4exp_gguf *model;
    lie_cuda_qwen4exp_weights *weights;
    lie_qwen4exp_ple_table *table;
    lie_io *io;
    lie_cuda_memory *memory;
    lie_cuda_qwen4exp_runtime_options options;
    lie_cuda_span packed_gate_up[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_span packed_down[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen_state *state;
    lie_cuda_qwen_state **states;
    uint32_t state_count,state_slots,active_slot;
    uint32_t qsa_refine_prefill;
    uint32_t qsa_native_prefill;
    lie_pending_rows *cohort_gdn_core;
    lie_cuda_gdn_cycle *cohort_gdn_cycle;
    lie_cuda_span cohort_gdn_arena;
    lie_cuda_qwen4exp_qsa_cohort_resources qsa_resources;
    lie_cuda_attn_multi_binding qsa_bindings[12];
    lie_cuda_attn_multi_storage_binding qsa_storage[12];
    lie_cuda_span cohort_gdn_convolution[16u*LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS];
    lie_cuda_span cohort_gdn_recurrent[16u*LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS];
    lie_cuda_qwen4exp_gdn_multi_binding cohort_gdn_bindings[36];
    lie_cuda_qwen4exp_ple_cohort_segment cohort_ple_segments[16];
    lie_cuda_qwen4exp_ple_cohort_args cohort_ple;
    lie_cuda_qwen4exp_ple_cohort_stage_ticket cohort_stage;
    lie_cuda_qwen_state *cohort_states[16];
    lie_cuda_qwen_state_ticket cohort_tickets[16];
    uint64_t cohort_stream_ids[16];
    uint32_t cohort_slots[16],cohort_count;
    uint32_t cohort_begun_count;
    int32_t cohort_kept[16];
    lie_pending_rows_ticket cohort_pending;
    lie_io_result cohort_io_result;
    lie_row_tables_segment qsa_segments[16];
    lie_row_pointer_loan qsa_loans[16u*12u*6u];
    lie_cuda_span qsa_positions[16];
    lie_cuda_span cohort_statuses[16];
    void *qsa_host_ints,*qsa_host_pointers,*qsa_host_capacities;
    void *cohort_ids_host,*cohort_prefix_ids_host;
    lie_cuda_span cohort_ids_device;
    lie_cuda_qwen4exp_graph_storage *storage;
    lie_cuda_qwen4exp_workspace *workspace;
    lie_cuda_qwen4exp_decoder_layer layers[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_recurrent_layer_args recurrent[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_attention_layer_args attention[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_ple_args ple;
    lie_cuda_qwen4exp_compute_args compute;
    lie_qwen4exp_descriptor_snapshot decode_descriptors;
    lie_qwen4exp_descriptor_snapshot cohort_decode_descriptors;
    lie_qwen4exp_workspace_bind_stage binding_stage[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_compute_args capture_compute;
    lie_cuda_qwen4exp_decoder_layer capture_layers[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_recurrent_layer_args capture_recurrent[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_attention_layer_args capture_attention[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_ple_args capture_ple;
    lie_cuda_graph_context *graph_context;
    lie_qwen4exp_graph_profile graphs;
    qwen4exp_decode_graph *decode_graphs,*active_graph;
    lie_cuda_qwen4exp_expert_launch expert_decode_launch;
    lie_cuda_row_reduce_device argmax_device;
    lie_cuda_reduce_sizes argmax_sizes;
    lie_cuda_span argmax_indices,argmax_scratch;
    void *stream;
    int64_t *argmax_host;
    lie_cuda_completion *sampling_completion;
    lie_cuda_sampling_streams *sampler;
    lie_cuda_grammar_mask *grammar_mask;
    lie_cuda_grammar_mask_options grammar_mask_options;
    uint32_t grammar_pending;
    lie_cuda_sampling_streams_ticket sampling_ticket;
    lie_draft_sampling sampling_profile;
    uint32_t *row_ids;
    size_t row_id_capacity,ple_scratch_bytes;
    uint32_t *cohort_row_scratch;
    size_t cohort_row_scratch_bytes;
    void *ple_scratch;
    void *cohort_stage_scratch;
    size_t cohort_stage_scratch_bytes;
    void *ple_outputs[LIE_QWEN4EXP_PLE_PIPELINE_SLOTS];
    lie_qwen4exp_ple_pipeline *ple_pipeline;
    lie_read_ahead_ticket ple_read;
    size_t ple_window_bytes;
    lie_cuda_qwen4exp_ple_stage_ticket ple_ticket;
    lie_io_result io_result;
    lie_cuda_qwen_state_ticket state_ticket;
    lie_cuda_qwen4exp_runtime_phase phase;
    lie_status pending_error,last_error;
    lie_error pending_diagnostic;
    uint32_t has_ple_ticket,preple_submitted,compute_done,committed,vocabulary,memory_pinned;
    uint32_t graph_cache_limit,graph_cache_slots,graph_disabled;
    uint32_t wants_logits,mode,closing,sampling_active,sampling_configured;
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    uint32_t native_f32_claimed;
#endif
    uint64_t workspace_bytes,generation;
};

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status cuda_fail(cudaError_t code,lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static lie_status cuda_ok(cudaError_t code,lie_error *e) {
    return code==cudaSuccess?LIE_OK:cuda_fail(code,e);
}
static int mul_u64(uint64_t a,uint64_t b,uint64_t *out) {
    if(a&&b>UINT64_MAX/a)return 0;
    *out=a*b;return 1;
}
static int round_up(size_t value,size_t alignment,size_t *out) {
    size_t mask=alignment-1u;
    if(value>SIZE_MAX-mask)return 0;
    *out=(value+mask)&~mask;return 1;
}
static int host_overlap(const void *a,size_t an,const void *b,size_t bn) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    if(!an||!bn)return 0;
    if(!x||!y||an>UINTPTR_MAX-x||bn>UINTPTR_MAX-y)return 1;
    return x<y+bn&&y<x+an;
}
static lie_status qsa_cohort_table_plan(const lie_qwen4exp_gguf *model,
    uint32_t slots,lie_row_tables_info *out,lie_error *e) {
    if(!model||!out||slots<2u||slots>16u)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA cohort table plan");
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(model);
    if(!profile||!profile->full_attention_layers||profile->full_attention_layers>12u)
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp model has unsupported QSA cohort table geometry");
    lie_row_pointer_loan loans[12u*6u]={{0}};
    lie_row_tables_segment segments[16]={{0}};
    for(uint32_t i=0;i<slots;++i)
        segments[i]=(lie_row_tables_segment){.first=i,.rows=1u,
            .pointers={loans,(uint64_t)profile->full_attention_layers*6u*sizeof(*loans)}};
    lie_row_tables_args args={.abi_version=LIE_ROW_TABLES_ABI,
        .struct_bytes=sizeof(args),.streams=slots,
        .layers=profile->full_attention_layers,.pointer_fields=6u,
        .pointer_alignment=16u,
        .segments={segments,(uint64_t)slots*sizeof(*segments)}};
    return lie_row_tables_layout(&args,out,e);
}
static lie_status qsa_cohort_resources_create(lie_cuda_qwen4exp_runtime *r,
    const lie_row_tables_info *layout,lie_error *e) {
    if(!r||!layout||r->state_slots<2u)return LIE_OK;
    const uint64_t capacities=(uint64_t)r->state_slots*sizeof(uint32_t);
    const uint64_t id_bytes=(uint64_t)r->state_slots*sizeof(int32_t);
    uint64_t pinned=layout->i32_bytes;
    if(layout->i64_bytes>UINT64_MAX-pinned||capacities>UINT64_MAX-pinned-layout->i64_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp QSA cohort host table size overflows");
    lie_status s=cuda_ok(cudaHostAlloc(&r->qsa_host_ints,
        (size_t)layout->i32_bytes,cudaHostAllocPortable),e);if(s!=LIE_OK)return s;
    s=cuda_ok(cudaHostAlloc(&r->qsa_host_pointers,
        (size_t)layout->i64_bytes,cudaHostAllocPortable),e);if(s!=LIE_OK)return s;
    s=cuda_ok(cudaHostAlloc(&r->qsa_host_capacities,
        (size_t)capacities,cudaHostAllocPortable),e);if(s!=LIE_OK)return s;
    s=cuda_ok(cudaHostAlloc(&r->cohort_ids_host,(size_t)id_bytes,
        cudaHostAllocPortable),e);if(s!=LIE_OK)return s;
    s=cuda_ok(cudaHostAlloc(&r->cohort_prefix_ids_host,(size_t)id_bytes,
        cudaHostAllocPortable),e);if(s!=LIE_OK)return s;
    void *device_ids=NULL;
    s=lie_cuda_memory_allocate(r->memory,(size_t)id_bytes,&device_ids,e);
    r->cohort_ids_device=(lie_cuda_span){device_ids,device_ids?id_bytes:0u};
    if(s!=LIE_OK)return s;
    void *device_ints=NULL,*device_pointers=NULL,*device_capacities=NULL;
    s=lie_cuda_memory_allocate(r->memory,(size_t)layout->i32_bytes,&device_ints,e);
    r->qsa_resources.device_ints=(lie_cuda_span){device_ints,device_ints?layout->i32_bytes:0u};
    if(s!=LIE_OK)return s;
    s=lie_cuda_memory_allocate(r->memory,(size_t)layout->i64_bytes,&device_pointers,e);
    r->qsa_resources.device_pointers=(lie_cuda_span){device_pointers,device_pointers?layout->i64_bytes:0u};
    if(s!=LIE_OK)return s;
    s=lie_cuda_memory_allocate(r->memory,(size_t)capacities,&device_capacities,e);
    r->qsa_resources.device_capacities=(lie_cuda_span){device_capacities,device_capacities?capacities:0u};
    if(s!=LIE_OK)return s;
    void *device_statuses=NULL;
    const uint64_t status_bytes=(uint64_t)r->state_slots*sizeof(uint32_t);
    s=lie_cuda_memory_allocate(r->memory,(size_t)status_bytes,&device_statuses,e);
    if(s!=LIE_OK)return s;
    for(uint32_t slot=0;slot<r->state_slots;++slot)
        r->cohort_statuses[slot]=(lie_cuda_span){
            (unsigned char *)device_statuses+(size_t)slot*sizeof(uint32_t),sizeof(uint32_t)};
    memset(&r->qsa_resources,0,sizeof(r->qsa_resources));
    r->qsa_resources.abi_version=LIE_CUDA_QWEN4EXP_QSA_COHORT_RESOURCES_ABI;
    r->qsa_resources.struct_bytes=sizeof(r->qsa_resources);
    r->qsa_resources.bindings=r->qsa_bindings;
    r->qsa_resources.binding_capacity=12u;
    r->qsa_resources.storage=r->qsa_storage;
    r->qsa_resources.storage_capacity=12u;
    r->qsa_resources.segments=r->qsa_segments;
    r->qsa_resources.segment_capacity=r->state_slots;
    r->qsa_resources.loans=r->qsa_loans;
    r->qsa_resources.loan_capacity=r->state_slots*12u*6u;
    r->qsa_resources.positions=r->qsa_positions;
    r->qsa_resources.position_capacity=r->state_slots;
    r->qsa_resources.capacities=r->qsa_host_capacities;
    r->qsa_resources.capacity_capacity=r->state_slots;
    r->qsa_resources.host_ints=(lie_row_tables_span){r->qsa_host_ints,layout->i32_bytes};
    r->qsa_resources.host_pointers=(lie_row_tables_span){r->qsa_host_pointers,layout->i64_bytes};
    r->qsa_resources.host_capacities=(lie_row_tables_span){r->qsa_host_capacities,capacities};
    r->qsa_resources.device_ints=(lie_cuda_span){device_ints,layout->i32_bytes};
    r->qsa_resources.device_pointers=(lie_cuda_span){device_pointers,layout->i64_bytes};
    r->qsa_resources.device_capacities=(lie_cuda_span){device_capacities,capacities};
    return LIE_OK;
}
static lie_status qsa_cohort_resources_close(lie_cuda_qwen4exp_runtime *r,
    lie_error *e) {
    if(!r)return LIE_OK;
    lie_cuda_span *device[]={&r->qsa_resources.device_ints,
        &r->qsa_resources.device_pointers,&r->qsa_resources.device_capacities,
        &r->cohort_ids_device};
    for(uint32_t i=0;i<sizeof(device)/sizeof(device[0]);++i)if(device[i]->data) {
        lie_status s=lie_cuda_memory_retire(r->memory,
            (lie_cache_buffer){device[i]->data,device[i]->bytes},e);
        if(s!=LIE_OK)return s;
        *device[i]=(lie_cuda_span){0};
    }
    if(r->cohort_statuses[0].data) {
        lie_status s=lie_cuda_memory_retire(r->memory,
            (lie_cache_buffer){r->cohort_statuses[0].data,
                (size_t)r->state_slots*sizeof(uint32_t)},e);
        if(s!=LIE_OK)return s;
        memset(r->cohort_statuses,0,sizeof(r->cohort_statuses));
    }
    void **host[]={&r->qsa_host_ints,&r->qsa_host_pointers,
        &r->qsa_host_capacities,&r->cohort_ids_host,
        &r->cohort_prefix_ids_host};
    for(uint32_t i=0;i<sizeof(host)/sizeof(host[0]);++i)if(*host[i]) {
        lie_status s=cuda_ok(cudaFreeHost(*host[i]),e);if(s!=LIE_OK)return s;
        *host[i]=NULL;
    }
    memset(&r->qsa_resources,0,sizeof(r->qsa_resources));
    return LIE_OK;
}
static lie_status graph_pair_clear(lie_cuda_qwen4exp_runtime *r,
    qwen4exp_decode_graph *g,lie_error *e) {
    if(!r||!g||!r->graph_context)
        return fail(e,LIE_INVALID,"Qwen4Exp decode graph owner is unavailable");
    lie_status s=lie_cuda_graph_capture_close(r->graph_context,&g->prefix,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_graph_capture_close(r->graph_context,&g->suffix,e);
    if(s!=LIE_OK)return s;
    memset(g,0,sizeof(*g));return LIE_OK;
}
static lie_status graph_cache_clear(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    if(!r||!r->decode_graphs||!r->graph_context)
        return fail(e,LIE_INVALID,"Qwen4Exp decode graph cache is unavailable");
    for(uint32_t i=0;i<r->graph_cache_slots*2u;++i) {
        lie_status s=graph_pair_clear(r,&r->decode_graphs[i],e);
        if(s!=LIE_OK)return s;
    }
    r->active_graph=NULL;return LIE_OK;
}
static lie_status workspace_require_budget(lie_cuda_qwen4exp_runtime *r,
    uint64_t bytes,lie_error *e) {
    if(bytes<=r->options.workspace_device_budget_bytes)return LIE_OK;
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
    const uint64_t pair=r->options.shared_pair_workspace_debit;
    const uint64_t shortage=bytes-r->options.workspace_device_budget_bytes;
    if(pair&&(shortage<=pair||shortage-pair<=r->options.native_f32_workspace_debit)) {
        /* The shared pair runs only on the ordinary prefill queue and is
         * never captured by a decode graph. The previous window is retired.
         * Reconstructing into dead MoE scratch keeps its arithmetic stable. */
        lie_status s=lie_cuda_qwen4exp_weights_shared_pair_reclaim(r->weights,e);
        if(s!=LIE_OK)return s;
        r->options.shared_pair_workspace_debit=0u;
        r->options.workspace_device_budget_bytes+=pair;
        s=lie_cuda_memory_empty(r->memory,e);if(s!=LIE_OK)return s;
        if(bytes<=r->options.workspace_device_budget_bytes)return LIE_OK;
    }
#endif
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    const uint64_t debit=r->options.native_f32_workspace_debit;
    if(r->native_f32_claimed&&bytes-r->options.workspace_device_budget_bytes<=debit) {
        /* No decoder work for the new window has been submitted. Previously
         * captured pointers must retire before the optional arena can leave. */
        if(r->graph_context) {
            lie_status s=graph_cache_clear(r,e);if(s!=LIE_OK)return s;
        }
        lie_status s=lie_cuda_qwen4exp_weights_native_f32_reclaim(r->weights,r,e);
        if(s!=LIE_OK)return s;
        r->native_f32_claimed=0u;
        r->options.native_f32_workspace_debit=0u;
        r->options.workspace_device_budget_bytes+=debit;
        /* Retiring a block returns it to the pool. Release free segments too
         * so the next, differently sized allocation gets physical headroom. */
        return lie_cuda_memory_empty(r->memory,e);
    }
#endif
    return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp workspace exceeds admitted device budget");
}

static lie_status workspace_ensure(lie_cuda_qwen4exp_runtime *r,
    const lie_cuda_qwen4exp_workspace_layout *layout,lie_error *e) {
    lie_status s=workspace_require_budget(r,layout->total_bytes,e);
    if(s!=LIE_OK)return s;
    if(r->workspace) {
        /* Insufficient capacity is an expected restart of this arena. Keep
         * its diagnostic out of the caller's error after successful growth. */
        lie_error fit_error={0};
        s=lie_cuda_qwen4exp_workspace_require_layout(r->workspace,layout,&fit_error);
        if(s!=LIE_BUFFER_SMALL) {
            if(s!=LIE_OK&&e) *e=fit_error;
            return s;
        }
        s=graph_cache_clear(r,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_workspace_close(&r->workspace,e);if(s!=LIE_OK)return s;
        r->workspace_bytes=0;
    }
    s=lie_cuda_qwen4exp_workspace_create(r->memory,layout,&r->workspace,e);
    if(s==LIE_OK)r->workspace_bytes=layout->total_bytes;
    return s;
}

static lie_status graph_for_window(lie_cuda_qwen4exp_runtime *r,
    uint32_t rows,uint32_t parity,uint32_t cache_capacity,uint32_t end,
    qwen4exp_decode_graph **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp graph window output");
    *out=NULL;
    if(r->graph_disabled)return LIE_OK;
    /* Spark's static graph cache targets autoregressive decode. Prefill remains
     * on the direct path so large row windows retain the PLE/compute overlap. */
    if(rows!=1u)return LIE_OK;
    if(!r->graph_context||!r->decode_graphs||parity>1u||
       !cache_capacity||end>r->options.context_capacity)
        return fail(e,LIE_INVALID,"Qwen4Exp decode graph has invalid state geometry");
    uint32_t slot=0,bucket=0;
    lie_status s=lie_cuda_qwen4exp_graph_cache_slot(r->graph_cache_limit,
        cache_capacity,&slot,e);if(s!=LIE_OK)return s;
    if(slot>=r->graph_cache_slots)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp decode graph cache slot exceeds its admission");
    s=lie_cuda_qwen4exp_graph_context_bucket(cache_capacity,end,&bucket,e);
    if(s!=LIE_OK)return s;
    qwen4exp_decode_graph *g=&r->decode_graphs[(size_t)parity*r->graph_cache_slots+slot];
    if((g->prefix.owner||g->suffix.owner)&&
       (g->state_slot!=r->active_slot||g->parity!=parity||g->cache_capacity!=cache_capacity||
        g->context_bucket!=bucket))
    {
        /* A clamped context bucket can change while cache capacity stays the
         * same (at a final non-step-aligned capacity). Retire its graph pair
         * before reusing this bounded key slot. */
        s=graph_pair_clear(r,g,e);if(s!=LIE_OK)return s;
        lie_qwen4exp_profile_increment(&r->graphs.window_invalidations);
    }
    g->state_slot=r->active_slot;
    g->parity=parity;g->cache_capacity=cache_capacity;g->context_bucket=bucket;
    *out=g;return LIE_OK;
}
static void stream_readout(lie_cuda_qwen4exp_hc_readout_args *a,void *stream) {
    a->stream=stream;
}
static void stream_ffn(lie_cuda_qwen4exp_ffn_args *a,void *stream) {
    stream_readout(&a->readout,stream);a->moe.stream=stream;
    a->grouped_writeback.stream=stream;
}
static void capture_bind(lie_cuda_qwen4exp_runtime *r,void *stream,
    uint32_t context_bucket) {
    r->capture_compute=r->compute;r->capture_ple=r->ple;
    memcpy(r->capture_layers,r->layers,sizeof(r->capture_layers));
    memcpy(r->capture_recurrent,r->recurrent,sizeof(r->capture_recurrent));
    memcpy(r->capture_attention,r->attention,sizeof(r->capture_attention));
    r->capture_compute.decoder.layers=r->capture_layers;
    r->capture_compute.decoder.ple=&r->capture_ple;
    r->capture_compute.embedding.stream=stream;
    r->capture_compute.head.mixer.stream=stream;
    r->capture_ple.ple.stream=stream;
    for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
        if(r->capture_layers[i].kind==LIE_QWEN4EXP_RECURRENT) {
            lie_cuda_qwen4exp_recurrent_layer_args *a=&r->capture_recurrent[i];
            stream_readout(&a->attention_readout,stream);
            a->recurrent.stream=stream;a->recurrent.gdn.stream=stream;
            a->attention_writeback.stream=stream;stream_ffn(&a->ffn,stream);
            r->capture_layers[i].operation.recurrent=a;
        } else {
            lie_cuda_qwen4exp_attention_layer_args *a=&r->capture_attention[i];
            lie_cuda_qwen4exp_attention_args *t=&a->attention;
            stream_readout(&a->attention_readout,stream);
            t->stream=stream;t->prep.stream=stream;t->index.stream=stream;
            t->selection.stream=stream;t->attention.stream=stream;
            t->gate.stream=stream;
            t->prep.context=context_bucket;t->index.context=context_bucket;
            t->selection.context=context_bucket;t->attention.context=context_bucket;
            a->attention_writeback.stream=stream;stream_ffn(&a->ffn,stream);
            r->capture_layers[i].operation.attention=a;
        }
    }
}
static lie_status graph_capture_disable(lie_cuda_qwen4exp_runtime *r,
    lie_error *e) {
    r->graph_disabled=1;
    lie_qwen4exp_profile_increment(&r->graphs.disabled);
    lie_error ignored={0};
    lie_status s=lie_cuda_graph_context_abort(r->graph_context,&ignored);
    if(s==LIE_OK)s=graph_cache_clear(r,&ignored);
    if(s!=LIE_OK) {
        if(e)*e=ignored;
        return s;
    }
    if(e)memset(e,0,sizeof(*e));
    return LIE_OK;
}
static lie_status graph_capture(lie_cuda_qwen4exp_runtime *r,
    qwen4exp_decode_graph *g,uint32_t suffix,lie_error *e) {
    lie_cuda_graph_capture *capture=suffix?&g->suffix:&g->prefix;
    void *capture_stream=NULL;
    lie_qwen4exp_profile_increment(&r->graphs.capture_attempts[suffix]);
    lie_status s=lie_cuda_graph_capture_begin_ordered(r->graph_context,capture,
        &capture_stream,e);
    if(s!=LIE_OK)return graph_capture_disable(r,e);
    capture_bind(r,capture_stream,g->context_bucket);
    s=lie_cuda_qwen4exp_weights_profile_capture(r->weights,1u,e);
    if(s==LIE_OK)s=suffix?lie_cuda_qwen4exp_compute_enqueue_from_ple(&r->capture_compute,e):
        lie_cuda_qwen4exp_compute_enqueue_before_ple(&r->capture_compute,e);
    lie_status reset=lie_cuda_qwen4exp_weights_profile_capture(r->weights,0u,NULL);
    if(s==LIE_OK)s=reset;
    if(s==LIE_OK)s=lie_cuda_graph_capture_end(r->graph_context,capture,e);
    if(s==LIE_OK)s=lie_cuda_graph_capture_finish(r->graph_context,capture,e);
    if(s==LIE_OK)lie_qwen4exp_profile_increment(&r->graphs.captures[suffix]);
    /* The direct enqueue that precedes this function is the actual first
     * execution. Capture records the same body without executing it again. */
    return s==LIE_OK?LIE_OK:graph_capture_disable(r,e);
}
static lie_status graph_launch(lie_cuda_qwen4exp_runtime *r,
    qwen4exp_decode_graph *g,uint32_t suffix,lie_error *e) {
    if(!r||!g)return fail(e,LIE_INVALID,"Missing Qwen4Exp decode graph replay");
    lie_cuda_graph_capture *capture=suffix?&g->suffix:&g->prefix;
    if(!capture->finished)
        return fail(e,LIE_INVALID,"Qwen4Exp decode graph replay has no completed capture");
    lie_status s=lie_cuda_graph_capture_launch(r->graph_context,capture,r->stream,e);
    if(s==LIE_OK)lie_qwen4exp_profile_increment(&r->graphs.replays[suffix]);
    return s;
}
static lie_status io_status(lie_io_status status,lie_error *e) {
    switch(status) {
        case LIE_IO_OK:return LIE_OK;
        case LIE_IO_WOULD_BLOCK:return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE I/O result is not ready");
        case LIE_IO_BUSY:return fail(e,LIE_INVALID,"Qwen4Exp PLE I/O ticket is already borrowed");
        case LIE_IO_CLOSED:return fail(e,LIE_INVALID,"Qwen4Exp PLE I/O queue is closed");
        case LIE_IO_WRONG_OWNER:return fail(e,LIE_WRONG_OWNER,"Qwen4Exp PLE I/O queue belongs to another thread");
        case LIE_IO_NOMEM:return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE I/O queue ran out of resources");
        case LIE_IO_FAILED:return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp PLE I/O queue failed");
        case LIE_IO_INVALID:return fail(e,LIE_INVALID,"Qwen4Exp PLE I/O ticket is invalid");
    }
    return fail(e,LIE_BACKEND_FAILED,"Unknown Qwen4Exp PLE I/O status");
}
static lie_status owner(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing Qwen4Exp runtime owner");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Qwen4Exp runtime belongs to another owner thread");
    if(r->device>=0) {
        int device=-1;lie_status s=cuda_ok(cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
        if(device!=r->device)
            return fail(e,LIE_WRONG_OWNER,"Qwen4Exp runtime belongs to another CUDA device");
    }
    return LIE_OK;
}
static lie_status storage_sizes(const lie_qwen4exp_config *c,
    const lie_cuda_qwen4exp_runtime_options *o,uint64_t *ids,
    uint64_t *host_bytes,lie_error *e) {
    if(!c||!o||!ids||!host_bytes||!o->context_capacity||
       o->context_capacity>c->context_length||!o->max_rows||
       o->max_rows>o->context_capacity||o->max_rows>65535u/11u||
       (o->kv_bits!=0u&&o->kv_bits!=4u&&o->kv_bits!=8u)||
       (o->qsa_tile_rows&& (o->qsa_tile_rows>256u||o->qsa_tile_rows>o->max_rows))||
       o->output_f32>1u||o->reserve_positions>16u||o->expert_decode_grouped>1u||o->shared_expert_fusion>3u||
       o->gdn_projection_fusion>3u||o->qsa_projection_fusion>3u||o->reserved||
       o->state_slots>16u||o->packed_gate_up_prefill>1u||o->packed_down_prefill>1u||
       o->packed_expert_decode>3u||
       o->ple_read_ahead>1u||o->ple_workers>64u||(o->ple_read_ahead&&!o->ple_workers)||
       !o->state_device_budget_bytes||!o->state_pinned_budget_bytes||
       !o->graph_device_budget_bytes||!o->graph_pinned_budget_bytes||
       !o->workspace_device_budget_bytes||!o->host_scratch_budget_bytes||
       !o->metadata_budget_bytes||o->gdn_launch.abi_version!=LIE_CUDA_GDN_ABI||
       o->gdn_launch.struct_bytes!=sizeof(o->gdn_launch)||!o->gdn_launch.sms||
       o->gdn_launch.device<0)
        return fail(e,LIE_INVALID,"Invalid Antirez Qwen4Exp runtime capacity, format, budget or CUDA launch options");
    if(!c->ple_heads||!c->ple_dimension||
       !mul_u64(o->max_rows,c->ple_heads,ids)||*ids>UINT32_MAX||
       !mul_u64(*ids,sizeof(uint32_t),host_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE row-ID capacity overflows");
    if(*ids>UINT64_MAX/sizeof(uint16_t)/c->ple_dimension)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE output capacity overflows");
    return LIE_OK;
}
static lie_status cancel_and_seal(lie_cuda_qwen4exp_runtime *r,
    lie_status original,lie_error *e) {
    lie_error original_diagnostic={0};if(e)original_diagnostic=*e;
    lie_status s=lie_cuda_qwen_state_cancel(r->state,r->state_ticket,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_state_seal(r->state,r->state_ticket,(lie_cuda_span){0},e);
    if(s!=LIE_OK)return s;
    r->pending_error=original;r->pending_diagnostic=original_diagnostic;
    r->phase=LIE_QWEN4EXP_RUNTIME_FORWARD;
    return LIE_OK;
}
static lie_status try_ple_submit(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    if(r->ple_pipeline) {
        uint32_t count=0,accepted=0;
        lie_status s=lie_cuda_qwen4exp_ple_rows_plan(r->model,r->state,r->state_ticket,
            r->row_ids,r->row_id_capacity,&count,e);
        size_t scratch=0;
        if(s==LIE_OK)s=lie_qwen4exp_ple_table_gather_layout(r->table,count,
            &r->ple_window_bytes,&scratch,e);
        if(s==LIE_OK)s=lie_qwen4exp_ple_pipeline_gather(r->ple_pipeline,r->row_ids,
            count,&r->ple_read,&accepted,e);
        if(s!=LIE_OK)return cancel_and_seal(r,s,e);
        r->has_ple_ticket=accepted;
        r->phase=accepted?LIE_QWEN4EXP_RUNTIME_PLE_IO:LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION;
        return LIE_OK;
    }
    lie_cuda_span host;
    lie_cuda_qwen4exp_graph_init_options options;
    lie_status s=lie_cuda_qwen4exp_graph_storage_options_get(r->storage,&options,e);
    if(s!=LIE_OK)return s;
    host=options.ple_words_host;
    uint32_t would_block=0;
    s=lie_cuda_qwen4exp_ple_stage_try_submit(r->model,r->state,r->state_ticket,
        r->table,r->io,r->row_ids,r->row_id_capacity,host.data,
        (size_t)host.bytes,r->ple_scratch,r->ple_scratch_bytes,NULL,NULL,
        &r->ple_ticket,&would_block,e);
    if(would_block) {
        r->phase=LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION;return LIE_OK;
    }
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    r->has_ple_ticket=1;r->phase=LIE_QWEN4EXP_RUNTIME_PLE_IO;
    return LIE_OK;
}

static lie_status cohort_try_ple_submit(lie_cuda_qwen4exp_runtime *r,
    lie_error *e) {
    lie_cuda_qwen4exp_graph_init_options graph={0};
    lie_status s=lie_cuda_qwen4exp_graph_storage_options_get(r->storage,&graph,e);
    if(s!=LIE_OK)return s;
    void *scratch=r->cohort_stage_scratch?r->cohort_stage_scratch:r->ple_scratch;
    const size_t scratch_bytes=r->cohort_stage_scratch?
        r->cohort_stage_scratch_bytes:r->ple_scratch_bytes;
    uint32_t would_block=0;
    s=lie_cuda_qwen4exp_ple_cohort_stage_try_submit(r->model,
        r->cohort_states,r->cohort_tickets,r->cohort_count,r->table,r->io,
        r->cohort_ids_host,(uint32_t)r->cohort_count,r->row_ids,
        (uint32_t)r->row_id_capacity,r->cohort_row_scratch,
        (uint32_t)r->row_id_capacity,graph.ple_words_host.data,
        (size_t)graph.ple_words_host.bytes,scratch,scratch_bytes,NULL,NULL,
        &r->cohort_stage,&would_block,e);
    if(would_block) {
        r->phase=LIE_QWEN4EXP_RUNTIME_COHORT_PLE_ADMISSION;
        return LIE_OK;
    }
    if(s!=LIE_OK)return s;
    r->phase=LIE_QWEN4EXP_RUNTIME_COHORT_PLE_IO;
    return LIE_OK;
}

static lie_status cohort_workspace_bind(lie_cuda_qwen4exp_runtime *r,
    lie_error *e) {
    lie_cuda_qwen4exp_workspace_layout layout={0};
    lie_status s=lie_cuda_qwen4exp_workspace_decoder_plan(&r->compute.decoder,
        &layout,e);
    if(s!=LIE_OK)return s;
    s=workspace_ensure(r,&layout,e);if(s!=LIE_OK)return s;
    return lie_qwen4exp_workspace_decoder_bind_staged(&r->compute.decoder,
        &r->compute.head.mixer,&r->cohort_ple.layer,r->workspace,&layout,r->binding_stage,
        LIE_QWEN4EXP_Q2_LAYERS,e);
}

static lie_status cohort_bind_and_submit(lie_cuda_qwen4exp_runtime *r,
    lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&r->compute,
        r->cohort_states,r->cohort_tickets,r->cohort_count,r->layers,
        LIE_QWEN4EXP_Q2_LAYERS,&r->cohort_ple,&r->cohort_stage,
        &r->cohort_io_result,r->cohort_ids_device,LIE_CUDA_QMM_DECODE,e);
    if(s!=LIE_OK)return s;
    /* State/stage binding preserves the admitted arena loans. Rebinding the
     * same nonempty descriptors would violate the workspace loan contract. */
    s=lie_cuda_qwen4exp_compute_enqueue_from_ple(&r->compute,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_compute_seal_cohort(&r->compute,r->cohort_states,
        r->cohort_tickets,r->cohort_count,r->cohort_gdn_cycle,
        r->cohort_pending,e);
    if(s==LIE_OK)r->phase=LIE_QWEN4EXP_RUNTIME_COHORT_FORWARD;
    return s;
}

/* Graph bootstrap clears operation descriptors on every window. Rebind the
 * runtime-owned immutable launch before weights/state/workspace, also for the
 * bootstrap plan. No CUDA query or registry lookup occurs in this hot path. */
static void bind_phase_policy(lie_cuda_qwen4exp_runtime *r,uint32_t mode,
    uint32_t refine_prefill) {
    const uint32_t qsa_variants=mode==LIE_CUDA_QMM_PREFILL?
        (r->qsa_native_prefill|(refine_prefill?LIE_CUDA_QWEN4EXP_QSA_REFINE:0u)):0u;
    for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
        lie_cuda_qwen4exp_decoder_layer *layer=&r->layers[i];
        lie_cuda_qwen4exp_ffn_args *ffn=layer->kind==LIE_QWEN4EXP_RECURRENT?
            &r->recurrent[i].ffn:&r->attention[i].ffn;
        if(r->options.expert_decode_grouped)ffn->moe.decode_launch=r->expert_decode_launch;
        ffn->moe.shared_pair_layer=r->options.shared_pair_enabled&&mode==LIE_CUDA_QMM_PREFILL?i+1u:0u;
        ffn->moe.shared_expert_fused=!!(r->options.shared_expert_fusion &
            (mode==LIE_CUDA_QMM_PREFILL?1u:2u));
        ffn->moe.packed_gate_up=(mode==LIE_CUDA_QMM_PREFILL?
            r->options.packed_gate_up_prefill:!!(r->options.packed_expert_decode&1u))?
            r->packed_gate_up[i]:(lie_cuda_span){0};
        ffn->moe.packed_gate_up_kind=ffn->moe.packed_gate_up.data?
            lie_cuda_qwen4exp_weights_gate_up_kind(r->weights):0u;
        ffn->moe.packed_down=(mode==LIE_CUDA_QMM_PREFILL?
            r->options.packed_down_prefill:!!(r->options.packed_expert_decode&2u))?
            r->packed_down[i]:(lie_cuda_span){0};
        if(layer->kind==LIE_QWEN4EXP_RECURRENT)
            r->recurrent[i].recurrent.projection_fused=!!(r->options.gdn_projection_fusion &
                (mode==LIE_CUDA_QMM_PREFILL?1u:2u));
        else {
            r->attention[i].attention.projection_fused=!!(r->options.qsa_projection_fusion &
                (mode==LIE_CUDA_QMM_PREFILL?1u:2u));
            r->attention[i].attention.qsa_prefill_variants=qsa_variants;
        }
    }
}

lie_status lie_cuda_qwen4exp_runtime_create(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen4exp_weights *weights,
    lie_qwen4exp_ple_table *table,lie_io *io,lie_cuda_memory *memory,
    const lie_cuda_qwen4exp_runtime_options *o,
    lie_cuda_qwen4exp_runtime **out,lie_error *e) {
    if(!model||!weights||!table||!io||!memory||!o||!out||*out||
       o->abi_version!=LIE_CUDA_QWEN4EXP_RUNTIME_ABI||
       o->struct_bytes!=sizeof(*o)||!lie_io_is_owner(io))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp runtime creation input or I/O owner");
    if(o->shared_pair_enabled>1u||
       o->shared_pair_workspace_debit>UINT64_MAX-o->workspace_device_budget_bytes||
       (o->shared_pair_workspace_debit&&!o->shared_pair_enabled))
        return fail(e,LIE_INVALID,"Qwen4Exp shared Q8 pair workspace debit is invalid");
#if !LIE_SPARK_Q8_SHARED_PAIR_PREFILL
    if(o->shared_pair_enabled)return fail(e,LIE_UNSUPPORTED,"Shared Q8 pair support is not linked");
#endif
    if(o->native_f32_workspace_debit>
       UINT64_MAX-o->workspace_device_budget_bytes-o->shared_pair_workspace_debit)
        return fail(e,LIE_INVALID,"Qwen4Exp native FP32 workspace debit overflows");
#if !LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    if(o->native_f32_workspace_debit)
        return fail(e,LIE_INVALID,"Qwen4Exp native FP32 workspace debit is unavailable");
#endif
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(model);
    uint64_t id_count=0,id_bytes=0,ple_host_bytes=0;
    lie_status s=storage_sizes(config,o,&id_count,&id_bytes,e);if(s!=LIE_OK)return s;
    uint32_t state_slots=o->state_slots?o->state_slots:1u;
    uint32_t graph_rows=o->max_rows>state_slots?o->max_rows:state_slots;
    if(graph_rows>o->max_rows) {
        if(!mul_u64(graph_rows,config->ple_heads,&id_count)||id_count>UINT32_MAX||
           !mul_u64(id_count,sizeof(uint32_t),&id_bytes))
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp joined PLE row-ID capacity overflows");
    }
    lie_row_tables_info qsa_table_sizes={0};uint64_t qsa_device_bytes=0,qsa_host_bytes=0;
    if(state_slots>1u) {
        s=qsa_cohort_table_plan(model,state_slots,&qsa_table_sizes,e);if(s!=LIE_OK)return s;
        const uint64_t capacities=(uint64_t)state_slots*sizeof(uint32_t);
        const uint64_t joined_id_bytes=(uint64_t)state_slots*sizeof(int32_t);
        const uint64_t status_bytes=(uint64_t)state_slots*sizeof(uint32_t);
        if(qsa_table_sizes.i64_bytes>UINT64_MAX-qsa_table_sizes.i32_bytes||
           capacities>UINT64_MAX-qsa_table_sizes.i32_bytes-qsa_table_sizes.i64_bytes||
           joined_id_bytes>UINT64_MAX-qsa_table_sizes.i32_bytes-
               qsa_table_sizes.i64_bytes-capacities||
           status_bytes>UINT64_MAX-qsa_table_sizes.i32_bytes-
               qsa_table_sizes.i64_bytes-capacities-joined_id_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp QSA cohort table size overflows");
        qsa_device_bytes=qsa_table_sizes.i32_bytes+qsa_table_sizes.i64_bytes+capacities+
            joined_id_bytes+status_bytes;
        qsa_host_bytes=qsa_device_bytes;
        /* One pinned ID plane is retained by the SSD gather stage while the
         * second supplies the earlier prefix's asynchronous H2D upload. */
        if(joined_id_bytes>UINT64_MAX-qsa_host_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp QSA cohort host table size overflows");
        qsa_host_bytes+=joined_id_bytes;
        if(qsa_device_bytes<qsa_table_sizes.i32_bytes||qsa_device_bytes>SIZE_MAX||
           qsa_host_bytes>o->host_scratch_budget_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp QSA cohort tables exceed runtime resource limits");
    }
    uint64_t state_pointer_bytes=(uint64_t)state_slots*sizeof(lie_cuda_qwen_state *);
    lie_pending_rows_options cohort_options={0};
    lie_cuda_gdn_cycle_sizes cohort_sizes={0};size_t cohort_core_bytes=0;
    if(state_slots>1u) {
        if(config->recurrent_layers!=LIE_CUDA_QWEN4EXP_GDN_COHORT_MAX_LAYERS)
            return fail(e,LIE_UNSUPPORTED,"Qwen4Exp shared GDN owner requires the 36-layer recurrent profile");
        cohort_options=(lie_pending_rows_options){
            /* One joined decode row per State must fit even when the caller
             * configures each serial State for max_rows=1. The shared graph,
             * QSA/head buffers and PLE row plan are admitted at graph_rows. */
            .max_streams=state_slots,.max_rows=graph_rows,
            .layers=config->recurrent_layers,
            .memory_budget_bytes=o->metadata_budget_bytes};
        s=lie_pending_rows_plan(&cohort_options,&cohort_core_bytes,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_gdn_cycle_plan(&cohort_options,16u,48u,&cohort_sizes,e);
        if(s!=LIE_OK)return s;
        if(cohort_sizes.pinned_bytes>=o->host_scratch_budget_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Shared GDN cohort owner exceeds runtime pinned scratch budget");
        const uint64_t device_reserved=cohort_sizes.device_bytes+qsa_device_bytes;
        if(device_reserved<cohort_sizes.device_bytes||
           device_reserved>=o->workspace_device_budget_bytes+o->native_f32_workspace_debit)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp GDN and QSA cohort owners exceed device workspace budget");
    }
    if(!mul_u64(id_count,config->ple_dimension,&ple_host_bytes)||
       !mul_u64(ple_host_bytes,sizeof(uint16_t),&ple_host_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE host extent overflows");
    if(ple_host_bytes>SIZE_MAX||id_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE host buffers exceed addressable memory");
    uint32_t graph_limit=0,graph_slots=0;
    s=lie_cuda_qwen4exp_graph_cache_plan(o->context_capacity,o->reserve_positions,
        &graph_limit,&graph_slots,e);if(s!=LIE_OK)return s;
    const uint64_t graph_entry_count=(uint64_t)graph_slots*2u;
    if(graph_entry_count>SIZE_MAX/sizeof(qwen4exp_decode_graph))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp decode graph key table overflows");
    const uint64_t graph_metadata=graph_entry_count*sizeof(qwen4exp_decode_graph)+
        lie_cuda_graph_context_storage();
    size_t ple_output=0,ple_scratch=0;
    s=lie_qwen4exp_ple_table_gather_layout(table,(uint32_t)id_count,
        &ple_output,&ple_scratch,e);if(s!=LIE_OK)return s;
    uint64_t sample_host_bytes=(!o->output_f32&&config->vocabulary>1u)?
        sizeof(int64_t):0u;
    lie_qwen4exp_ple_pipeline_sizes pipeline_sizes={0};
    const uint64_t cohort_row_scratch_bytes=state_slots>1u?id_bytes:0u;
    if(qsa_host_bytes>UINT64_MAX-cohort_sizes.pinned_bytes||
       cohort_row_scratch_bytes>UINT64_MAX-cohort_sizes.pinned_bytes-qsa_host_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp cohort pinned staging size overflows");
    const uint64_t cohort_host_bytes=cohort_sizes.pinned_bytes+qsa_host_bytes+
        cohort_row_scratch_bytes;
    if(cohort_host_bytes>=o->host_scratch_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp cohort owners exceed pinned host scratch budget");
    const uint64_t cohort_stage_scratch_bytes=
        state_slots>1u&&o->ple_read_ahead?(uint64_t)ple_scratch:0u;
    if(cohort_stage_scratch_bytes>o->host_scratch_budget_bytes-cohort_host_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp cohort PLE staging scratch exceeds pinned host admission");
    lie_qwen4exp_ple_pipeline_options pipeline_options={.max_count=(uint32_t)id_count,
        .workers=o->ple_workers,.host_budget_bytes=o->host_scratch_budget_bytes-
            cohort_host_bytes-cohort_stage_scratch_bytes};
    uint64_t ple_owned=ple_scratch,extra_pinned=0;
    if(o->ple_read_ahead) {
        s=lie_qwen4exp_ple_pipeline_plan(table,&pipeline_options,&pipeline_sizes,e);
        if(s!=LIE_OK)return s;
        ple_owned=pipeline_sizes.own_host_bytes+pipeline_sizes.worker_stack_bytes;
        extra_pinned=(uint64_t)ple_output*(LIE_QWEN4EXP_PLE_PIPELINE_SLOTS-1u);
    }
    if(ple_output>ple_host_bytes||sample_host_bytes>o->host_scratch_budget_bytes-cohort_host_bytes||
       cohort_stage_scratch_bytes>o->host_scratch_budget_bytes-cohort_host_bytes-sample_host_bytes||
       ple_owned>o->host_scratch_budget_bytes-cohort_host_bytes-sample_host_bytes-cohort_stage_scratch_bytes||
       ple_scratch>SIZE_MAX||id_bytes>SIZE_MAX-ple_scratch)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE and sampling staging exceed their admitted host budget");
    size_t metadata=sizeof(lie_cuda_qwen4exp_runtime);
    if(state_pointer_bytes>SIZE_MAX-metadata)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp request State pointer table overflows");
    metadata+=(size_t)state_pointer_bytes;
    if(graph_metadata>SIZE_MAX-metadata||
       id_bytes>SIZE_MAX-metadata-(size_t)graph_metadata||
       ple_owned>SIZE_MAX-metadata-(size_t)graph_metadata-(size_t)id_bytes||
       cohort_row_scratch_bytes>SIZE_MAX-metadata-(size_t)graph_metadata-(size_t)id_bytes-(size_t)ple_owned||
       cohort_stage_scratch_bytes>SIZE_MAX-metadata-(size_t)graph_metadata-(size_t)id_bytes-
           (size_t)ple_owned-(size_t)cohort_row_scratch_bytes||
       cohort_sizes.metadata_bytes>SIZE_MAX-metadata-(size_t)graph_metadata-(size_t)id_bytes-
           (size_t)ple_owned-(size_t)cohort_row_scratch_bytes-(size_t)cohort_stage_scratch_bytes||
       metadata+(size_t)graph_metadata+(size_t)id_bytes+(size_t)ple_owned+
           (size_t)cohort_row_scratch_bytes+(size_t)cohort_stage_scratch_bytes+
           (size_t)cohort_sizes.metadata_bytes>
           o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime metadata exceeds its budget");
    lie_cuda_qwen4exp_weights_state weight_state;
    s=lie_cuda_qwen4exp_weights_snapshot(weights,&weight_state,e);if(s!=LIE_OK)return s;
    if(!weight_state.loaded||weight_state.failed)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime requires fully loaded original weights");
    const uint32_t both_phases=(o->packed_gate_up_prefill?(o->packed_expert_decode&1u):0u)|
        (o->packed_down_prefill?(o->packed_expert_decode&2u):0u);
    if(weight_state.packed_resident&~both_phases)
        return fail(e,LIE_INVALID,"Packed-only residency requires packed consumers in both phases");

    lie_cuda_qwen_state_options state_options={
        .capacity=o->context_capacity,.max_rows=o->max_rows,.kv_bits=o->kv_bits,
        .device_budget_bytes=o->state_device_budget_bytes/state_slots,
        .pinned_budget_bytes=o->state_pinned_budget_bytes/state_slots};
    if(!state_options.device_budget_bytes||!state_options.pinned_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp per-slot State budgets are below their minimum unit");
    lie_cuda_qwen_state_sizes state_sizes;
    s=lie_cuda_qwen4exp_state_plan(model,&state_options,o->reserve_positions,
        &state_sizes,e);if(s!=LIE_OK)return s;
    uint32_t qsa_tile=o->qsa_tile_rows?o->qsa_tile_rows:
        (o->max_rows<256u?o->max_rows:256u);
    lie_cuda_qwen4exp_graph_storage_options graph_options={
        .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_ABI,
        .struct_bytes=sizeof(graph_options),.graph={
            .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI,
            .struct_bytes=sizeof(lie_cuda_qwen4exp_graph_init_options),
            .rows=graph_rows,.head_rows=state_slots>1u?state_slots:1u,.kv_bits=o->kv_bits,
            .qsa_tile_rows=qsa_tile,.output_f32=o->output_f32,
            .gdn_launch=o->gdn_launch},
        .device_budget_bytes=o->graph_device_budget_bytes,
        .pinned_budget_bytes=o->graph_pinned_budget_bytes};
    lie_cuda_qwen4exp_graph_storage_sizes graph_sizes;
    s=lie_cuda_qwen4exp_graph_storage_plan(model,&graph_options,&graph_sizes,e);
    if(s!=LIE_OK)return s;
    if(extra_pinned>o->graph_pinned_budget_bytes-graph_sizes.storage.pinned_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE futures exceed pinned host admission");
    if(graph_sizes.graph.ple_words_host_bytes<ple_host_bytes)
        return fail(e,LIE_INVALID,"Qwen4Exp graph PLE host plane is smaller than the table gather plan");

    lie_cuda_qwen4exp_runtime *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp runtime metadata");
    r->owner=pthread_self();r->device=-1;r->model=model;r->weights=weights;
    r->table=table;r->io=io;r->memory=memory;r->options=*o;
    if(state_slots>1u)r->options.host_scratch_budget_bytes-=cohort_host_bytes;
    r->state_slots=state_slots;
    r->vocabulary=config->vocabulary;r->row_id_capacity=(size_t)id_count;
    r->ple_scratch_bytes=o->ple_read_ahead?
        pipeline_sizes.scratch_bytes*LIE_QWEN4EXP_PLE_PIPELINE_SLOTS:ple_scratch;
    r->cohort_stage_scratch_bytes=(size_t)cohort_stage_scratch_bytes;
    r->cohort_row_scratch_bytes=(size_t)cohort_row_scratch_bytes;
    r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;
    r->graph_cache_limit=(uint32_t)graph_limit;r->graph_cache_slots=graph_slots;
    r->decode_graphs=calloc((size_t)graph_entry_count,sizeof(*r->decode_graphs));
    r->states=calloc(state_slots,sizeof(*r->states));
    if(!r->decode_graphs||!r->states) {
        free(r->states);
        free(r->decode_graphs);
        free(r);
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp graph keys or request State table");
    }
    *out=r;

#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
    if(o->shared_pair_enabled) {
        if(state_slots!=1u)return fail(e,LIE_INVALID,"Shared Q8 pair requires one runtime slot");
        const uint64_t actual=lie_cuda_qwen4exp_weights_shared_pair_resident(weights);
        if(actual&&actual!=o->shared_pair_workspace_debit)
            return fail(e,LIE_INVALID,"Shared Q8 pair cache differs from its weight admission");
        if(!actual) {
            r->options.workspace_device_budget_bytes+=r->options.shared_pair_workspace_debit;
            r->options.shared_pair_workspace_debit=0u;
        }
    }
#endif
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    s=lie_cuda_qwen4exp_weights_native_f32_claim(weights,r,o->native_f32_workspace_debit,
        &r->native_f32_claimed,e);
    if(s!=LIE_OK)return s;
    if(!r->native_f32_claimed) {
        r->options.workspace_device_budget_bytes+=r->options.native_f32_workspace_debit;
        r->options.native_f32_workspace_debit=0u;
    }
#endif
    if(state_slots>1u) {
        const uint64_t device_reserved=cohort_sizes.device_bytes+qsa_device_bytes;
        s=workspace_require_budget(r,device_reserved+1u,e);if(s!=LIE_OK)return s;
        r->options.workspace_device_budget_bytes-=device_reserved;
    }

    /* Build the pair before pinning the runtime queue. The weight owner
     * retains it across trials and retires it after every runtime closes. */
    if(o->packed_gate_up_prefill || (o->packed_expert_decode&1u)) {
        for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
            s=lie_cuda_qwen4exp_weights_packed_gate_up_view(weights,i,
                &r->packed_gate_up[i],e);
            if(s!=LIE_OK)return s;
        }
    }
    if(o->packed_down_prefill || (o->packed_expert_decode&2u)) {
        for(uint32_t i=0;i<LIE_QWEN4EXP_Q2_LAYERS;++i) {
            s=lie_cuda_qwen4exp_weights_packed_down_view(weights,i,
                &r->packed_down[i],e);
            if(s!=LIE_OK)return s;
        }
    }

    s=cuda_ok(cudaGetDevice(&r->device),e);if(s!=LIE_OK)return s;
    if(r->device!=o->gdn_launch.device)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime launch belongs to another CUDA device");
#if LIE_SPARK_QSA_REFINE_PREFILL
    /* This candidate is qualified separately for the original Q2 C1
     * prefill shape. Both decode descriptors and other model/slot
     * configurations keep the generic attention workspace. */
    if(state_slots==1u&&config->down_physical_width!=config->expert_width&&
       o->kv_bits==8u&&qsa_tile==256u&&o->context_capacity>=131328u&&
       o->context_capacity<=262144u) {
        s=lie_cuda_qsa_refine_prepare(&r->qsa_refine_prefill,e);
        if(s!=LIE_OK)return s;
    }
#endif
    if(o->expert_decode_grouped) {
        s=lie_cuda_qwen4exp_experts_prepare_shared(NULL,&r->expert_decode_launch,e);
        if(s!=LIE_OK)return s;
    }
    int sms=0,threads=0;
    s=cuda_ok(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,r->device),e);
    if(s!=LIE_OK)return s;
    s=cuda_ok(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,r->device),e);
    if(s!=LIE_OK)return s;
    if(sms<=0||threads<=0||(uint32_t)sms!=o->gdn_launch.sms)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp runtime reduction device attributes differ from its launch profile");
#if LIE_SPARK_QSA_NATIVE_SCORE || LIE_SPARK_QSA_NATIVE_SELECT
    if(state_slots==1u&&config->down_physical_width!=config->expert_width) {
        struct cudaDeviceProp prop={0};
        s=cuda_ok(cudaGetDeviceProperties(&prop,r->device),e);if(s!=LIE_OK)return s;
        r->qsa_native_prefill=lie_cuda_qsa_native_prefill_variants(prop.major,prop.minor,
            (unsigned)sms,state_slots,o->kv_bits,qsa_tile,o->context_capacity);
    }
#endif
    r->argmax_device=(lie_cuda_row_reduce_device){(uint32_t)sms,(uint32_t)threads};
    s=lie_cuda_memory_pin(memory,&r->stream,e);if(s!=LIE_OK)return s;
    r->memory_pinned=1;
    if(state_slots>1u) {
        s=qsa_cohort_resources_create(r,&qsa_table_sizes,e);if(s!=LIE_OK)return s;
    }
    if(state_slots>1u) {
        cohort_options.memory_budget_bytes=cohort_core_bytes;
        s=lie_pending_rows_create(&cohort_options,&r->cohort_gdn_core,e);
        if(s!=LIE_OK)return s;
        for(uint32_t slot=0;slot<state_slots;++slot) {
            s=lie_pending_rows_add(r->cohort_gdn_core,(uint64_t)slot+1u,e);
            if(s!=LIE_OK)return s;
        }
        void *arena=NULL;
        s=lie_cuda_memory_allocate(memory,cohort_sizes.device_bytes,&arena,e);
        r->cohort_gdn_arena=(lie_cuda_span){arena,arena?cohort_sizes.device_bytes:0u};
        if(s!=LIE_OK)return s;
        s=lie_cuda_gdn_cycle_create(r->cohort_gdn_core,16u,48u,
            r->cohort_gdn_arena,r->stream,cohort_sizes.metadata_bytes,
            cohort_sizes.pinned_bytes,&r->cohort_gdn_cycle,e);
        if(s!=LIE_OK)return s;
    }
    if(!o->output_f32&&r->vocabulary>1u) {
        s=lie_cuda_reduce_plan(LIE_CUDA_REDUCE_ARGMAX_BF16,1,r->vocabulary,
            &r->argmax_device,&r->argmax_sizes,e);if(s!=LIE_OK)return s;
        void *indices=NULL,*scratch=NULL;
        s=lie_cuda_memory_allocate(memory,r->argmax_sizes.indices_bytes,&indices,e);
        r->argmax_indices=(lie_cuda_span){indices,indices?r->argmax_sizes.indices_bytes:0};
        if(s!=LIE_OK)return s;
        if(!r->argmax_sizes.indices_bytes)
            return fail(e,LIE_INVALID,"Qwen4Exp GPU argmax plan omitted its index output");
        if(r->argmax_sizes.scratch_bytes) {
            s=lie_cuda_memory_allocate(memory,r->argmax_sizes.scratch_bytes,&scratch,e);
            r->argmax_scratch=(lie_cuda_span){scratch,scratch?r->argmax_sizes.scratch_bytes:0};
            if(s!=LIE_OK)return s;
        }
        s=cuda_ok(cudaHostAlloc((void **)&r->argmax_host,sizeof(*r->argmax_host),
            cudaHostAllocPortable),e);if(s!=LIE_OK)return s;
    }
    r->row_ids=malloc((size_t)id_bytes);
    if(!r->row_ids)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp runtime PLE row IDs");
    if(cohort_row_scratch_bytes) {
        r->cohort_row_scratch=malloc((size_t)cohort_row_scratch_bytes);
        if(!r->cohort_row_scratch)
            return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp cohort PLE row scratch");
    }
    size_t scratch_alloc=0;
    if(!round_up(ple_scratch,64u,&scratch_alloc))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE scratch alignment overflows");
    if(!o->ple_read_ahead) {
        r->ple_scratch=aligned_alloc(64u,scratch_alloc?scratch_alloc:64u);
        if(!r->ple_scratch)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp runtime PLE scratch");
    }
    if(cohort_stage_scratch_bytes) {
        size_t cohort_alloc=0;
        if(!round_up((size_t)cohort_stage_scratch_bytes,64u,&cohort_alloc))
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp cohort PLE scratch alignment overflows");
        r->cohort_stage_scratch=aligned_alloc(64u,cohort_alloc?cohort_alloc:64u);
        if(!r->cohort_stage_scratch)
            return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp cohort PLE stage scratch");
    }

    for(uint32_t slot=0;slot<state_slots;++slot) {
        s=lie_cuda_qwen4exp_state_create_shared(model,&state_options,
            o->reserve_positions,memory,&r->states[slot],e);
        if(r->states[slot])r->state_count=slot+1u;
        if(s!=LIE_OK)return s;
    }
    r->state=r->states[0];
    s=lie_cuda_qwen4exp_graph_storage_create(memory,model,&graph_options,
        &r->storage,e);if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_graph_init_options graph;
    s=lie_cuda_qwen4exp_graph_storage_options_get(r->storage,&graph,e);
    if(s!=LIE_OK)return s;
    if(graph.stream!=r->stream)
        return fail(e,LIE_INVALID,"Qwen4Exp reduction and model graph do not share the ordered CUDA queue");
    if(o->ple_read_ahead) {
        r->ple_outputs[0]=graph.ple_words_host.data;
        for(uint32_t i=1;i<LIE_QWEN4EXP_PLE_PIPELINE_SLOTS;++i) {
            s=cuda_ok(cudaHostAlloc(&r->ple_outputs[i],ple_output,cudaHostAllocPortable),e);
            if(s!=LIE_OK)return s;
        }
        s=lie_qwen4exp_ple_pipeline_create(table,io,r->ple_outputs,ple_output,
            &pipeline_options,&r->ple_pipeline,e);if(s!=LIE_OK)return s;
    }
    s=lie_cuda_qwen4exp_graph_init(model,weights,&graph,r->layers,r->recurrent,
        r->attention,&r->ple,&r->compute,e);if(s!=LIE_OK)return s;
    bind_phase_policy(r,LIE_CUDA_QMM_DECODE,0u);
    s=lie_cuda_qwen4exp_decoder_bind_weights(model,weights,r->layers,
        LIE_QWEN4EXP_Q2_LAYERS,&r->ple,e);if(s!=LIE_OK)return s;
    /* Preserve the validated, immutable decode bindings before any State or
     * workspace aliases are attached. DS4 keeps graph weight bindings across
     * token steps; LIE restores its own typed descriptors and still performs
     * per-window State, cache, workspace and graph-lifetime checks below. */
    lie_qwen4exp_descriptor_snapshot *saved=&r->decode_descriptors;
    lie_qwen4exp_descriptor_copy(saved->layers,saved->recurrent,saved->attention,
        &saved->ple,&saved->compute,r->layers,r->recurrent,r->attention,
        &r->ple,&r->compute);
    if(state_slots>1u) {
        const lie_cuda_qwen4exp_graph_init_options cohort_graph=
            lie_qwen4exp_cohort_graph_options(&graph,state_slots);
        s=lie_cuda_qwen4exp_graph_init(model,weights,&cohort_graph,r->layers,
            r->recurrent,r->attention,&r->ple,&r->compute,e);if(s!=LIE_OK)return s;
        bind_phase_policy(r,LIE_CUDA_QMM_DECODE,0u);
        s=lie_cuda_qwen4exp_decoder_bind_weights(model,weights,r->layers,
            LIE_QWEN4EXP_Q2_LAYERS,&r->ple,e);if(s!=LIE_OK)return s;
        saved=&r->cohort_decode_descriptors;
        lie_qwen4exp_descriptor_copy(saved->layers,saved->recurrent,saved->attention,
            &saved->ple,&saved->compute,r->layers,r->recurrent,r->attention,
            &r->ple,&r->compute);
    }
    s=lie_cuda_graph_context_create(memory,lie_cuda_graph_context_storage(),
        &r->graph_context,e);if(s!=LIE_OK)return s;
    return LIE_OK;
}

static lie_status begin(lie_cuda_qwen4exp_runtime *r,uint32_t slot,
    const int32_t *ids,uint32_t rows,uint32_t mode,uint32_t logits,
    const int32_t *next,uint32_t next_rows,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->closing||r->phase!=LIE_QWEN4EXP_RUNTIME_IDLE||slot>=r->state_count||!ids||!rows||rows>r->options.max_rows||
       mode>LIE_CUDA_QMM_PREFILL||logits>1u||(!logits&&mode!=LIE_CUDA_QMM_PREFILL))
        return fail(e,LIE_INVALID,"Qwen4Exp runtime cannot begin another window");
    r->active_slot=slot;r->state=r->states[slot];
    if((next_rows&&!next)||(!next_rows&&next)||next_rows>r->options.max_rows||
       (next_rows&&(mode!=LIE_CUDA_QMM_PREFILL||logits))||
       (next&&(uintptr_t)next%_Alignof(int32_t))||
       (next_rows&&(size_t)next_rows*sizeof(*next)>UINTPTR_MAX-(uintptr_t)next))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp next-chunk forecast");
    for(uint32_t i=0;i<next_rows;++i)
        if(next[i]<0||(uint32_t)next[i]>=r->vocabulary)
            return fail(e,LIE_INVALID,"Qwen4Exp next-chunk token is outside vocabulary");
    lie_cuda_qwen_state_status state;
    s=lie_cuda_qwen_state_snapshot(r->state,&state,e);if(s!=LIE_OK)return s;
    if(state.position>r->options.context_capacity||
       rows>r->options.context_capacity-state.position||
       next_rows>r->options.context_capacity-state.position-rows)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp window exceeds admitted model context");
    uint32_t cache_before=0;
    s=lie_cuda_qwen_state_cache_capacity(r->state,&cache_before,e);
    if(s!=LIE_OK)return s;
    if(state.position+rows>cache_before) {
        /* Cache growth may retire KV allocations captured by existing graphs.
         * Destroy those graph executables before shared allocator reuse. */
        s=graph_cache_clear(r,e);if(s!=LIE_OK)return s;
    }
    s=lie_cuda_qwen_state_cache_ensure(r->state,state.position+rows,e);
    if(s!=LIE_OK)return s;
    uint32_t cache_capacity=0;
    s=lie_cuda_qwen_state_cache_capacity(r->state,&cache_capacity,e);
    if(s!=LIE_OK)return s;
    r->active_graph=NULL;

    if(mode==LIE_CUDA_QMM_DECODE) {
        const lie_qwen4exp_descriptor_snapshot *saved=&r->decode_descriptors;
        lie_qwen4exp_descriptor_copy(r->layers,r->recurrent,r->attention,
            &r->ple,&r->compute,saved->layers,saved->recurrent,saved->attention,
            &saved->ple,&saved->compute);
    } else {
        lie_cuda_qwen4exp_graph_init_options graph;
        s=lie_cuda_qwen4exp_graph_storage_options_get(r->storage,&graph,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_graph_init(r->model,r->weights,&graph,r->layers,
            r->recurrent,r->attention,&r->ple,&r->compute,e);if(s!=LIE_OK)return s;
        bind_phase_policy(r,mode,r->qsa_refine_prefill);
        s=lie_cuda_qwen4exp_decoder_bind_weights(r->model,r->weights,r->layers,
            LIE_QWEN4EXP_Q2_LAYERS,&r->ple,e);if(s!=LIE_OK)return s;
    }
    /* Storage reserves a head row per admitted slot. A serial window only
     * publishes its last row; capacity must not become a row selection. */
    r->compute.head.mixer.rows=1u;
    s=lie_cuda_qwen_state_begin(r->state,ids,rows,&r->state_ticket,e);
    if(s!=LIE_OK)return s;
    r->generation=r->state_ticket.generation;r->pending_error=LIE_OK;
    memset(&r->pending_diagnostic,0,sizeof(r->pending_diagnostic));
    r->last_error=LIE_OK;r->committed=0;r->compute_done=0;r->preple_submitted=0;
    r->wants_logits=logits;r->mode=mode;
    s=lie_cuda_qwen4exp_compute_bind_state_mode(&r->compute,r->state,
        r->state_ticket,r->layers,LIE_QWEN4EXP_Q2_LAYERS,&r->ple,mode,e);
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);

    lie_cuda_qwen4exp_workspace_layout layout;
    s=lie_cuda_qwen4exp_workspace_decoder_plan(&r->compute.decoder,&layout,e);
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);
#if LIE_SPARK_QSA_REFINE_PREFILL
    if(r->qsa_refine_prefill&&layout.total_bytes>r->options.workspace_device_budget_bytes&&
       lie_cuda_qsa_refine_prefill_regime(mode,rows>=256u?256u:rows,
           state.position+rows-rows%256u,cache_capacity)) {
        bind_phase_policy(r,mode,0u);
        s=lie_cuda_qwen4exp_workspace_decoder_plan(&r->compute.decoder,&layout,e);
        if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    }
#endif
    s=workspace_ensure(r,&layout,e);if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    s=lie_qwen4exp_workspace_decoder_bind_staged(&r->compute.decoder,
        &r->compute.head.mixer,&r->ple,r->workspace,&layout,r->binding_stage,
        LIE_QWEN4EXP_Q2_LAYERS,e);
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    /* Workspace binding replaces the per-layer scratch spans after the first
     * state bind. Refresh aliases borrowed by the final head from the now-bound
     * last-layer FFN before submitting the prefix. The old submit path did this
     * bind after PLE I/O; split scheduling must preserve that alias refresh. */
    s=lie_cuda_qwen4exp_compute_bind_state_mode(&r->compute,r->state,
        r->state_ticket,r->layers,LIE_QWEN4EXP_Q2_LAYERS,&r->ple,mode,e);
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    s=logits&&mode==LIE_CUDA_QMM_DECODE?graph_for_window(r,rows,state.current,cache_capacity,
        state.position+rows,&r->active_graph,e):LIE_OK;
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    if(next_rows&&r->ple_pipeline) {
        uint32_t count=0,accepted=0;
        s=lie_cuda_qwen4exp_ple_rows_forecast(r->model,r->state,r->state_ticket,
            next,next_rows,r->row_ids,r->row_id_capacity,&count,e);
        if(s==LIE_OK)s=lie_qwen4exp_ple_pipeline_prefetch(r->ple_pipeline,
            r->row_ids,count,&accepted,e);
        if(s!=LIE_OK)return cancel_and_seal(r,s,e);
        /* Optional future pressure never suppresses the mandatory current
         * gather. Both calls copy their keys before reusing row_ids. */
    }
    r->phase=LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION;
    s=try_ple_submit(r,e);if(s!=LIE_OK)return s;
    if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION||
       r->phase==LIE_QWEN4EXP_RUNTIME_PLE_IO) {
        if(r->active_graph&&r->active_graph->prefix.finished)
            s=graph_launch(r,r->active_graph,0,e);
        else {
            s=lie_cuda_qwen4exp_compute_enqueue_before_ple(&r->compute,e);
            if(s==LIE_OK) {
                r->preple_submitted=1;
                if(r->active_graph)
                    s=graph_capture(r,r->active_graph,0,e);
            }
        }
        if(s!=LIE_OK) {
            r->pending_error=s;
            if(e)r->pending_diagnostic=*e;
            if(r->has_ple_ticket)return LIE_OK;
            return cancel_and_seal(r,s,e);
        }
        r->preple_submitted=1;
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_begin(lie_cuda_qwen4exp_runtime *r,
    const int32_t *ids,uint32_t rows,lie_error *e) {
    return begin(r,0,ids,rows,rows==1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL,1u,NULL,0,e);
}

lie_status lie_cuda_qwen4exp_runtime_begin_no_logits(lie_cuda_qwen4exp_runtime *r,
    const int32_t *ids,uint32_t rows,lie_error *e) {
    return begin(r,0,ids,rows,LIE_CUDA_QMM_PREFILL,0u,NULL,0,e);
}

lie_status lie_cuda_qwen4exp_runtime_begin_window(lie_cuda_qwen4exp_runtime *r,
    const int32_t *ids,uint32_t rows,uint32_t mode,uint32_t logits,lie_error *e) {
    return begin(r,0,ids,rows,mode,logits,NULL,0,e);
}

lie_status lie_cuda_qwen4exp_runtime_begin_slot_window(
    lie_cuda_qwen4exp_runtime *r,uint32_t slot,const int32_t *ids,
    uint32_t rows,uint32_t mode,uint32_t logits,lie_error *e) {
    return begin(r,slot,ids,rows,mode,logits,NULL,0,e);
}

lie_status lie_cuda_qwen4exp_runtime_begin_slot_prefetched(
    lie_cuda_qwen4exp_runtime *r,uint32_t slot,const int32_t *ids,
    uint32_t rows,uint32_t logits,const int32_t *next,uint32_t next_rows,
    lie_error *e) {
    return begin(r,slot,ids,rows,LIE_CUDA_QMM_PREFILL,logits,next,next_rows,e);
}

static lie_status cohort_rollback_error(lie_cuda_qwen4exp_runtime *r,
    lie_status status,lie_error *e) {
    (void)e;
    r->last_error=status;r->phase=LIE_QWEN4EXP_RUNTIME_FAILED;
    return status;
}

static lie_status cohort_start_rollback(lie_cuda_qwen4exp_runtime *r,
    lie_status original,const lie_error *original_error,lie_error *e) {
    lie_error saved={0};if(original_error)saved=*original_error;
    lie_error cleanup={0};
    if(r->cohort_pending.owner) {
        lie_status s=lie_cuda_gdn_cycle_abort(r->cohort_gdn_cycle,
            r->cohort_pending,&cleanup);
        if(s!=LIE_OK){if(e)*e=cleanup;return cohort_rollback_error(r,s,e);}
        r->cohort_pending=(lie_pending_rows_ticket){0};
    }
    for(uint32_t i=0;i<r->cohort_begun_count;++i) {
        lie_cuda_qwen_state_status state={0};
        lie_status s=lie_cuda_qwen_state_snapshot(r->cohort_states[i],&state,&cleanup);
        if(s!=LIE_OK){if(e)*e=cleanup;return cohort_rollback_error(r,s,e);}
        if(state.phase==LIE_QWEN_STATE_ACTIVE) {
            s=lie_cuda_qwen_state_cancel(r->cohort_states[i],r->cohort_tickets[i],&cleanup);
            if(s==LIE_OK)s=lie_cuda_qwen_state_seal(r->cohort_states[i],
                r->cohort_tickets[i],(lie_cuda_span){0},&cleanup);
            if(s!=LIE_OK){if(e)*e=cleanup;return cohort_rollback_error(r,s,e);}
        }
    }
    lie_status s=cuda_ok(cudaStreamSynchronize(r->stream),&cleanup);
    if(s!=LIE_OK){if(e)*e=cleanup;return cohort_rollback_error(r,s,e);}
    if(r->cohort_stage.gather.io.owner) {
        s=lie_qwen4exp_ple_table_gather_release(r->io,
            r->cohort_stage.gather,&cleanup);
        if(s!=LIE_OK){if(e)*e=cleanup;return cohort_rollback_error(r,s,e);}
        memset(&r->cohort_stage,0,sizeof(r->cohort_stage));
    }
    for(uint32_t i=0;i<r->cohort_begun_count;++i) {
        lie_cuda_qwen_state_status state={0};uint32_t done=0;
        s=lie_cuda_qwen_state_snapshot(r->cohort_states[i],&state,&cleanup);
        if(s==LIE_OK&&(state.phase==LIE_QWEN_STATE_SEALED||
            state.phase==LIE_QWEN_STATE_READY))
            s=lie_cuda_qwen_state_poll(r->cohort_states[i],r->cohort_tickets[i],
                &done,&cleanup);
        if(s==LIE_OK&&done)
            s=lie_cuda_qwen_state_resolve(r->cohort_states[i],
                r->cohort_tickets[i],0u,&cleanup);
        if(s!=LIE_OK){if(e)*e=cleanup;return cohort_rollback_error(r,s,e);}
    }
    r->last_error=original;r->phase=LIE_QWEN4EXP_RUNTIME_FAILED;
    r->cohort_count=0;r->cohort_begun_count=0;
    if(e&&original_error)*e=saved;
    return original;
}

lie_status lie_cuda_qwen4exp_runtime_begin_decode_cohort(
    lie_cuda_qwen4exp_runtime *r,
    const lie_cuda_qwen4exp_runtime_cohort_item *items,uint32_t count,
    lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!items||count<2u||count>r->state_slots||count>16u||
       r->closing||r->phase!=LIE_QWEN4EXP_RUNTIME_IDLE||
       !r->cohort_gdn_cycle||!r->cohort_gdn_core)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime cannot begin this decode cohort");
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(r->model);
    if(!config||!config->ple_heads||
       (uintptr_t)items%_Alignof(lie_cuda_qwen4exp_runtime_cohort_item)||
       (uint64_t)count*sizeof(*items)>UINTPTR_MAX-(uintptr_t)items||
       count>UINT32_MAX/config->ple_heads)
        return fail(e,LIE_INVALID,"Qwen4Exp decode cohort has invalid model geometry");
    for(uint32_t i=0;i<count;++i) {
        if(items[i].slot>=r->state_slots||items[i].physical_token_id<0||
           (uint32_t)items[i].physical_token_id>=r->vocabulary)
            return fail(e,LIE_INVALID,"Qwen4Exp decode cohort item is outside its admitted range");
        for(uint32_t j=0;j<i;++j)if(items[j].slot==items[i].slot)
            return fail(e,LIE_INVALID,"Qwen4Exp decode cohort repeats a request slot");
        lie_cuda_qwen_state_status state={0};
        s=lie_cuda_qwen_state_snapshot(r->states[items[i].slot],&state,e);
        if(s!=LIE_OK)return s;
        if(state.phase!=LIE_QWEN_STATE_IDLE||
           state.position>=r->options.context_capacity)
            return fail(e,LIE_INVALID,"Qwen4Exp decode cohort State is active or at context limit");
    }
    /* Admit all cache growth before activating any request State. Any growth
     * invalidates graph-captured cache pointers, so retire the bounded cache
     * before the first slot is changed. */
    uint32_t growth=0;
    for(uint32_t i=0;i<count;++i) {
        uint32_t capacity=0;
        s=lie_cuda_qwen_state_cache_capacity(r->states[items[i].slot],&capacity,e);
        if(s!=LIE_OK)return s;
        lie_cuda_qwen_state_status state={0};
        s=lie_cuda_qwen_state_snapshot(r->states[items[i].slot],&state,e);
        if(s!=LIE_OK)return s;
        if(state.position+1u>capacity)growth=1u;
    }
    if(growth){s=graph_cache_clear(r,e);if(s!=LIE_OK)return s;}
    for(uint32_t i=0;i<count;++i) {
        lie_cuda_qwen_state *state=r->states[items[i].slot];
        lie_cuda_qwen_state_status status={0};
        s=lie_cuda_qwen_state_snapshot(state,&status,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qwen_state_cache_ensure(state,status.position+1u,e);
        if(s!=LIE_OK)return s;
    }
    r->cohort_count=count;r->pending_error=LIE_OK;r->last_error=LIE_OK;
    r->cohort_begun_count=0;
    r->committed=0;r->compute_done=0;r->wants_logits=1u;r->mode=LIE_CUDA_QMM_DECODE;
    memset(&r->cohort_stage,0,sizeof(r->cohort_stage));
    memset(&r->cohort_pending,0,sizeof(r->cohort_pending));
    memset(&r->cohort_io_result,0,sizeof(r->cohort_io_result));
    memset(&r->cohort_ple,0,sizeof(r->cohort_ple));
    r->cohort_ple.abi_version=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI;
    r->cohort_ple.struct_bytes=sizeof(r->cohort_ple);
    r->cohort_ple.segment_count=count;r->cohort_ple.segments=r->cohort_ple_segments;
    lie_cuda_qwen4exp_graph_init_options graph={0};
    s=lie_cuda_qwen4exp_graph_storage_options_get(r->storage,&graph,e);
    if(s!=LIE_OK){r->cohort_count=0;return s;}
    /* Restore the same admitted decode policy used by C1. Calling graph_init
     * after bind_phase_policy discarded all packed/fused descriptor choices. */
    const lie_qwen4exp_descriptor_snapshot *saved=&r->cohort_decode_descriptors;
    lie_qwen4exp_descriptor_copy(r->layers,r->recurrent,r->attention,
        &r->ple,&r->compute,saved->layers,saved->recurrent,saved->attention,
        &saved->ple,&saved->compute);
    r->cohort_ple.layer=r->ple;
    /* Workspace and State binding must update the same cohort PLE descriptor. */
    r->compute.decoder.ple=&r->cohort_ple.layer;
    for(uint32_t i=0;i<count;++i) {
        const uint32_t slot=items[i].slot;
        r->cohort_slots[i]=slot;r->cohort_states[i]=r->states[slot];
        r->state=r->cohort_states[i];r->active_slot=slot;
        r->cohort_stream_ids[i]=(uint64_t)slot+1u;
        r->cohort_kept[i]=1;
        r->cohort_ple_segments[i]=(lie_cuda_qwen4exp_ple_cohort_segment){
            .row_offset=i,.rows=1u,.keep=1u,.status=r->cohort_statuses[slot]};
        s=lie_cuda_qwen_state_begin(r->cohort_states[i],
            &items[i].physical_token_id,1u,&r->cohort_tickets[i],e);
        if(s!=LIE_OK)return cohort_start_rollback(r,s,e,e);
        ++r->cohort_begun_count;
    }
    s=lie_cuda_qwen4exp_qsa_cohort_prepare(r->model,r->cohort_states,
        r->cohort_tickets,count,r->layers,LIE_QWEN4EXP_Q2_LAYERS,
        &r->qsa_resources,e);
    if(s==LIE_OK)s=cohort_workspace_bind(r,e);
    const uint64_t gdn_loan_bytes=(uint64_t)count*config->recurrent_layers*sizeof(lie_cuda_span);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_gdn_cohort_begin_paired(r->cohort_gdn_core,
        r->cohort_gdn_cycle,r->model,r->cohort_states,r->cohort_tickets,
        r->cohort_stream_ids,count,
        (lie_cuda_span){r->cohort_gdn_convolution,gdn_loan_bytes},
        (lie_cuda_span){r->cohort_gdn_recurrent,gdn_loan_bytes},&r->cohort_pending,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_gdn_cohort_bind_layers(r->model,
        r->cohort_gdn_cycle,r->cohort_pending,r->layers,
        LIE_QWEN4EXP_Q2_LAYERS,r->cohort_gdn_bindings,36u,e);
    if(s!=LIE_OK)return cohort_start_rollback(r,s,e,e);

    /* Match the serial runtime's split forward: enqueue embedding and all
     * pre-PLE layers while the SSD row gather is outstanding. Keep this
     * prefix token staging separate from cohort_ids_host, which the gather
     * helper owns and rewrites when it submits the PLE read. */
    uint32_t rows=0,ple_count=0;
    if(s==LIE_OK)s=lie_cuda_qwen4exp_cohort_inputs_build(r->model,
        r->cohort_states,r->cohort_tickets,count,r->cohort_prefix_ids_host,
        count,r->row_ids,(uint32_t)r->row_id_capacity,r->cohort_row_scratch,
        (uint32_t)r->row_id_capacity,&rows,&ple_count,e);
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(r->model);
    if(s==LIE_OK&&(!profile||rows!=count||
       (uint64_t)ple_count!=(uint64_t)count*profile->ple_heads))
        s=fail(e,LIE_INVALID,"Qwen4Exp decode cohort prefix geometry is inconsistent");
    if(s==LIE_OK)s=lie_cuda_qwen4exp_cohort_ids_upload(
        (lie_cuda_span){r->cohort_prefix_ids_host,(uint64_t)count*sizeof(int32_t)},
        r->cohort_ids_device,count,r->vocabulary,r->stream,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_compute_bind_cohort(&r->compute,
        r->cohort_states,r->cohort_tickets,count,r->layers,
        LIE_QWEN4EXP_Q2_LAYERS,&r->cohort_ple,r->cohort_ids_device,
        graph.ple_words_host,LIE_CUDA_QMM_DECODE,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_compute_enqueue_before_ple(&r->compute,e);
    if(s!=LIE_OK)return cohort_start_rollback(r,s,e,e);
    r->phase=LIE_QWEN4EXP_RUNTIME_COHORT_PLE_ADMISSION;
    s=cohort_try_ple_submit(r,e);
    if(s!=LIE_OK) {
        lie_error original={0};if(e)original=*e;
        return cohort_start_rollback(r,s,&original,e);
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_slot_snapshot(
    lie_cuda_qwen4exp_runtime *r,uint32_t slot,
    lie_cuda_qwen_state_status *state_out,lie_cuda_qwen_cache_status *cache_out,
    lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(slot>=r->state_count||!state_out||!cache_out||
       (uintptr_t)state_out%_Alignof(lie_cuda_qwen_state_status)||
       (uintptr_t)cache_out%_Alignof(lie_cuda_qwen_cache_status)||
       (uintptr_t)state_out>UINTPTR_MAX-sizeof(*state_out)||
       (uintptr_t)cache_out>UINTPTR_MAX-sizeof(*cache_out)||
       ((uintptr_t)state_out<=(uintptr_t)cache_out?
           (uintptr_t)cache_out-(uintptr_t)state_out<sizeof(*state_out):
           (uintptr_t)state_out-(uintptr_t)cache_out<sizeof(*cache_out)))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp request State snapshot output");
    lie_cuda_qwen_state_status state={0};lie_cuda_qwen_cache_status cache={0};
    s=lie_cuda_qwen_state_snapshot(r->states[slot],&state,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_state_cache_snapshot(r->states[slot],&cache,e);if(s!=LIE_OK)return s;
    *state_out=state;*cache_out=cache;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_slot_recycle(
    lie_cuda_qwen4exp_runtime *r,uint32_t slot,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_IDLE||r->sampling_active||
       slot>=r->state_count)
        return fail(e,LIE_INVALID,"Qwen4Exp request State recycling requires an idle valid slot");
    s=graph_cache_clear(r,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_state_recycle(r->states[slot],e);if(s!=LIE_OK)return s;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_begin_prefetched(lie_cuda_qwen4exp_runtime *r,
    const int32_t *ids,uint32_t rows,uint32_t logits,const int32_t *next,
    uint32_t next_rows,lie_error *e) {
    return begin(r,0,ids,rows,LIE_CUDA_QMM_PREFILL,logits,next,next_rows,e);
}

static lie_status release_ple(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    if(!r->has_ple_ticket)return LIE_OK;
    lie_status s=r->ple_pipeline?lie_qwen4exp_ple_pipeline_release(r->ple_pipeline,r->ple_read,e):
        lie_qwen4exp_ple_table_gather_release(r->io,r->ple_ticket.gather,e);
    if(s==LIE_OK) {
        r->has_ple_ticket=0;memset(&r->ple_ticket,0,sizeof(r->ple_ticket));
        memset(&r->ple_read,0,sizeof(r->ple_read));
    }
    return s;
}

lie_status lie_cuda_qwen4exp_runtime_advance(lie_cuda_qwen4exp_runtime *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!ready)return fail(e,LIE_INVALID,"Missing Qwen4Exp runtime readiness output");
    *ready=0;
    if(r->phase==LIE_QWEN4EXP_RUNTIME_READY) {*ready=1;return LIE_OK;}
    if(r->phase==LIE_QWEN4EXP_RUNTIME_FAILED)
        return fail(e,r->last_error==LIE_OK?LIE_BACKEND_FAILED:r->last_error,
            "Qwen4Exp runtime window failed");
    if(r->phase==LIE_QWEN4EXP_RUNTIME_IDLE)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime has no active window");
    if(r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_PLE_ADMISSION) {
        s=cohort_try_ple_submit(r,e);
        if(s!=LIE_OK) {
            lie_error original={0};if(e)original=*e;
            return cohort_start_rollback(r,s,&original,e);
        }
        if(r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_PLE_ADMISSION)return LIE_OK;
    }
    if(r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_PLE_IO) {
        const lie_io_status taken=lie_io_take_ticket(r->io,
            r->cohort_stage.gather.io,&r->cohort_io_result);
        if(taken==LIE_IO_WOULD_BLOCK)return LIE_OK;
        s=io_status(taken,e);
        if(s==LIE_OK&&r->cohort_io_result.status!=LIE_OK)
            s=r->cohort_io_result.status;
        if(s==LIE_OK&&r->cohort_io_result.cancelled)s=LIE_CANCELLED;
        if(s==LIE_OK)s=cohort_bind_and_submit(r,e);
        if(s!=LIE_OK) {
            lie_error original={0};if(e)original=*e;
            return cohort_start_rollback(r,s,&original,e);
        }
    }
    if(r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_FORWARD) {
        uint32_t done=0;
        s=lie_cuda_qwen4exp_compute_poll_cohort(r->cohort_gdn_cycle,
            r->cohort_pending,r->cohort_states,r->cohort_tickets,
            r->cohort_count,&done,e);
        if(!done) {
            if(s!=LIE_OK){r->pending_error=s;if(e)r->pending_diagnostic=*e;}
            return LIE_OK;
        }
        if(s!=LIE_OK||r->pending_error!=LIE_OK) {
            lie_status failure=s!=LIE_OK?s:r->pending_error;
            lie_error original={0};if(e)original=*e;
            lie_error ignored={0};
            if(r->cohort_stage.gather.io.owner) {
                lie_status release=lie_qwen4exp_ple_table_gather_release(r->io,
                    r->cohort_stage.gather,&ignored);
                if(release!=LIE_OK){if(e)*e=ignored;return release;}
                memset(&r->cohort_stage,0,sizeof(r->cohort_stage));
            }
            lie_cuda_gdn_cycle_abort(r->cohort_gdn_cycle,r->cohort_pending,&ignored);
            for(uint32_t i=0;i<r->cohort_count;++i) {
                lie_cuda_qwen_state_status state={0};
                if(lie_cuda_qwen_state_snapshot(r->cohort_states[i],&state,&ignored)==LIE_OK&&
                   state.phase==LIE_QWEN_STATE_READY)
                    lie_cuda_qwen_state_resolve(r->cohort_states[i],
                        r->cohort_tickets[i],0u,&ignored);
            }
            r->last_error=failure;r->phase=LIE_QWEN4EXP_RUNTIME_FAILED;
            if(e&&original.message[0])*e=original;
            return failure;
        }
        s=lie_cuda_qwen4exp_compute_accept_cohort(r->cohort_gdn_cycle,
            r->cohort_pending,r->cohort_states,r->cohort_tickets,
            r->cohort_count,r->cohort_kept,r->compute.completion_status,e);
        if(s!=LIE_OK) {
            lie_error original={0};if(e)original=*e;
            return cohort_start_rollback(r,s,&original,e);
        }
        r->phase=LIE_QWEN4EXP_RUNTIME_COHORT_ACCEPT;
    }
    if(r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_ACCEPT) {
        uint32_t done=0;
        s=lie_cuda_qwen4exp_compute_poll_accept_cohort(r->cohort_gdn_cycle,
            r->cohort_pending,r->cohort_states,r->cohort_tickets,
            r->cohort_count,&done,e);
        if(!done) {
            if(s!=LIE_OK) {
                lie_error original={0};if(e)original=*e;
                return cohort_start_rollback(r,s,&original,e);
            }
            return LIE_OK;
        }
        r->cohort_pending=(lie_pending_rows_ticket){0};
        if(s!=LIE_OK||r->pending_error!=LIE_OK) {
            r->last_error=s!=LIE_OK?s:r->pending_error;
            if(r->cohort_stage.gather.io.owner) {
                lie_error ignored={0};
                lie_status release=lie_qwen4exp_ple_table_gather_release(r->io,
                    r->cohort_stage.gather,&ignored);
                if(release!=LIE_OK){if(e)*e=ignored;return release;}
                memset(&r->cohort_stage,0,sizeof(r->cohort_stage));
            }
            r->phase=LIE_QWEN4EXP_RUNTIME_FAILED;
            if(e&&r->pending_diagnostic.message[0])*e=r->pending_diagnostic;
            return fail(e,r->last_error,"Qwen4Exp cohort acceptance did not retire cleanly");
        }
        s=lie_qwen4exp_ple_table_gather_release(r->io,
            r->cohort_stage.gather,e);if(s!=LIE_OK)return s;
        memset(&r->cohort_stage,0,sizeof(r->cohort_stage));
        r->committed=1u;r->compute_done=1u;
        r->phase=LIE_QWEN4EXP_RUNTIME_READY;*ready=1u;return LIE_OK;
    }
    if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION) {
        s=try_ple_submit(r,e);if(s!=LIE_OK)return s;
        if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION)return LIE_OK;
    }
    if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_IO) {
        lie_qwen4exp_ple_pipeline_result gathered={0};
        if(r->ple_pipeline) {
            s=lie_qwen4exp_ple_pipeline_observe(r->ple_pipeline,r->ple_read,&gathered,e);
            if(s!=LIE_OK)return s;
            if(!gathered.ready)return LIE_OK;
        } else {
            const lie_io_status taken=lie_io_take_ticket(r->io,
                r->ple_ticket.gather.io,&r->io_result);
            if(taken==LIE_IO_WOULD_BLOCK)return LIE_OK;
            s=io_status(taken,e);if(s!=LIE_OK)return s;
            gathered.status=r->io_result.status;gathered.cancelled=r->io_result.cancelled;
            gathered.error=r->io_result.error;
        }
        if(gathered.status!=LIE_OK||gathered.cancelled) {
            r->pending_error=gathered.cancelled?LIE_CANCELLED:gathered.status;
            if(e) {
                if(gathered.error.message[0]) *e=gathered.error;
                else fail(e,r->pending_error,"Qwen4Exp PLE SSD gather failed");
            }
            lie_error original={0};if(e)original=*e;
            s=cancel_and_seal(r,r->pending_error,e);
            if(s!=LIE_OK)return s;
            if(e)*e=original;
        } else if(r->pending_error!=LIE_OK) {
            lie_error original=r->pending_diagnostic;
            s=cancel_and_seal(r,r->pending_error,e);if(s!=LIE_OK)return s;
            if(e)*e=original;
        } else {
            if(!r->preple_submitted)
                s=fail(e,LIE_INVALID,"Qwen4Exp PLE gather completed before its decoder prefix was queued");
            else if(r->ple_pipeline) {
                if(!gathered.data||(uintptr_t)gathered.data%_Alignof(uint16_t)||
                   gathered.bytes!=r->ple_window_bytes)
                    s=fail(e,LIE_INVALID,"Qwen4Exp PLE future result differs from its active row plan");
                else {
                    r->compute.ple_words_host=(lie_cuda_span){(void *)gathered.data,gathered.bytes};
                    /* Suffix captures include the H2D source. A rotated slot
                     * requires a new suffix, never replay a stale host loan. */
                    if(r->active_graph&&r->active_graph->suffix.finished&&
                       r->active_graph->ple_host!=gathered.data) {
                        s=lie_cuda_graph_capture_close(r->graph_context,&r->active_graph->suffix,e);
                        if(s==LIE_OK)lie_qwen4exp_profile_increment(&r->graphs.ple_pointer_invalidations);
                    }
                }
            } else s=lie_cuda_qwen4exp_compute_bind_ple_stage(&r->compute,r->state,
                    r->state_ticket,&r->ple_ticket,&r->io_result,e);
            if(s==LIE_OK) {
                if(r->active_graph&&r->active_graph->suffix.finished)
                    s=graph_launch(r,r->active_graph,1,e);
                else {
                    s=r->wants_logits?
                        lie_cuda_qwen4exp_compute_enqueue_from_ple(&r->compute,e):
                        lie_cuda_qwen4exp_compute_enqueue_from_ple_no_logits(&r->compute,e);
                    if(s==LIE_OK&&r->active_graph)
                        s=graph_capture(r,r->active_graph,1,e);
                    if(s==LIE_OK&&r->active_graph&&r->active_graph->suffix.finished)
                        r->active_graph->ple_host=r->compute.ple_words_host.data;
                }
            }
            if(s==LIE_OK)s=lie_cuda_qwen_state_seal(r->state,r->state_ticket,
                r->compute.completion_status,e);
            if(s!=LIE_OK) {
                lie_error original={0};if(e)original=*e;
                s=cancel_and_seal(r,s,e);if(s!=LIE_OK)return s;
                if(e)*e=original;
            } else r->phase=LIE_QWEN4EXP_RUNTIME_FORWARD;
        }
    }
    if(r->phase==LIE_QWEN4EXP_RUNTIME_FORWARD) {
        uint32_t done=0,committed=0;
        s=lie_cuda_qwen4exp_compute_poll(r->state,r->state_ticket,&done,
            &committed,e);
        if(s!=LIE_OK&&!done)return s;
        if(!done)return LIE_OK;
        r->compute_done=1;r->committed=committed;
        lie_status cleanup=release_ple(r,e);if(cleanup!=LIE_OK)return cleanup;
        if(s!=LIE_OK&&r->pending_error==LIE_OK) {
            r->pending_error=s;
            if(e)r->pending_diagnostic=*e;
        }
        if(r->pending_error!=LIE_OK) {
            r->last_error=r->pending_error;r->phase=LIE_QWEN4EXP_RUNTIME_FAILED;
            if(e&&r->pending_diagnostic.message[0])*e=r->pending_diagnostic;
            else fail(e,r->last_error,"Qwen4Exp runtime forward did not commit");
            return r->last_error;
        }
        if(!committed) {
            r->last_error=LIE_BACKEND_FAILED;r->phase=LIE_QWEN4EXP_RUNTIME_FAILED;
            fail(&r->pending_diagnostic,r->last_error,
                "Qwen4Exp runtime window was not committed");
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp runtime window was not committed");
        }
        r->phase=LIE_QWEN4EXP_RUNTIME_READY;*ready=1;return LIE_OK;
    }
    return LIE_OK;
}

int lie_cuda_qwen4exp_runtime_io_fd(const lie_cuda_qwen4exp_runtime *r,unsigned kind) {
    if(!r||kind>1u)return -1;
    return r->ple_pipeline?lie_qwen4exp_ple_pipeline_fd(r->ple_pipeline,kind):
        (kind?lie_io_fd(r->io):-1);
}
lie_status lie_cuda_qwen4exp_runtime_io_drain(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    return r->ple_pipeline?lie_qwen4exp_ple_pipeline_drain(r->ple_pipeline,e):io_status(lie_io_drain(r->io),e);
}
lie_status lie_cuda_qwen4exp_runtime_ple_snapshot(lie_cuda_qwen4exp_runtime *r,lie_read_ahead_state *out,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!r->ple_pipeline)return fail(e,LIE_UNSUPPORTED,"Qwen4Exp PLE read-ahead is disabled");
    return lie_qwen4exp_ple_pipeline_snapshot(r->ple_pipeline,out,e);
}

static lie_status runtime_sampling_configure_profiles(
    lie_cuda_qwen4exp_runtime *r,const lie_draft_sampling *profiles,
    uint32_t profile_count,uint64_t device_budget,uint64_t pinned_budget,
    uint64_t metadata_budget,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!profiles||profile_count!=r->state_slots||profile_count>16u||
       (uintptr_t)profiles%_Alignof(lie_draft_sampling)||
       (uint64_t)profile_count*sizeof(*profiles)>UINTPTR_MAX-(uintptr_t)profiles||
       r->phase!=LIE_QWEN4EXP_RUNTIME_IDLE||r->committed||r->sampling_configured||
       r->sampling_completion||r->sampler||!device_budget||!pinned_budget||
       !metadata_budget)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp per-slot sampling profile, lifecycle or resource budget");
    lie_draft_sampling copied[16];
    for(uint32_t i=0;i<profile_count;++i) {
        copied[i]=profiles[i];
        if(copied[i].present>1u||
           (copied[i].present&&(!isfinite(copied[i].options.temperature)||
             !isfinite(copied[i].options.top_p)||copied[i].options.top_p<0.0||
             copied[i].options.top_p>1.0||!isfinite(copied[i].min_p)||
             copied[i].min_p<0.0)))
            return fail(e,LIE_INVALID,"Qwen4Exp per-slot sampling profile contains an invalid temperature or probability");
    }
    if(metadata_budget<=lie_cuda_completion_storage())
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp sampling metadata budget leaves no storage for sampler state");
    lie_wake_options wake={10,lie_cuda_completion_storage()};
    s=lie_cuda_completion_create(r->stream,&wake,&r->sampling_completion,e);
    if(s!=LIE_OK)return s;
    lie_cuda_sampling_streams_options sampler_options={
        .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,
        .struct_bytes=sizeof(sampler_options),.slots=profile_count,
        .max_stream_rows=1,.max_rows=profile_count,
        .vocabulary=r->vocabulary,.sampling=copied,
        .device_budget_bytes=device_budget,
        .pinned_budget_bytes=pinned_budget,
        .metadata_budget_bytes=metadata_budget-lie_cuda_completion_storage()};
    s=lie_cuda_sampling_streams_create(r->memory,r->sampling_completion,
        &sampler_options,&r->sampler,e);
    if(s!=LIE_OK)return s;
    lie_cuda_sampling_streams_sizes used;
    s=lie_cuda_sampling_streams_sizes_get(r->sampler,&used,e);if(s!=LIE_OK)return s;
    if(used.device_bytes>device_budget||used.pinned_bytes>pinned_budget||
       used.metadata_bytes>metadata_budget-lie_cuda_completion_storage())
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp sampler exceeds its admitted reservation");
    r->grammar_mask_options=(lie_cuda_grammar_mask_options){
        .abi_version=1,.struct_bytes=sizeof(lie_cuda_grammar_mask_options),
        .vocabulary=r->vocabulary,.maximum_rows=profile_count,.maximum_columns=r->vocabulary,
        .device_budget_bytes=device_budget-used.device_bytes,
        .pinned_budget_bytes=pinned_budget-used.pinned_bytes,
        .metadata_budget_bytes=metadata_budget-lie_cuda_completion_storage()-(size_t)used.metadata_bytes};
    r->sampling_profile=copied[0];r->sampling_configured=1;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_sampling_configure(
    lie_cuda_qwen4exp_runtime *r,const lie_cuda_qwen4exp_sampling_options *o,
    lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!o||(uintptr_t)o%_Alignof(lie_cuda_qwen4exp_sampling_options))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp sampling profile options");
    lie_draft_sampling profiles[16];
    const uint32_t count=r->state_slots;
    if(!count||count>16u)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime has invalid sampling slot capacity");
    for(uint32_t i=0;i<count;++i)profiles[i]=o->sampling;
    return runtime_sampling_configure_profiles(r,profiles,count,
        o->device_budget_bytes,o->pinned_budget_bytes,o->metadata_budget_bytes,e);
}

lie_status lie_cuda_qwen4exp_runtime_sampling_configure_slots(
    lie_cuda_qwen4exp_runtime *r,
    const lie_cuda_qwen4exp_sampling_slots_options *o,lie_error *e) {
    if(!o||(uintptr_t)o%_Alignof(lie_cuda_qwen4exp_sampling_slots_options)||
       o->abi_version!=LIE_CUDA_QWEN4EXP_SAMPLING_SLOTS_ABI||
       o->struct_bytes!=sizeof(*o)||o->reserved)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp per-slot sampling options ABI");
    return runtime_sampling_configure_profiles(r,o->profiles,o->profile_count,
        o->device_budget_bytes,o->pinned_budget_bytes,o->metadata_budget_bytes,e);
}

lie_status lie_cuda_qwen4exp_runtime_sampling_mask(
    lie_cuda_qwen4exp_runtime *r,const lie_grammar_constraint_window *window,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!window||r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||!r->wants_logits||
       !r->sampling_configured||r->sampling_active||r->grammar_pending||r->compute.head.output_f32||
       window->rows!=(r->cohort_count?r->cohort_count:1u))
        return fail(e,LIE_INVALID,"Grammar mask requires an idle sampler and the accepted logits window");
    if(!r->grammar_mask) {
        s=lie_cuda_grammar_mask_create(r->memory,r->sampling_completion,&r->grammar_mask_options,&r->grammar_mask,e);
        if(s!=LIE_OK)return s;
    }
    s=lie_cuda_grammar_mask_begin(r->grammar_mask,r->compute.head.logits,r->vocabulary,0,
        window,r->compute.completion_status,e);
    if(s==LIE_OK)r->grammar_pending=1;
    return s;
}
static lie_status mask_gate(lie_cuda_qwen4exp_runtime *r,uint32_t *ready,lie_error *e) {
    *ready=1;
    return r->grammar_pending?lie_cuda_grammar_mask_observe(r->grammar_mask,ready,e):LIE_OK;
}
static lie_status mask_retire(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    if(!r->grammar_pending)return LIE_OK;
    lie_status s=lie_cuda_grammar_mask_take(r->grammar_mask,e);
    if(s==LIE_OK)r->grammar_pending=0;
    return s;
}
lie_status lie_cuda_qwen4exp_runtime_sampling_begin(
    lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||!r->wants_logits||
       !r->sampling_configured||!r->sampler||r->sampling_active||
       r->cohort_count||r->compute.head.output_f32)
        return fail(e,LIE_INVALID,"Qwen4Exp sampling requires committed BF16 logits and an idle configured sampler");
    uint32_t mask_ready=0;s=mask_gate(r,&mask_ready,e);if(s!=LIE_OK)return s;
    if(!mask_ready){r->sampling_active=2;return LIE_OK;}
    lie_cuda_qwen_state_status state={0};
    s=lie_cuda_qwen_state_snapshot(r->state,&state,e);if(s!=LIE_OK)return s;
    int32_t starts[2]={0,1};uint32_t slots[1]={r->active_slot};
    uint64_t positions[1]={state.position};
    lie_cuda_sampling_streams_args args={
        .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,
        .struct_bytes=sizeof(args),.streams=1,.source_rows=1,.single=1,
        .logits=r->compute.head.logits,.guard=r->compute.completion_status,
        .starts=starts,.slots=slots,.positions=positions};
    lie_cuda_sampling_streams_ticket ticket={0};
    s=lie_cuda_sampling_streams_begin(r->sampler,&args,&ticket,e);
    if(s==LIE_OK) {
        r->sampling_ticket=ticket;r->sampling_active=1;return LIE_OK;
    }
    lie_cuda_sampling_streams_status sampler_state={0};
    if(lie_cuda_sampling_streams_snapshot(r->sampler,&sampler_state,NULL)==LIE_OK&&
       sampler_state.phase!=LIE_SAMPLE_STREAMS_IDLE) {
        r->sampling_ticket=ticket;r->sampling_active=1;
    }
    return s;
}

lie_status lie_cuda_qwen4exp_runtime_sampling_advance(
    lie_cuda_qwen4exp_runtime *r,uint32_t *ready,int32_t *token,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    uintptr_t ready_at=(uintptr_t)ready,token_at=(uintptr_t)token;
    if(!ready||!token||ready_at%_Alignof(uint32_t)||
       token_at%_Alignof(int32_t)||
       (ready_at<=token_at?token_at-ready_at<sizeof(*ready):
           ready_at-token_at<sizeof(*token))||
       r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||
       !r->sampling_active||!r->sampler)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp sampling advance or inactive sampling ticket");
    *ready=0;uint32_t done=0;
    if(r->sampling_active==2) {
        r->sampling_active=0;s=lie_cuda_qwen4exp_runtime_sampling_begin(r,e);
        if(s!=LIE_OK||r->sampling_active==2)return s;
    }
    s=lie_cuda_sampling_streams_observe(r->sampler,r->sampling_ticket,&done,e);
    if(s!=LIE_OK)return s;
    if(!done)return LIE_OK;
    int32_t selected=-1;
    s=lie_cuda_sampling_streams_take(r->sampler,r->sampling_ticket,&selected,1,e);
    if(s!=LIE_OK)return s;
    s=mask_retire(r,e);if(s!=LIE_OK)return s;
    r->sampling_ticket=(lie_cuda_sampling_streams_ticket){0};r->sampling_active=0;
    if(selected<0||(uint32_t)selected>=r->vocabulary)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp sampler returned an ID outside the physical vocabulary");
    r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;r->committed=0;r->compute_done=0;
    *token=selected;*ready=1;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_cohort_sampling_begin(
    lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||!r->wants_logits||
       r->cohort_count<2u||!r->sampling_configured||!r->sampler||
       r->sampling_active||r->compute.head.output_f32)
        return fail(e,LIE_INVALID,"Qwen4Exp cohort sampling requires accepted BF16 logits and an idle configured sampler");
    uint32_t mask_ready=0;s=mask_gate(r,&mask_ready,e);if(s!=LIE_OK)return s;
    if(!mask_ready){r->sampling_active=2;return LIE_OK;}
    int32_t starts[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS+1u];
    uint64_t positions[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    uint32_t slots[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    for(uint32_t i=0;i<r->cohort_count;++i) {
        lie_cuda_qwen_state_status state={0};
        s=lie_cuda_qwen_state_snapshot(r->cohort_states[i],&state,e);
        if(s!=LIE_OK)return s;
        /* Cohort acceptance retires each State to IDLE; READY is the
         * pre-commit frontier and must not authorize sampling. */
        if(state.phase!=LIE_QWEN_STATE_IDLE||state.rows||
           r->cohort_tickets[i].owner!=r->cohort_states[i]||
           state.generation!=r->cohort_tickets[i].generation||
           r->cohort_slots[i]>=r->state_slots)
            return fail(e,LIE_INVALID,"Qwen4Exp cohort sampling State is not the accepted physical slot");
        starts[i]=(int32_t)i;slots[i]=r->cohort_slots[i];
        positions[i]=state.position;
    }
    starts[r->cohort_count]=(int32_t)r->cohort_count;
    lie_cuda_sampling_streams_args args={
        .abi_version=LIE_CUDA_SAMPLING_STREAMS_ABI,
        .struct_bytes=sizeof(args),.streams=r->cohort_count,
        .source_rows=r->cohort_count,.single=0u,
        .logits=r->compute.head.logits,.guard=r->compute.completion_status,
        .starts=starts,.slots=slots,.positions=positions};
    lie_cuda_sampling_streams_ticket ticket={0};
    s=lie_cuda_sampling_streams_begin(r->sampler,&args,&ticket,e);
    if(s==LIE_OK) {
        r->sampling_ticket=ticket;r->sampling_active=1u;return LIE_OK;
    }
    lie_cuda_sampling_streams_status sampler_state={0};
    if(lie_cuda_sampling_streams_snapshot(r->sampler,&sampler_state,NULL)==LIE_OK&&
       sampler_state.phase!=LIE_SAMPLE_STREAMS_IDLE) {
        r->sampling_ticket=ticket;r->sampling_active=1u;
    }
    return s;
}

lie_status lie_cuda_qwen4exp_runtime_cohort_sampling_advance(
    lie_cuda_qwen4exp_runtime *r,uint32_t *ready,uint32_t *slots,
    uint32_t slot_capacity,int32_t *tokens,uint32_t token_capacity,
    uint32_t *count,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!ready||!slots||!tokens||!count||
       (uintptr_t)ready%_Alignof(uint32_t)||
       (uintptr_t)slots%_Alignof(uint32_t)||
       (uintptr_t)tokens%_Alignof(int32_t)||
       (uintptr_t)count%_Alignof(uint32_t)||
       r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||
       !r->sampling_active||!r->sampler||r->cohort_count<2u||
       slot_capacity<r->cohort_count||token_capacity<r->cohort_count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp cohort sampling advance or output spans");
    const size_t output_bytes=(size_t)r->cohort_count*sizeof(uint32_t);
    const size_t token_bytes=(size_t)r->cohort_count*sizeof(int32_t);
    if(host_overlap(ready,sizeof(*ready),slots,output_bytes)||
       host_overlap(ready,sizeof(*ready),tokens,token_bytes)||
       host_overlap(ready,sizeof(*ready),count,sizeof(*count))||
       host_overlap(slots,output_bytes,tokens,token_bytes)||
       host_overlap(slots,output_bytes,count,sizeof(*count))||
       host_overlap(tokens,token_bytes,count,sizeof(*count)))
        return fail(e,LIE_INVALID,"Qwen4Exp cohort sampling outputs overlap");
    *ready=0u;
    if(r->sampling_active==2) {
        r->sampling_active=0;s=lie_cuda_qwen4exp_runtime_cohort_sampling_begin(r,e);
        if(s!=LIE_OK||r->sampling_active==2)return s;
    }
    uint32_t done=0;
    s=lie_cuda_sampling_streams_observe(r->sampler,r->sampling_ticket,&done,e);
    if(s!=LIE_OK)return s;
    if(!done)return LIE_OK;
    int32_t selected[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS];
    s=lie_cuda_sampling_streams_take(r->sampler,r->sampling_ticket,selected,
        r->cohort_count,e);
    if(s!=LIE_OK)return s;
    s=mask_retire(r,e);if(s!=LIE_OK)return s;
    r->sampling_ticket=(lie_cuda_sampling_streams_ticket){0};r->sampling_active=0u;
    for(uint32_t i=0;i<r->cohort_count;++i)
        if(selected[i]<0||(uint32_t)selected[i]>=r->vocabulary)
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp cohort sampler returned an ID outside the physical vocabulary");
    for(uint32_t i=0;i<r->cohort_count;++i) {
        slots[i]=r->cohort_slots[i];tokens[i]=selected[i];
    }
    *count=r->cohort_count;*ready=1u;
    r->cohort_count=0u;r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;
    r->committed=0u;r->compute_done=0u;
    return LIE_OK;
}

int lie_cuda_qwen4exp_runtime_sampling_fd(
    const lie_cuda_qwen4exp_runtime *r,unsigned kind) {
    return r&&r->sampler?lie_cuda_sampling_streams_fd(r->sampler,kind):-1;
}

lie_status lie_cuda_qwen4exp_runtime_logits_copy(
    lie_cuda_qwen4exp_runtime *r,void *host_logits,size_t bytes,
    uint32_t *vocabulary,uint32_t *output_f32,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||!r->wants_logits||
       r->cohort_count||!host_logits||
       !vocabulary||!output_f32||r->sampling_active||r->grammar_pending)
        return fail(e,LIE_INVALID,"Qwen4Exp logits require an accepted window with requested output");
    uint64_t element_bytes=r->compute.head.output_f32?sizeof(float):sizeof(uint16_t);
    uint64_t required=(uint64_t)r->vocabulary*element_bytes;
    if(required>SIZE_MAX||bytes<required)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp final-logit destination is too small");
    s=cuda_ok(cudaMemcpy(host_logits,r->compute.head.logits.data,
        (size_t)required,cudaMemcpyDeviceToHost),e);if(s!=LIE_OK)return s;
    *vocabulary=r->vocabulary;*output_f32=r->compute.head.output_f32;
    r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;r->committed=0;r->compute_done=0;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_cohort_logits_copy(
    lie_cuda_qwen4exp_runtime *r,void *host_logits,size_t bytes,
    uint32_t *slots,uint32_t slot_capacity,uint32_t *count,
    uint32_t *vocabulary,uint32_t *output_f32,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||
       r->cohort_count<2u||!host_logits||!slots||slot_capacity<r->cohort_count||
       !count||!vocabulary||!output_f32||r->sampling_active||r->grammar_pending)
        return fail(e,LIE_INVALID,"Qwen4Exp cohort logits require an accepted joined decode");
    const uint64_t element_bytes=r->compute.head.output_f32?sizeof(float):sizeof(uint16_t);
    uint64_t elements=(uint64_t)r->cohort_count*r->vocabulary,required=0;
    if(elements>UINT64_MAX/element_bytes||
       (required=elements*element_bytes)>SIZE_MAX||bytes<required)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp cohort logits destination is too small");
    const size_t slot_bytes=(size_t)r->cohort_count*sizeof(*slots);
    const size_t logits_alignment=r->compute.head.output_f32?
        _Alignof(float):_Alignof(uint16_t);
    if((uintptr_t)host_logits%logits_alignment||
       (uintptr_t)slots%_Alignof(uint32_t)||(uintptr_t)count%_Alignof(uint32_t)||
       (uintptr_t)vocabulary%_Alignof(uint32_t)||
       (uintptr_t)output_f32%_Alignof(uint32_t)||
       host_overlap(host_logits,(size_t)required,slots,slot_bytes)||
       host_overlap(host_logits,(size_t)required,count,sizeof(*count))||
       host_overlap(host_logits,(size_t)required,vocabulary,sizeof(*vocabulary))||
       host_overlap(host_logits,(size_t)required,output_f32,sizeof(*output_f32))||
       host_overlap(slots,slot_bytes,count,sizeof(*count))||
       host_overlap(slots,slot_bytes,vocabulary,sizeof(*vocabulary))||
       host_overlap(slots,slot_bytes,output_f32,sizeof(*output_f32))||
       host_overlap(count,sizeof(*count),vocabulary,sizeof(*vocabulary))||
       host_overlap(count,sizeof(*count),output_f32,sizeof(*output_f32))||
       host_overlap(vocabulary,sizeof(*vocabulary),output_f32,sizeof(*output_f32)))
        return fail(e,LIE_INVALID,"Qwen4Exp cohort logits outputs overlap or overflow");
    s=cuda_ok(cudaMemcpy(host_logits,r->compute.head.logits.data,(size_t)required,
        cudaMemcpyDeviceToHost),e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<r->cohort_count;++i)slots[i]=r->cohort_slots[i];
    *count=r->cohort_count;*vocabulary=r->vocabulary;
    *output_f32=r->compute.head.output_f32;
    r->cohort_count=0;r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;
    r->committed=0;r->compute_done=0;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_logits_discard(
    lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||r->sampling_active||r->grammar_pending)
        return fail(e,LIE_INVALID,"Qwen4Exp logits cannot be discarded before accepted completion");
    r->cohort_count=0;
    r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;r->committed=0;r->compute_done=0;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_argmax(
    lie_cuda_qwen4exp_runtime *r,int32_t *token,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||!r->wants_logits||!token||
       r->cohort_count||(uintptr_t)token%_Alignof(int32_t)||r->sampling_active||r->grammar_pending)
        return fail(e,LIE_INVALID,"Qwen4Exp GPU argmax requires committed logits and aligned token output");
    if(r->compute.head.output_f32)
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp GPU argmax currently accepts BF16 logits only");
    int32_t selected=0;
    if(r->vocabulary>1u) {
        lie_cuda_reduce_args args={
            .abi_version=LIE_CUDA_REDUCE_ABI,.struct_bytes=sizeof(args),
            .op=LIE_CUDA_REDUCE_ARGMAX_BF16,.rows=1,.columns=r->vocabulary,
            .device=r->argmax_device,.stream=r->stream,
            .input=r->compute.head.logits,.indices=r->argmax_indices,
            .scratch=r->argmax_scratch,.guard=r->compute.completion_status};
        s=lie_cuda_reduce_enqueue(&args,e);if(s!=LIE_OK)return s;
        s=cuda_ok(cudaMemcpyAsync(r->argmax_host,r->argmax_indices.data,
            sizeof(*r->argmax_host),cudaMemcpyDeviceToHost,r->stream),e);
        if(s!=LIE_OK)return s;
        s=cuda_ok(cudaStreamSynchronize(r->stream),e);if(s!=LIE_OK)return s;
        if(*r->argmax_host<0||(uint64_t)*r->argmax_host>=r->vocabulary||
           (uint64_t)*r->argmax_host>INT32_MAX)
            return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp GPU argmax returned an index outside the vocabulary");
        selected=(int32_t)*r->argmax_host;
    }
    *token=selected;r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;
    r->committed=0;r->compute_done=0;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_snapshot(
    lie_cuda_qwen4exp_runtime *r,lie_cuda_qwen4exp_runtime_status *out,
    lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp runtime snapshot output");
    lie_cuda_qwen_state_status state={0};
    s=lie_cuda_qwen_state_snapshot(r->state,&state,e);if(s!=LIE_OK)return s;
    *out=(lie_cuda_qwen4exp_runtime_status){.phase=r->phase,.state=state,
        .committed=r->committed,.vocabulary=r->vocabulary,
        .output_f32=r->options.output_f32,.mode=r->mode,.active_slot=r->active_slot,
        .state_slots=r->state_slots,.generation=r->generation,
        .workspace_bytes=r->workspace_bytes,.ple_scratch_bytes=r->ple_scratch_bytes,
        .last_error=r->last_error,.graphs=r->graphs};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_checkpoint_state(
    lie_cuda_qwen4exp_runtime *r,lie_cuda_qwen_state **out,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!out||r->state_slots!=1u||r->sampling_active||r->grammar_pending||
       (r->phase!=LIE_QWEN4EXP_RUNTIME_IDLE&&r->phase!=LIE_QWEN4EXP_RUNTIME_READY))
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp checkpoint requires a retired single-State window");
    *out=r->states[0];return LIE_OK;
}

static lie_status checkpoint_logits(lie_cuda_qwen4exp_runtime *r,
    float *values,size_t count,int restore,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!values||count!=r->vocabulary||r->sampling_active||r->grammar_pending||
       (restore?r->state_slots!=1u||r->phase!=LIE_QWEN4EXP_RUNTIME_IDLE:
        r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||!r->wants_logits)||
       !r->compute.head.logits.data)
        return fail(e,LIE_INVALID,"Qwen4Exp checkpoint logits are not available");
    const size_t stride=r->compute.head.output_f32?sizeof(float):sizeof(uint16_t);
    if(count>SIZE_MAX/stride||r->compute.head.logits.bytes<count*stride)
        return fail(e,LIE_INVALID,"Qwen4Exp checkpoint logits extent mismatch");
    if(r->compute.head.output_f32) {
        s=cuda_ok(cudaMemcpy(restore?r->compute.head.logits.data:values,
            restore?values:r->compute.head.logits.data,count*sizeof(float),
            restore?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost),e);
    } else {
        uint16_t *bf16=malloc(count*sizeof(*bf16));
        if(!bf16)return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp checkpoint logits staging allocation failed");
        if(restore) {
            for(size_t i=0;i<count;++i) {
                uint32_t bits;memcpy(&bits,&values[i],sizeof(bits));
                if(bits&UINT32_C(0xffff)) {free(bf16);
                    return fail(e,LIE_INVALID,"Qwen4Exp checkpoint logits are not exact BF16 values");}
                bf16[i]=(uint16_t)(bits>>16);
            }
        }
        s=cuda_ok(cudaMemcpy(restore?r->compute.head.logits.data:bf16,
            restore?bf16:r->compute.head.logits.data,count*sizeof(*bf16),
            restore?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost),e);
        if(s==LIE_OK&&!restore)for(size_t i=0;i<count;++i) {
            uint32_t bits=(uint32_t)bf16[i]<<16;
            memcpy(&values[i],&bits,sizeof(bits));
        }
        free(bf16);
    }
    if(s!=LIE_OK){r->phase=LIE_QWEN4EXP_RUNTIME_FAILED;return s;}
    if(restore) {
        r->phase=LIE_QWEN4EXP_RUNTIME_READY;r->committed=1u;
        r->wants_logits=1u;r->mode=LIE_CUDA_QMM_PREFILL;
        r->compute_done=1u;
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_checkpoint_logits_read(
    lie_cuda_qwen4exp_runtime *r,float *values,size_t count,lie_error *e) {
    return checkpoint_logits(r,values,count,0,e);
}
lie_status lie_cuda_qwen4exp_runtime_checkpoint_logits_write(
    lie_cuda_qwen4exp_runtime *r,const float *values,size_t count,lie_error *e) {
    return checkpoint_logits(r,(float *)values,count,1,e);
}

static lie_status graph_close(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    if(r->graph_context) {
        lie_status s=lie_cuda_graph_context_abort(r->graph_context,e);
        if(s!=LIE_OK)return s;
        const uint32_t entries=r->graph_cache_slots*2u;
        for(uint32_t i=0;i<entries;++i) {
            s=lie_cuda_graph_capture_close(r->graph_context,
                &r->decode_graphs[i].prefix,e);if(s!=LIE_OK)return s;
            s=lie_cuda_graph_capture_close(r->graph_context,
                &r->decode_graphs[i].suffix,e);if(s!=LIE_OK)return s;
        }
        s=lie_cuda_graph_context_close(&r->graph_context,e);
        if(s!=LIE_OK)return s;
    }
    free(r->decode_graphs);r->decode_graphs=NULL;
    r->active_graph=NULL;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_close(
    lie_cuda_qwen4exp_runtime **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing Qwen4Exp runtime close handle");
    lie_cuda_qwen4exp_runtime *r=*handle;if(!r)return LIE_OK;
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION||
       r->phase==LIE_QWEN4EXP_RUNTIME_PLE_IO||
       r->phase==LIE_QWEN4EXP_RUNTIME_FORWARD||r->has_ple_ticket||
       r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_PLE_ADMISSION||
       r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_PLE_IO||
       r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_FORWARD||
       r->phase==LIE_QWEN4EXP_RUNTIME_COHORT_ACCEPT||
       r->cohort_stage.gather.io.owner)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime still has active SSD or GPU work");
    r->closing=1;
    if(r->sampler) {
        lie_cuda_sampling_streams_status state={0};
        s=lie_cuda_sampling_streams_snapshot(r->sampler,&state,e);if(s!=LIE_OK)return s;
        if(state.phase!=LIE_SAMPLE_STREAMS_IDLE) {
            s=lie_cuda_sampling_streams_abort(r->sampler,e);if(s!=LIE_OK)return s;
        }
    }
    if(r->sampling_completion) {
        if(r->grammar_mask) {
            s=lie_cuda_grammar_mask_abort(r->grammar_mask,e);if(s!=LIE_OK)return s;
            s=lie_cuda_grammar_mask_close(&r->grammar_mask,e);if(s!=LIE_OK)return s;
            r->grammar_pending=0;
        }
        if(r->sampler) {s=lie_cuda_sampling_streams_close(&r->sampler,e);if(s!=LIE_OK)return s;}
        s=lie_cuda_completion_close(&r->sampling_completion,e);if(s!=LIE_OK)return s;
    }
    if(r->ple_pipeline) {
        s=lie_qwen4exp_ple_pipeline_close(&r->ple_pipeline,e);if(s!=LIE_OK)return s;
    }
    if(r->stream) {s=cuda_ok(cudaStreamSynchronize(r->stream),e);if(s!=LIE_OK)return s;}
    s=graph_close(r,e);if(s!=LIE_OK)return s;
    s=qsa_cohort_resources_close(r,e);if(s!=LIE_OK)return s;
    if(r->cohort_gdn_cycle) {
        s=lie_cuda_gdn_cycle_close(&r->cohort_gdn_cycle,e);if(s!=LIE_OK)return s;
    }
    if(r->cohort_gdn_core) {
        s=lie_pending_rows_close(&r->cohort_gdn_core,e);if(s!=LIE_OK)return s;
    }
    if(r->cohort_gdn_arena.data) {
        s=lie_cuda_memory_retire(r->memory,(lie_cache_buffer){
            r->cohort_gdn_arena.data,r->cohort_gdn_arena.bytes},e);
        if(s!=LIE_OK)return s;
        r->cohort_gdn_arena=(lie_cuda_span){0};
    }
    if(r->argmax_scratch.data) {
        s=lie_cuda_memory_retire(r->memory,
            (lie_cache_buffer){r->argmax_scratch.data,r->argmax_scratch.bytes},e);
        if(s!=LIE_OK)return s;
        r->argmax_scratch=(lie_cuda_span){0};
    }
    if(r->argmax_indices.data) {
        s=lie_cuda_memory_retire(r->memory,
            (lie_cache_buffer){r->argmax_indices.data,r->argmax_indices.bytes},e);
        if(s!=LIE_OK)return s;
        r->argmax_indices=(lie_cuda_span){0};
    }
    if(r->argmax_host) {s=cuda_ok(cudaFreeHost(r->argmax_host),e);if(s!=LIE_OK)return s;r->argmax_host=NULL;}
    if(r->workspace) {s=lie_cuda_qwen4exp_workspace_close(&r->workspace,e);if(s!=LIE_OK)return s;}
    for(uint32_t slot=0;slot<r->state_count;++slot) {
        if(r->states[slot]) {
            s=lie_cuda_qwen_state_close(&r->states[slot],e);if(s!=LIE_OK)return s;
        }
    }
    r->state=NULL;free(r->states);r->states=NULL;r->state_count=0;
    for(uint32_t i=1;i<LIE_QWEN4EXP_PLE_PIPELINE_SLOTS;++i) {
        if(r->ple_outputs[i]) {
            s=cuda_ok(cudaFreeHost(r->ple_outputs[i]),e);if(s!=LIE_OK)return s;
            r->ple_outputs[i]=NULL;
        }
    }
    if(r->storage) {s=lie_cuda_qwen4exp_graph_storage_close(&r->storage,e);if(s!=LIE_OK)return s;}
    if(r->memory_pinned) {s=lie_cuda_memory_unpin(r->memory,e);if(s!=LIE_OK)return s;r->memory_pinned=0;}
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    if(r->native_f32_claimed) {
        s=lie_cuda_qwen4exp_weights_native_f32_release(r->weights,r,e);if(s!=LIE_OK)return s;
        r->native_f32_claimed=0u;
    }
#endif
    free(r->row_ids);r->row_ids=NULL;
    free(r->cohort_row_scratch);r->cohort_row_scratch=NULL;
    free(r->ple_scratch);r->ple_scratch=NULL;
    free(r->cohort_stage_scratch);r->cohort_stage_scratch=NULL;
    free(r->decode_graphs);r->decode_graphs=NULL;
    free(r);*handle=NULL;return LIE_OK;
}
