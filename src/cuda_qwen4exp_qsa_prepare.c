/* SPDX-License-Identifier: MIT */
/* Bind, validate and stage QSA cohort tables before collective forward. */
#include "lie/cuda_qwen4exp_state.h"
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int host_span(const void *p,uint64_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return at&&!(at%alignment)&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-at;
}
static int span_overlap(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return a.bytes&&b.bytes&&(x<y?y-x<a.bytes:x-y<b.bytes);
}

lie_status lie_cuda_qwen4exp_qsa_cohort_prepare(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    lie_cuda_qwen4exp_decoder_layer *layers,uint32_t layer_count,
    lie_cuda_qwen4exp_qsa_cohort_resources *r,lie_error *e) {
    if(!model||!states||!tickets||count<2u||
       count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||!layers||!r||
       (uintptr_t)r%_Alignof(lie_cuda_qwen4exp_qsa_cohort_resources)||
       r->abi_version!=LIE_CUDA_QWEN4EXP_QSA_COHORT_RESOURCES_ABI||
       r->struct_bytes!=sizeof(*r)||
       layer_count!=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA cohort preparation arguments");
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(model);
    if(!profile||!profile->full_attention_layers||profile->full_attention_layers>12u)
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp model has unsupported QSA cohort geometry");
    const uint32_t qsa_count=profile->full_attention_layers;
    if(r->binding_capacity<qsa_count||r->storage_capacity<qsa_count||
       r->segment_capacity<count||r->loan_capacity<(uint64_t)count*qsa_count*6u||
       r->position_capacity<count||r->capacity_capacity<count||
       !host_span(r->bindings,(uint64_t)qsa_count*sizeof(*r->bindings),
           _Alignof(lie_cuda_attn_multi_binding))||
       !host_span(r->storage,(uint64_t)qsa_count*sizeof(*r->storage),
           _Alignof(lie_cuda_attn_multi_storage_binding))||
       !host_span(r->segments,(uint64_t)count*sizeof(*r->segments),
           _Alignof(lie_row_tables_segment))||
       !host_span(r->loans,(uint64_t)count*qsa_count*6u*sizeof(*r->loans),
           _Alignof(lie_row_pointer_loan))||
       !host_span(r->positions,(uint64_t)count*sizeof(*r->positions),
           _Alignof(lie_cuda_span))||
       !host_span(r->capacities,(uint64_t)count*sizeof(*r->capacities),
           _Alignof(uint32_t)))
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp QSA cohort resource arrays are undersized");
    if((uintptr_t)r->bindings%_Alignof(lie_cuda_attn_multi_binding)||
       (uintptr_t)r->storage%_Alignof(lie_cuda_attn_multi_storage_binding)||
       (uintptr_t)r->segments%_Alignof(lie_row_tables_segment)||
       (uintptr_t)r->loans%_Alignof(lie_row_pointer_loan)||
       (uintptr_t)r->positions%_Alignof(lie_cuda_span)||
       (uintptr_t)r->capacities%_Alignof(uint32_t)||
       r->bindings==NULL||r->storage==NULL||r->segments==NULL||r->loans==NULL||
       r->positions==NULL||r->capacities==NULL)
        return fail(e,LIE_INVALID,"Qwen4Exp QSA cohort resource alignment is invalid");
    const uint64_t capacity_bytes=(uint64_t)count*sizeof(uint32_t);
    if(r->host_capacities.data!=r->capacities||
       r->host_capacities.bytes<capacity_bytes)
        return fail(e,LIE_INVALID,"Qwen4Exp QSA capacity upload must use the bound HOST array");
    if(r->device_capacities.bytes<capacity_bytes)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp QSA capacity allocation is undersized");
    /* The owner retains storage for the maximum admitted width. The
     * descriptor and upload borrow the prefix for this cohort only. */
    const lie_cuda_span device_capacities={r->device_capacities.data,capacity_bytes};
    const lie_cuda_span metadata[]={
        {r->bindings,(uint64_t)qsa_count*sizeof(*r->bindings)},
        {r->storage,(uint64_t)qsa_count*sizeof(*r->storage)},
        {r->segments,(uint64_t)count*sizeof(*r->segments)},
        {r->loans,(uint64_t)count*qsa_count*6u*sizeof(*r->loans)},
        {r->positions,(uint64_t)count*sizeof(*r->positions)},
        {r->capacities,capacity_bytes},
        {r->host_ints.data,r->host_ints.bytes},
        {r->host_pointers.data,r->host_pointers.bytes},
        {r->host_capacities.data,r->host_capacities.bytes},
        r->device_ints,r->device_pointers,r->device_capacities};
    const lie_cuda_span owner={r,sizeof(*r)};
    const lie_cuda_span graph={layers,(uint64_t)layer_count*sizeof(*layers)};
    for(uint32_t i=0;i<sizeof(metadata)/sizeof(metadata[0]);++i) {
        if(span_overlap(owner,metadata[i])||span_overlap(graph,metadata[i]))
            return fail(e,LIE_INVALID,"Qwen4Exp QSA resources alias the owner or graph descriptors");
    }

    lie_row_tables_info layout={0};
    lie_status s=lie_cuda_qwen4exp_qsa_cohort_bind_tables(model,states,tickets,
        count,r->bindings,r->binding_capacity,r->storage,r->storage_capacity,
        r->segments,r->segment_capacity,r->loans,r->loan_capacity,r->positions,
        r->position_capacity,r->capacities,r->capacity_capacity,r->host_ints,
        r->host_pointers,r->device_ints,r->device_pointers,device_capacities,
        &layout,e);
    if(s!=LIE_OK)return s;

    lie_cuda_qwen4exp_attention_layer_args *ops[12];
    const lie_cuda_attn_multi_storage_binding *old[12];
    uint32_t ordinal=0;
    for(uint32_t i=0;i<layer_count;++i) {
        const lie_qwen4exp_layer *fact=lie_qwen4exp_gguf_layer(model,i);
        if(!fact)return fail(e,LIE_INVALID,"Qwen4Exp QSA model schedule is incomplete");
        if(fact->kind!=LIE_QWEN4EXP_QSA_ATTENTION)continue;
        if(ordinal>=qsa_count||!layers[i].operation.attention)
            return fail(e,LIE_INVALID,"Qwen4Exp QSA attention descriptor is missing");
        ops[ordinal]=layers[i].operation.attention;
        old[ordinal]=ops[ordinal]->multi_storage;
        ++ordinal;
    }
    if(ordinal!=qsa_count)
        return fail(e,LIE_INVALID,"Qwen4Exp QSA layer count differs from model metadata");
    s=lie_cuda_qwen4exp_qsa_cohort_bind_layers(model,layers,layer_count,
        r->storage,qsa_count,count,e);
    if(s!=LIE_OK)return s;
    lie_cuda_qwen_state_view view;
    s=lie_cuda_qwen_state_borrow(states[0],&view,e);
    if(s!=LIE_OK) {
        for(uint32_t i=0;i<qsa_count;++i)ops[i]->multi_storage=old[i];
        return s;
    }
    s=lie_cuda_qwen4exp_qsa_cohort_upload(r->host_ints,r->host_pointers,
        r->host_capacities,r->device_ints,r->device_pointers,
        device_capacities,&layout,view.stream,e);
    if(s!=LIE_OK) {
        for(uint32_t i=0;i<qsa_count;++i)ops[i]->multi_storage=old[i];
        return s;
    }
    r->layout=layout;
    return LIE_OK;
}
