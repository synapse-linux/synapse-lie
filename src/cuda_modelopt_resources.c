/* SPDX-License-Identifier: MIT */
/* C17 ownership of the pinned TensorFold serial State/Buffer geometry. */
#include "lie/cuda_modelopt_resources.h"
#include "lie/cuda_qwen_cache_prefix.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_modelopt_resources {
    pthread_t owner;
    int device;
    lie_cuda_memory *memory;
    const lie_qwen_modelopt_text_weights *catalogue;
    const lie_cuda_modelopt_text_weights *weights;
    lie_cuda_modelopt_resource_layout layout;
    lie_cuda_qwen_slots *state;
    lie_cuda_qwen_slots_view state_view;
    lie_cuda_qwen_slots *other_state;
    lie_cuda_qwen_slots_view other_state_view;
    lie_cuda_qwen_buffers *buffers[2];
    lie_cuda_qwen_buffers_view buffer_view[2];
    lie_cuda_modelopt_scratch *scratch[2];
    lie_cuda_modelopt_scratch_view scratch_view[2];
    lie_cuda_status_collector *collector;
    lie_cuda_status_collect_args faults;
    lie_cuda_gdn_launch gdn_launch;
    lie_cuda_window_shift_launch shift_launch;
    lie_cuda_modelopt_moe_launches moe_launches;
    void *stream;
    uint32_t position,other_position,other_state_held,serial_selected;
    uint32_t pinned,state_held,buffer_held[2],active,failed,closing;
    uint64_t generation;
};
static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static lie_status add(uint64_t *sum,uint64_t value,lie_error *e) {
    if(value>UINT64_MAX-*sum)return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt resource total overflows");
    *sum+=value;return LIE_OK;
}
static lie_status check(lie_cuda_modelopt_resources *r,uint32_t allow_failed,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing ModelOpt resource owner");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt resources belong to another thread");
    int device;
    cudaError_t code=cudaGetDevice(&device);
    if(code!=cudaSuccess) {
        r->failed=1;
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt resource CUDA device");
    }
    if(device!=r->device)
        return fail(e,LIE_WRONG_OWNER,"ModelOpt resources belong to another CUDA device");
    if(!allow_failed && (r->failed || r->closing))
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt resources are poisoned or closing");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_resources_plan(const lie_qwen_modelopt_text_weights *host,
    const lie_cuda_modelopt_text_weights *weights,
    const lie_cuda_modelopt_resource_options *o,
    lie_cuda_modelopt_resource_layout *out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT || !weights || !o || !out ||
       o->abi_version!=LIE_CUDA_MODELOPT_RESOURCES_ABI || o->struct_bytes!=sizeof(*o) ||
       o->depth>15 || !o->prefill_rows || o->prefill_rows>65535 ||
       !o->capacity || o->capacity>INT32_MAX ||
       !o->max_ends || o->max_ends>16 || o->max_ends>o->prefill_rows ||
       o->compute_major<8 || o->prefill_fp8>1 ||
       !o->device_budget_bytes || !o->pinned_budget_bytes)
        return fail(e,LIE_INVALID,"Invalid ModelOpt serial resource envelope");
    lie_cuda_modelopt_resource_layout l={.options=*o,
        .decode_rows=o->depth+1<8?8:o->depth+1};
    lie_cuda_qwen_slots_options state={.abi_version=LIE_CUDA_QWEN_SLOTS_ABI,
        .struct_bytes=sizeof(state),.slots=1,.depth=l.decode_rows-1,
        .prefill_rows=o->prefill_rows,.capacity=o->capacity,.kv_bits=o->kv_bits,
        .device_budget_bytes=UINT64_MAX,.pinned_budget_bytes=UINT64_MAX,
        .metadata_budget_bytes=UINT64_MAX};
    lie_status s=lie_cuda_qwen_slots_state_plan(cfg,&state,&l.state,e);
    if(s!=LIE_OK)return s;
    for(uint32_t mode=0;mode<2;++mode) {
        uint32_t rows=mode?o->prefill_rows:l.decode_rows;
        lie_cuda_qwen_buffers_options b={.abi_version=LIE_CUDA_QWEN_BUFFERS_ABI,
            .struct_bytes=sizeof(b),.rows=rows,.capacity=o->capacity,
            .prefill=mode,.moe_prefill=mode?2:1,.world=1,
            .head_vocab=cfg->vocab,.device_budget_bytes=UINT64_MAX,
            .pinned_budget_bytes=UINT64_MAX,.metadata_budget_bytes=UINT64_MAX};
        lie_cuda_qwen_buffers_layout *bl=mode?&l.prefill:&l.decode;
        s=lie_cuda_qwen_buffers_plan(cfg,&b,bl,e);if(s!=LIE_OK)return s;
        lie_cuda_modelopt_scratch_options work={
            .abi_version=LIE_CUDA_MODELOPT_SCRATCH_ABI,
            .struct_bytes=sizeof(work),.rows=rows,
            .max_ends=mode?o->max_ends:(o->max_ends<rows?o->max_ends:rows),
            .prefill=mode,.moe_prefill=mode?2:1,
            .compute_major=o->compute_major,
            /* Decode still runs shared MoE faces with moe_prefill=1. The
             * original process-wide prompt precision applies there too. */
            .prefill_fp8=o->prefill_fp8,
            .device_budget_bytes=UINT64_MAX};
        s=lie_cuda_modelopt_scratch_plan(host,weights,&work,
            mode?&l.prefill_scratch:&l.decode_scratch,e);
        if(s!=LIE_OK)return s;
        s=add(&l.device_bytes,bl->device_allocation_bytes,e);if(s!=LIE_OK)return s;
        s=add(&l.pinned_bytes,bl->pinned_bytes,e);if(s!=LIE_OK)return s;
        s=add(&l.device_bytes,mode?l.prefill_scratch.total_bytes:l.decode_scratch.total_bytes,e);
        if(s!=LIE_OK)return s;
    }
    /* The second State is lazy, as in Engine.twin(), but must fit the same
     * admitted peak budget before either State is exposed to a client. */
    s=add(&l.device_bytes,l.state.admitted_device_bytes,e);if(s!=LIE_OK)return s;
    s=add(&l.device_bytes,l.state.admitted_device_bytes,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_faults_capacity(host,&l.fault_capacity,e);if(s!=LIE_OK)return s;
    uint64_t device=0,pinned=0;
    s=lie_cuda_status_collector_plan(l.fault_capacity,&device,&pinned,e);
    if(s!=LIE_OK)return s;
    s=add(&l.device_bytes,device,e);if(s!=LIE_OK)return s;
    s=add(&l.pinned_bytes,pinned,e);if(s!=LIE_OK)return s;
    if(l.device_bytes>o->device_budget_bytes || l.pinned_bytes>o->pinned_budget_bytes ||
       l.device_bytes>SIZE_MAX || l.pinned_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt serial resources exceed admitted budgets");
    *out=l;return LIE_OK;
}
lie_status lie_cuda_modelopt_resources_create(const lie_qwen_modelopt_text_weights *host,
    const lie_cuda_modelopt_text_weights *weights,lie_cuda_memory *memory,
    const lie_cuda_modelopt_resource_options *o,
    lie_cuda_modelopt_resources **out,lie_error *e) {
    if(!memory || !out || *out)
        return fail(e,LIE_INVALID,"Invalid ModelOpt resource parent or destination");
    lie_cuda_modelopt_resource_layout layout;
    lie_status s=lie_cuda_modelopt_resources_plan(host,weights,o,&layout,e);
    if(s!=LIE_OK)return s;
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt resource CUDA device");
    lie_cuda_modelopt_resources *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt resource owner");
    *out=r;r->owner=pthread_self();r->device=device;r->memory=memory;
    r->catalogue=host;r->weights=weights;
    r->layout=layout;r->failed=1;
    s=lie_cuda_memory_pin(memory,&r->stream,e);if(s!=LIE_OK)return s;
    r->pinned=1;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    for(uint32_t mode=0;mode<2;++mode) {
        const lie_cuda_qwen_buffers_options *bo=mode?&layout.prefill.options:&layout.decode.options;
        s=lie_cuda_qwen_buffers_create(cfg,bo,memory,&r->buffers[mode],e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_qwen_buffers_hold(r->buffers[mode],&r->buffer_view[mode],e);
        if(s!=LIE_OK)return s;
        r->buffer_held[mode]=1;
        if(r->buffer_view[mode].stream!=r->stream)
            return fail(e,LIE_INVALID,"ModelOpt Buffer queue differs from resource queue");
    }
    s=lie_cuda_qwen_slots_state_create(cfg,&layout.state.options,memory,&r->state,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_slots_hold(r->state,&r->state_view,e);if(s!=LIE_OK)return s;
    r->state_held=1;
    if(r->state_view.stream!=r->stream || !r->state_view.states ||
       !r->state_view.states->cur ||
       (cfg->ple_count && !r->state_view.states->history))
        return fail(e,LIE_INVALID,"ModelOpt State differs from resource queue");
    for(uint32_t mode=0;mode<2;++mode) {
        const lie_cuda_modelopt_scratch_options *so=mode?
            &layout.prefill_scratch.options:&layout.decode_scratch.options;
        s=lie_cuda_modelopt_scratch_create(host,weights,so,memory,&r->scratch[mode],e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_modelopt_scratch_borrow(r->scratch[mode],&r->scratch_view[mode],e);
        if(s!=LIE_OK)return s;
        if(r->scratch_view[mode].stream!=r->stream)
            return fail(e,LIE_INVALID,"ModelOpt scratch queue differs from resource queue");
    }
    uint64_t device_bytes=0,pinned_bytes=0;
    s=lie_cuda_status_collector_plan(layout.fault_capacity,&device_bytes,&pinned_bytes,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_status_collector_create(memory,layout.fault_capacity,device_bytes,
        &r->collector,e);if(s!=LIE_OK)return s;
    s=lie_cuda_status_collector_borrow(r->collector,&r->faults,e);
    if(s!=LIE_OK)return s;
    if(r->faults.stream!=r->stream)
        return fail(e,LIE_INVALID,"ModelOpt fault collector queue differs from resource queue");
    lie_kernel_setup *setup=NULL;
    s=lie_cuda_memory_kernel_setup(memory,&setup,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_prepare(&r->gdn_launch,e);if(s!=LIE_OK)return s;
    s=lie_cuda_window_shift_prepare(&r->shift_launch,e);if(s!=LIE_OK)return s;
    s=lie_cuda_experts_prepare_shared(setup,&r->moe_launches.route,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_nvfp4_expert_prepare(&r->moe_launches.numerical,e);
    if(s!=LIE_OK)return s;
    r->failed=0;return LIE_OK;
}
static void swap_state(lie_cuda_modelopt_resources *r) {
    lie_cuda_qwen_slots *owner=r->state;
    lie_cuda_qwen_slots_view view=r->state_view;
    uint32_t position=r->position;
    r->state=r->other_state;r->state_view=r->other_state_view;
    r->position=r->other_position;
    r->other_state=owner;r->other_state_view=view;
    r->other_position=position;
    uint32_t held=r->state_held;
    r->state_held=r->other_state_held;r->other_state_held=held;
    r->serial_selected=!r->serial_selected;
}
lie_status lie_cuda_modelopt_resources_select_serial(lie_cuda_modelopt_resources *r,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->active || r->serial_selected)
        return fail(e,LIE_INVALID,"ModelOpt serial State selection needs idle primary resources");
    if(!r->other_state) {
        const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->catalogue);
        s=lie_cuda_qwen_slots_state_create(cfg,&r->layout.state.options,
            r->memory,&r->other_state,e);
        if(s!=LIE_OK) {r->failed=1;return s;}
        s=lie_cuda_qwen_slots_hold(r->other_state,&r->other_state_view,e);
        if(s!=LIE_OK) {r->failed=1;return s;}
        r->other_state_held=1;
        if(r->other_state_view.stream!=r->stream ||
           !r->other_state_view.states || !r->other_state_view.states->cur ||
           (cfg->ple_count && !r->other_state_view.states->history)) {
            r->failed=1;
            return fail(e,LIE_INVALID,"ModelOpt serial State differs from resource queue");
        }
    }
    swap_state(r);return LIE_OK;
}
lie_status lie_cuda_modelopt_resources_select_primary(lie_cuda_modelopt_resources *r,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->active || !r->serial_selected)
        return fail(e,LIE_INVALID,"ModelOpt primary State selection needs idle serial resources");
    swap_state(r);return LIE_OK;
}
lie_status lie_cuda_modelopt_resources_borrow(lie_cuda_modelopt_resources *r,
    lie_cuda_modelopt_resource_view *out,lie_cuda_modelopt_resource_ticket *ticket,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!out || !ticket || r->active || r->generation==UINT64_MAX ||
       r->state_view.stream!=r->stream || !r->faults.host_result)
        return fail(e,LIE_INVALID,"ModelOpt resources already borrowed or incomplete");
    *out=(lie_cuda_modelopt_resource_view){.layout=&r->layout,
        .catalogue=r->catalogue,
        .state_layout=&r->state_view.layout->state,
        .state=r->state_view.states,.buffers={r->buffer_view[0],r->buffer_view[1]},
        .scratch={r->scratch_view[0],r->scratch_view[1]},
        .faults=&r->faults,.position=&r->position,.stream=r->stream};
    ++r->generation;r->active=1;
    *ticket=(lie_cuda_modelopt_resource_ticket){r,r->generation};return LIE_OK;
}
lie_status lie_cuda_modelopt_resources_retire(lie_cuda_modelopt_resources *r,
    lie_cuda_modelopt_resource_ticket ticket,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!r->active || ticket.owner!=r || !ticket.generation ||
       ticket.generation!=r->generation)
        return fail(e,LIE_INVALID,"ModelOpt resource ticket is stale or not borrowed");
    r->active=0;return LIE_OK;
}
static lie_status zero_state(lie_cuda_modelopt_resources *r,lie_cuda_span span,
    lie_error *e) {
    if(!span.bytes)return LIE_OK;
    if(!span.data || span.bytes>SIZE_MAX)
        return fail(e,LIE_INVALID,"ModelOpt reset State tensor is incomplete");
    cudaError_t code=cudaMemsetAsync(span.data,0,(size_t)span.bytes,
        (cudaStream_t)r->stream);
    if(code!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt State reset CUDA enqueue failed");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_resources_reset(lie_cuda_modelopt_resources *r,
    lie_cuda_modelopt_resource_ticket ticket,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!r->active || ticket.owner!=r || !ticket.generation ||
       ticket.generation!=r->generation || !r->state_view.states ||
       !r->state_view.layout)
        return fail(e,LIE_INVALID,"ModelOpt reset requires the active State ticket");
    const lie_cuda_qwen_slot_view *v=r->state_view.states;
    const lie_cuda_qwen_slot_layout *layout=&r->state_view.layout->state;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->catalogue);
    if(!cfg || !v->cur || (layout->history_rows && !v->history))
        return fail(e,LIE_INVALID,"ModelOpt reset State metadata is incomplete");
    lie_cuda_span spans[]={v->conv,v->rec,v->ple_tail,v->pos,
        v->rope_delta,v->mtp_pos};
    for(size_t i=0;i<sizeof(spans)/sizeof(*spans);++i) {
        s=zero_state(r,spans[i],e);
        if(s!=LIE_OK) {r->failed=1;return s;}
    }
    for(uint32_t i=0;i<layout->linear_layers;++i)v->cur[i]=0;
    for(uint32_t i=0;i<layout->history_rows;++i)v->history[i]=cfg->ple_eos;
    r->position=0;
    return LIE_OK;
}
static lie_status copy_state(lie_cuda_modelopt_resources *r,lie_cuda_span dst,
    lie_cuda_span src,uint64_t bytes,lie_error *e) {
    if(!bytes)return LIE_OK;
    if(!dst.data || !src.data || bytes>dst.bytes || bytes>src.bytes ||
       bytes>SIZE_MAX)return fail(e,LIE_INVALID,"ModelOpt restored State span is incomplete");
    cudaError_t code=cudaMemcpyAsync(dst.data,src.data,(size_t)bytes,
        cudaMemcpyDeviceToDevice,(cudaStream_t)r->stream);
    if(code!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt State restore CUDA copy failed");
    return LIE_OK;
}
static int state_overlap(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    if(!x || !y || !a.bytes || !b.bytes)return 0;
    return x<=y?y-x<a.bytes:x-y<b.bytes;
}
lie_status lie_cuda_modelopt_resources_restore(lie_cuda_modelopt_resources *r,
    lie_cuda_modelopt_resource_ticket ticket,
    const lie_cuda_modelopt_kept_point *point,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    const lie_cuda_qwen_slot_view *state=r->state_view.states;
    const lie_cuda_qwen_slot_layout *layout=r->state_view.layout?
        &r->state_view.layout->state:NULL;
    if(!r->active || ticket.owner!=r || !ticket.generation ||
       ticket.generation!=r->generation || !point ||
       point->abi_version!=LIE_CUDA_MODELOPT_KEPT_ABI ||
       point->struct_bytes!=sizeof(*point) || !layout || !state ||
       !point->position || point->position>r->layout.options.capacity ||
       point->history_rows!=layout->history_rows ||
       point->history_capacity<point->history_rows ||
       (layout->history_rows && (!point->history || !state->history)) ||
       (layout->history_rows && point->history==state->history) ||
       !state->cur || point->recurrent.bytes<state->rec.bytes/2 ||
       point->convolution.bytes<state->conv.bytes ||
       point->ple_tail.bytes<state->ple_tail.bytes ||
       (state->rec.bytes && (!state->rec.data || !point->recurrent.data)) ||
       (state->conv.bytes && (!state->conv.data || !point->convolution.data)) ||
       (state->ple_tail.bytes && (!state->ple_tail.data || !point->ple_tail.data)))
        return fail(e,LIE_INVALID,"Invalid ModelOpt retained State restore");
    lie_cuda_span kept[]={
        {point->recurrent.data,state->rec.bytes/2},
        {point->convolution.data,state->conv.bytes},
        {point->ple_tail.data,state->ple_tail.bytes}};
    lie_cuda_span live[]={state->rec,state->conv,state->ple_tail};
    for(unsigned i=0;i<3;++i) {
        for(unsigned j=0;j<i;++j)if(state_overlap(kept[i],kept[j]))
            return fail(e,LIE_INVALID,"ModelOpt retained State tensors overlap");
        for(unsigned j=0;j<3;++j)if(state_overlap(kept[i],live[j]))
            return fail(e,LIE_INVALID,"ModelOpt retained snapshot aliases live State");
    }
    lie_cuda_span bank0={state->rec.data,state->rec.bytes/2};
    s=copy_state(r,bank0,point->recurrent,bank0.bytes,e);
    if(s!=LIE_OK) {r->failed=1;return s;}
    s=copy_state(r,state->conv,point->convolution,state->conv.bytes,e);
    if(s!=LIE_OK) {r->failed=1;return s;}
    s=copy_state(r,state->ple_tail,point->ple_tail,state->ple_tail.bytes,e);
    if(s!=LIE_OK) {r->failed=1;return s;}
    s=lie_cuda_scalar_u32_enqueue(state->pos,point->position,r->stream,e);
    if(s!=LIE_OK) {r->failed=1;return s;}
    s=zero_state(r,state->rope_delta,e);
    if(s!=LIE_OK) {r->failed=1;return s;}
    s=zero_state(r,state->mtp_pos,e);
    if(s!=LIE_OK) {r->failed=1;return s;}
    for(uint32_t i=0;i<layout->linear_layers;++i)state->cur[i]=0;
    if(layout->history_rows)
        memcpy(state->history,point->history,(size_t)layout->history_rows*8);
    r->position=point->position;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_resources_copy_prefix(
    lie_cuda_modelopt_resources *destination,
    lie_cuda_modelopt_resource_ticket destination_ticket,
    lie_cuda_modelopt_resources *source,
    lie_cuda_modelopt_resource_ticket source_ticket,
    const lie_cuda_modelopt_kept_point *point,lie_error *e) {
    lie_status s=check(destination,0,e);if(s!=LIE_OK)return s;
    s=check(source,0,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *cfg=
        lie_qwen_modelopt_text_weights_config(source->catalogue);
    if(destination==source || !point || !cfg || !cfg->index_ratio ||
       !source->active || !destination->active ||
       source_ticket.owner!=source ||
       source_ticket.generation!=source->generation ||
       destination_ticket.owner!=destination ||
       destination_ticket.generation!=destination->generation ||
       !source_ticket.generation || !destination_ticket.generation ||
       destination->memory!=source->memory ||
       destination->stream!=source->stream ||
       destination->catalogue!=source->catalogue ||
       destination->weights!=source->weights ||
       destination->layout.options.kv_bits!=source->layout.options.kv_bits ||
       !point->position || point->position>source->position ||
       point->position>destination->layout.options.capacity ||
       !source->faults.host_result || *source->faults.host_result ||
       !source->state_view.layout || !destination->state_view.layout ||
       !source->state_view.states || !destination->state_view.states)
        return fail(e,LIE_INVALID,"ModelOpt prefix copy needs distinct compatible active States");
    lie_cuda_qwen_cache_prefix_args args={
        .abi_version=LIE_CUDA_QWEN_CACHE_PREFIX_ABI,
        .struct_bytes=sizeof(args),
        .position=point->position,.index_ratio=cfg->index_ratio,
        .source_position=source->position,
        .destination_capacity=destination->layout.options.capacity,
        .source_layout=&source->state_view.layout->state,
        .destination_layout=&destination->state_view.layout->state,
        .source=source->state_view.states,
        .destination=destination->state_view.states,
        .stream=destination->stream};
    s=lie_cuda_qwen_cache_prefix_enqueue(&args,e);
    if(s!=LIE_OK) {
        if(s==LIE_BACKEND_FAILED)destination->failed=1;
        return s;
    }
    s=lie_cuda_modelopt_resources_restore(destination,destination_ticket,point,e);
    if(s!=LIE_OK)destination->failed=1;
    return s;
}
lie_status lie_cuda_modelopt_resources_step(lie_cuda_modelopt_resources *r,
    lie_cuda_modelopt_resource_ticket ticket,const lie_cuda_modelopt_window *w,
    lie_cuda_modelopt_serial_bind *bind,lie_cuda_modelopt_step_args *step,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->catalogue);
    if(!r->active || ticket.owner!=r || !ticket.generation ||
       ticket.generation!=r->generation || !w || !bind || !step ||
       !cfg || w->prefill>1 || !w->rows || w->keep>w->rows ||
       (w->prefill && w->keep!=w->rows) || !w->tokens ||
       (w->cut_row && (!w->prefill || w->cut_row>=w->rows ||
                      !w->cut_rec.data || !w->cut_conv.data)) ||
       (!w->cut_row && (w->cut_rec.data || w->cut_conv.data)) ||
       !w->layers || w->layer_capacity<cfg->layers ||
       (cfg->ple_count && !w->tables))
        return fail(e,LIE_INVALID,"Incomplete ModelOpt resource step window");
    uint32_t mode=w->prefill;
    const lie_cuda_qwen_buffers_view *buffers=&r->buffer_view[mode];
    const lie_cuda_modelopt_scratch_view *scratch=&r->scratch_view[mode];
    if(w->rows>buffers->layout->options.rows ||
       r->position>r->layout.options.capacity ||
       w->rows>r->layout.options.capacity-r->position ||
       w->end_count>scratch->layout->options.max_ends ||
       (mode && w->end_count>1 && w->end_count>16) ||
       (!mode && w->end_count) || w->logits>1)
        return fail(e,LIE_INVALID,"ModelOpt window exceeds owned State or Buffer geometry");
    *bind=(lie_cuda_modelopt_serial_bind){
        .state_layout=&r->state_view.layout->state,
        .state=r->state_view.states,.cur=r->state_view.states->cur,
        .buffers=buffers,.scratch=scratch,
        .gdn_launch=&r->gdn_launch,.shift_launch=&r->shift_launch,
        .moe_launches=&r->moe_launches,.rows=w->rows,
        .position=r->position,.context=w->context,
        .kv_bits=r->layout.options.kv_bits,
        .end_count=w->end_count,.last=w->last,.logits=w->logits,
        .cut_row=w->cut_row,.cut_rec=w->cut_rec,.cut_conv=w->cut_conv};
    *step=(lie_cuda_modelopt_step_args){
        .abi_version=LIE_CUDA_MODELOPT_STEP_ABI,.struct_bytes=sizeof(*step),
        .catalogue=r->catalogue,.weights=r->weights,.tables=w->tables,
        .ple_count=cfg->ple_count,.tokens=w->tokens,.resources=bind,
        .layers=w->layers,.layer_capacity=w->layer_capacity,
        .faults=&r->faults,
        .commit={.abi_version=LIE_CUDA_MODELOPT_COMMIT_ABI,
            .struct_bytes=sizeof(lie_cuda_modelopt_commit_args),
            .layout=&r->state_view.layout->state,
            .state=r->state_view.states,.buffers=buffers,
            .shift_launch=r->shift_launch,.cur=r->state_view.states->cur,
            .position=&r->position,.history=r->state_view.states->history,
            .tokens=w->tokens,.keep=w->keep}};
    return LIE_OK;
}
lie_status lie_cuda_modelopt_resources_close(lie_cuda_modelopt_resources **out,
    lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt resource close destination");
    lie_cuda_modelopt_resources *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(r->active)return fail(e,LIE_INVALID,"ModelOpt resource window is still borrowed");
    r->closing=1;
    s=lie_cuda_status_collector_close(&r->collector,e);if(s!=LIE_OK)return s;
    for(uint32_t mode=2;mode--;) {
        s=lie_cuda_modelopt_scratch_close(&r->scratch[mode],e);if(s!=LIE_OK)return s;
    }
    if(r->state_held) {
        s=lie_cuda_qwen_slots_release(r->state,e);if(s!=LIE_OK)return s;
        r->state_held=0;
    }
    s=lie_cuda_qwen_slots_close(&r->state,e);if(s!=LIE_OK)return s;
    if(r->other_state_held) {
        s=lie_cuda_qwen_slots_release(r->other_state,e);if(s!=LIE_OK)return s;
        r->other_state_held=0;
    }
    s=lie_cuda_qwen_slots_close(&r->other_state,e);if(s!=LIE_OK)return s;
    for(uint32_t mode=2;mode--;) {
        if(r->buffer_held[mode]) {
            s=lie_cuda_qwen_buffers_release(r->buffers[mode],e);if(s!=LIE_OK)return s;
            r->buffer_held[mode]=0;
        }
        s=lie_cuda_qwen_buffers_close(&r->buffers[mode],e);if(s!=LIE_OK)return s;
    }
    if(r->pinned) {
        s=lie_cuda_memory_unpin(r->memory,e);if(s!=LIE_OK)return s;
        r->pinned=0;
    }
    free(r);*out=NULL;return LIE_OK;
}
