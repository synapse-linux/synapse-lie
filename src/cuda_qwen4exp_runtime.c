/* SPDX-License-Identifier: MIT */
/* C17 owner for the complete original-weight Antirez Qwen4Exp AR window. */
#include "lie/cuda_qwen4exp_runtime.h"
#include "lie/cuda_reduce.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_qwen4exp_runtime {
    pthread_t owner;
    int device;
    const lie_qwen4exp_gguf *model;
    lie_cuda_qwen4exp_weights *weights;
    lie_qwen4exp_ple_table *table;
    lie_io *io;
    lie_cuda_memory *memory;
    lie_cuda_qwen4exp_runtime_options options;
    lie_cuda_qwen_state *state;
    lie_cuda_qwen4exp_graph_storage *storage;
    lie_cuda_qwen4exp_workspace *workspace;
    lie_cuda_qwen4exp_decoder_layer layers[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_recurrent_layer_args recurrent[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_attention_layer_args attention[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_ple_args ple;
    lie_cuda_qwen4exp_compute_args compute;
    lie_cuda_row_reduce_device argmax_device;
    lie_cuda_reduce_sizes argmax_sizes;
    lie_cuda_span argmax_indices,argmax_scratch;
    void *stream,*ple_upload_stream,*ple_upload_event;
    int64_t *argmax_host;
    uint32_t *row_ids;
    size_t row_id_capacity,ple_scratch_bytes;
    void *ple_scratch;
    lie_cuda_qwen4exp_ple_stage_ticket ple_ticket;
    lie_io_result io_result;
    lie_cuda_qwen_state_ticket state_ticket;
    lie_cuda_qwen4exp_runtime_phase phase;
    lie_status pending_error,last_error;
    lie_error pending_diagnostic;
    uint32_t has_ple_ticket,preple_submitted,compute_done,committed,vocabulary,
        memory_pinned,ple_upload_pending;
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
static lie_status drain_ple_upload(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    if(!r->ple_upload_pending)return LIE_OK;
    cudaError_t code=cudaStreamSynchronize((cudaStream_t)r->ple_upload_stream);
    /* Stream synchronization retires every submitted copy even when CUDA
     * reports an asynchronous transfer error, so the pinned gather buffer is
     * no longer borrowed after this call returns. */
    r->ple_upload_pending=0;
    return cuda_ok(code,e);
}
static lie_status poll_ple_upload(lie_cuda_qwen4exp_runtime *r,
    uint32_t *complete,lie_error *e) {
    if(!complete)return fail(e,LIE_INVALID,"Missing Qwen4Exp PLE upload readiness output");
    *complete=0;
    if(!r->ple_upload_pending) {*complete=1;return LIE_OK;}
    cudaError_t code=cudaStreamQuery((cudaStream_t)r->ple_upload_stream);
    if(code==cudaErrorNotReady)return LIE_OK;
    if(code!=cudaSuccess) {
        /* A stream query can report an asynchronous copy error. Synchronize to
         * retire the host-buffer borrow before the failed window releases its
         * gather ticket. */
        (void)cudaStreamSynchronize((cudaStream_t)r->ple_upload_stream);
        r->ple_upload_pending=0;
        return cuda_fail(code,e);
    }
    r->ple_upload_pending=0;*complete=1;return LIE_OK;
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
       o->output_f32>1u||o->reserve_positions>16u||o->reserved[0]||o->reserved[1]||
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

lie_status lie_cuda_qwen4exp_runtime_create(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen4exp_weights *weights,
    lie_qwen4exp_ple_table *table,lie_io *io,lie_cuda_memory *memory,
    const lie_cuda_qwen4exp_runtime_options *o,
    lie_cuda_qwen4exp_runtime **out,lie_error *e) {
    if(!model||!weights||!table||!io||!memory||!o||!out||*out||
       o->abi_version!=LIE_CUDA_QWEN4EXP_RUNTIME_ABI||
       o->struct_bytes!=sizeof(*o)||!lie_io_is_owner(io))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp runtime creation input or I/O owner");
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(model);
    uint64_t id_count=0,id_bytes=0,ple_host_bytes=0;
    lie_status s=storage_sizes(config,o,&id_count,&id_bytes,e);if(s!=LIE_OK)return s;
    if(!mul_u64(id_count,config->ple_dimension,&ple_host_bytes)||
       !mul_u64(ple_host_bytes,sizeof(uint16_t),&ple_host_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE host extent overflows");
    if(ple_host_bytes>SIZE_MAX||id_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE host buffers exceed addressable memory");
    size_t ple_output=0,ple_scratch=0;
    s=lie_qwen4exp_ple_table_gather_layout(table,(uint32_t)id_count,
        &ple_output,&ple_scratch,e);if(s!=LIE_OK)return s;
    uint64_t sample_host_bytes=(!o->output_f32&&config->vocabulary>1u)?
        sizeof(int64_t):0u;
    if(ple_output>ple_host_bytes||sample_host_bytes>o->host_scratch_budget_bytes||
       ple_scratch>o->host_scratch_budget_bytes-sample_host_bytes||
       ple_scratch>SIZE_MAX||id_bytes>SIZE_MAX-ple_scratch)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE and sampling staging exceed their admitted host budget");
    size_t metadata=sizeof(lie_cuda_qwen4exp_runtime);
    if(id_bytes>SIZE_MAX-metadata||ple_scratch>SIZE_MAX-metadata-(size_t)id_bytes||
       metadata+(size_t)id_bytes+ple_scratch>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime metadata exceeds its budget");
    lie_cuda_qwen4exp_weights_state weight_state;
    s=lie_cuda_qwen4exp_weights_snapshot(weights,&weight_state,e);if(s!=LIE_OK)return s;
    if(!weight_state.loaded||weight_state.failed)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime requires fully loaded original weights");

    lie_cuda_qwen_state_options state_options={
        .capacity=o->context_capacity,.max_rows=o->max_rows,.kv_bits=o->kv_bits,
        .device_budget_bytes=o->state_device_budget_bytes,
        .pinned_budget_bytes=o->state_pinned_budget_bytes};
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
            .rows=o->max_rows,.head_rows=1,.kv_bits=o->kv_bits,
            .qsa_tile_rows=qsa_tile,.output_f32=o->output_f32,
            .gdn_launch=o->gdn_launch},
        .device_budget_bytes=o->graph_device_budget_bytes,
        .pinned_budget_bytes=o->graph_pinned_budget_bytes};
    lie_cuda_qwen4exp_graph_storage_sizes graph_sizes;
    s=lie_cuda_qwen4exp_graph_storage_plan(model,&graph_options,&graph_sizes,e);
    if(s!=LIE_OK)return s;
    if(graph_sizes.graph.ple_words_host_bytes<ple_host_bytes)
        return fail(e,LIE_INVALID,"Qwen4Exp graph PLE host plane is smaller than the table gather plan");

    lie_cuda_qwen4exp_runtime *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp runtime metadata");
    r->owner=pthread_self();r->device=-1;r->model=model;r->weights=weights;
    r->table=table;r->io=io;r->memory=memory;r->options=*o;
    r->vocabulary=config->vocabulary;r->row_id_capacity=(size_t)id_count;
    r->ple_scratch_bytes=ple_scratch;r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;
    *out=r;

    s=cuda_ok(cudaGetDevice(&r->device),e);if(s!=LIE_OK)return s;
    if(r->device!=o->gdn_launch.device)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime launch belongs to another CUDA device");
    int sms=0,threads=0;
    s=cuda_ok(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,r->device),e);
    if(s!=LIE_OK)return s;
    s=cuda_ok(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,r->device),e);
    if(s!=LIE_OK)return s;
    if(sms<=0||threads<=0||(uint32_t)sms!=o->gdn_launch.sms)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp runtime reduction device attributes differ from its launch profile");
    r->argmax_device=(lie_cuda_row_reduce_device){(uint32_t)sms,(uint32_t)threads};
    s=lie_cuda_memory_pin(memory,&r->stream,e);if(s!=LIE_OK)return s;
    r->memory_pinned=1;
    cudaStream_t upload_stream=NULL;
    s=cuda_ok(cudaStreamCreateWithFlags(&upload_stream,cudaStreamNonBlocking),e);
    if(s!=LIE_OK)return s;
    r->ple_upload_stream=(void *)upload_stream;
    if(r->ple_upload_stream==r->stream)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp PLE transfer stream aliases the compute stream");
    cudaEvent_t upload_ready=NULL;
    s=cuda_ok(cudaEventCreateWithFlags(&upload_ready,cudaEventDisableTiming),e);
    if(s!=LIE_OK)return s;
    r->ple_upload_event=(void *)upload_ready;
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
    size_t scratch_alloc=0;
    if(!round_up(ple_scratch,64u,&scratch_alloc))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp runtime PLE scratch alignment overflows");
    r->ple_scratch=aligned_alloc(64u,scratch_alloc?scratch_alloc:64u);
    if(!r->ple_scratch)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp runtime PLE scratch");

    s=lie_cuda_qwen4exp_state_create_shared(model,&state_options,
        o->reserve_positions,memory,&r->state,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_graph_storage_create(memory,model,&graph_options,
        &r->storage,e);if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_graph_init_options graph;
    s=lie_cuda_qwen4exp_graph_storage_options_get(r->storage,&graph,e);
    if(s!=LIE_OK)return s;
    if(graph.stream!=r->stream)
        return fail(e,LIE_INVALID,"Qwen4Exp reduction and model graph do not share the ordered CUDA queue");
    s=lie_cuda_qwen4exp_graph_init(model,weights,&graph,r->layers,r->recurrent,
        r->attention,&r->ple,&r->compute,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_decoder_bind_weights(model,weights,r->layers,
        LIE_QWEN4EXP_Q2_LAYERS,&r->ple,e);if(s!=LIE_OK)return s;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_begin(lie_cuda_qwen4exp_runtime *r,
    const int32_t *ids,uint32_t rows,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_IDLE||r->ple_upload_pending||
       !ids||!rows||rows>r->options.max_rows)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime cannot begin another window");
    lie_cuda_qwen_state_status state;
    s=lie_cuda_qwen_state_snapshot(r->state,&state,e);if(s!=LIE_OK)return s;
    if(state.position>r->options.context_capacity||
       rows>r->options.context_capacity-state.position)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp window exceeds admitted model context");
    s=lie_cuda_qwen_state_cache_ensure(r->state,state.position+rows,e);
    if(s!=LIE_OK)return s;

    lie_cuda_qwen4exp_graph_init_options graph;
    s=lie_cuda_qwen4exp_graph_storage_options_get(r->storage,&graph,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_graph_init(r->model,r->weights,&graph,r->layers,
        r->recurrent,r->attention,&r->ple,&r->compute,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_decoder_bind_weights(r->model,r->weights,r->layers,
        LIE_QWEN4EXP_Q2_LAYERS,&r->ple,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_state_begin(r->state,ids,rows,&r->state_ticket,e);
    if(s!=LIE_OK)return s;
    r->generation=r->state_ticket.generation;r->pending_error=LIE_OK;
    memset(&r->pending_diagnostic,0,sizeof(r->pending_diagnostic));
    r->last_error=LIE_OK;r->committed=0;r->compute_done=0;r->preple_submitted=0;
    s=lie_cuda_qwen4exp_compute_bind_state(&r->compute,r->state,
        r->state_ticket,r->layers,LIE_QWEN4EXP_Q2_LAYERS,&r->ple,e);
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);

    lie_cuda_qwen4exp_workspace_layout layout;
    s=lie_cuda_qwen4exp_workspace_decoder_plan(&r->compute.decoder,&layout,e);
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    if(layout.total_bytes>r->options.workspace_device_budget_bytes)
        return cancel_and_seal(r,LIE_RESOURCE_LIMIT,e);
    uint32_t have_workspace=0;
    if(r->workspace) {
        s=lie_cuda_qwen4exp_workspace_require_layout(r->workspace,&layout,e);
        if(s==LIE_OK)have_workspace=1;
        else if(s==LIE_BUFFER_SMALL) {
            s=lie_cuda_qwen4exp_workspace_close(&r->workspace,e);
            if(s!=LIE_OK)return cancel_and_seal(r,s,e);
        } else return cancel_and_seal(r,s,e);
    }
    if(!have_workspace) {
        s=lie_cuda_qwen4exp_workspace_create(r->memory,&layout,
            &r->workspace,e);if(s!=LIE_OK)return cancel_and_seal(r,s,e);
        r->workspace_bytes=layout.total_bytes;
    }
    s=lie_cuda_qwen4exp_workspace_decoder_bind(&r->compute.decoder,
        &r->compute.head.mixer,&r->ple,r->workspace,e);
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    /* Workspace binding replaces the per-layer scratch spans after the first
     * state bind. Refresh aliases borrowed by the final head from the now-bound
     * last-layer FFN before submitting the prefix. The old submit path did this
     * bind after PLE I/O; split scheduling must preserve that alias refresh. */
    s=lie_cuda_qwen4exp_compute_bind_state(&r->compute,r->state,
        r->state_ticket,r->layers,LIE_QWEN4EXP_Q2_LAYERS,&r->ple,e);
    if(s!=LIE_OK)return cancel_and_seal(r,s,e);
    r->phase=LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION;
    s=try_ple_submit(r,e);if(s!=LIE_OK)return s;
    if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION||
       r->phase==LIE_QWEN4EXP_RUNTIME_PLE_IO) {
        s=lie_cuda_qwen4exp_compute_enqueue_before_ple(&r->compute,e);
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

static lie_status release_ple(lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    if(!r->has_ple_ticket)return LIE_OK;
    lie_status s=lie_qwen4exp_ple_table_gather_release(r->io,r->ple_ticket.gather,e);
    if(s==LIE_OK) { r->has_ple_ticket=0;memset(&r->ple_ticket,0,sizeof(r->ple_ticket)); }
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
    if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION) {
        s=try_ple_submit(r,e);if(s!=LIE_OK)return s;
        if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION)return LIE_OK;
    }
    if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_IO) {
        const lie_io_status taken=lie_io_take_ticket(r->io,
            r->ple_ticket.gather.io,&r->io_result);
        if(taken==LIE_IO_WOULD_BLOCK)return LIE_OK;
        s=io_status(taken,e);if(s!=LIE_OK)return s;
        if(r->io_result.status!=LIE_OK||r->io_result.cancelled) {
            r->pending_error=r->io_result.cancelled?LIE_CANCELLED:r->io_result.status;
            if(e) {
                if(r->io_result.error.message[0]) *e=r->io_result.error;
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
            else s=lie_cuda_qwen4exp_compute_bind_ple_stage(&r->compute,r->state,
                r->state_ticket,&r->ple_ticket,&r->io_result,e);
            if(s==LIE_OK)
                s=lie_cuda_qwen4exp_compute_enqueue_ple_upload(&r->compute,
                    r->ple_upload_stream,e);
            if(s==LIE_OK)r->ple_upload_pending=1;
            if(s==LIE_OK)
                s=cuda_ok(cudaEventRecord((cudaEvent_t)r->ple_upload_event,
                    (cudaStream_t)r->ple_upload_stream),e);
            if(s==LIE_OK)
                s=cuda_ok(cudaStreamWaitEvent((cudaStream_t)r->stream,
                    (cudaEvent_t)r->ple_upload_event,0),e);
            if(s==LIE_OK)
                s=lie_cuda_qwen4exp_compute_enqueue_after_ple_upload(
                    &r->compute,e);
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
        if(r->ple_upload_pending) {
            uint32_t upload_complete=0;
            lie_status upload=poll_ple_upload(r,&upload_complete,e);
            if(upload==LIE_OK&&!upload_complete)return LIE_OK;
            if(upload!=LIE_OK&&r->pending_error==LIE_OK) {
                r->pending_error=upload;
                if(e)r->pending_diagnostic=*e;
            }
        }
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

lie_status lie_cuda_qwen4exp_runtime_logits_copy(
    lie_cuda_qwen4exp_runtime *r,void *host_logits,size_t bytes,
    uint32_t *vocabulary,uint32_t *output_f32,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||!host_logits||
       !vocabulary||!output_f32)
        return fail(e,LIE_INVALID,"Qwen4Exp logits are unavailable before accepted completion");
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

lie_status lie_cuda_qwen4exp_runtime_logits_discard(
    lie_cuda_qwen4exp_runtime *r,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed)
        return fail(e,LIE_INVALID,"Qwen4Exp logits cannot be discarded before accepted completion");
    r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;r->committed=0;r->compute_done=0;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_argmax(
    lie_cuda_qwen4exp_runtime *r,int32_t *token,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_QWEN4EXP_RUNTIME_READY||!r->committed||!token||
       (uintptr_t)token%_Alignof(int32_t))
        return fail(e,LIE_INVALID,"Qwen4Exp GPU argmax requires a committed row and aligned token output");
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
        .output_f32=r->options.output_f32,.generation=r->generation,
        .workspace_bytes=r->workspace_bytes,.ple_scratch_bytes=r->ple_scratch_bytes,
        .last_error=r->last_error};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_runtime_close(
    lie_cuda_qwen4exp_runtime **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing Qwen4Exp runtime close handle");
    lie_cuda_qwen4exp_runtime *r=*handle;if(!r)return LIE_OK;
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(r->phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION||
       r->phase==LIE_QWEN4EXP_RUNTIME_PLE_IO||
       r->phase==LIE_QWEN4EXP_RUNTIME_FORWARD||r->has_ple_ticket)
        return fail(e,LIE_INVALID,"Qwen4Exp runtime still has active SSD or GPU work");
    if(r->stream) {s=cuda_ok(cudaStreamSynchronize(r->stream),e);if(s!=LIE_OK)return s;}
    if(r->ple_upload_pending) {
        s=drain_ple_upload(r,e);if(s!=LIE_OK)return s;
    }
    if(r->ple_upload_stream) {
        s=cuda_ok(cudaStreamSynchronize((cudaStream_t)r->ple_upload_stream),e);
        if(s!=LIE_OK)return s;
    }
    if(r->ple_upload_event) {
        s=cuda_ok(cudaEventDestroy((cudaEvent_t)r->ple_upload_event),e);
        if(s!=LIE_OK)return s;
        r->ple_upload_event=NULL;
    }
    if(r->ple_upload_stream) {
        s=cuda_ok(cudaStreamDestroy((cudaStream_t)r->ple_upload_stream),e);
        if(s!=LIE_OK)return s;
        r->ple_upload_stream=NULL;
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
    if(r->state) {s=lie_cuda_qwen_state_close(&r->state,e);if(s!=LIE_OK)return s;}
    if(r->storage) {s=lie_cuda_qwen4exp_graph_storage_close(&r->storage,e);if(s!=LIE_OK)return s;}
    if(r->memory_pinned) {s=lie_cuda_memory_unpin(r->memory,e);if(s!=LIE_OK)return s;r->memory_pinned=0;}
    free(r->row_ids);r->row_ids=NULL;
    free(r->ple_scratch);r->ple_scratch=NULL;
    free(r);*handle=NULL;return LIE_OK;
}
