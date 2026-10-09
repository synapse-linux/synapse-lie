/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/engine.py and weights.py startup order at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * The shared memory, I/O and reactive ownership contracts are LIE C17. */
#include "lie/cuda_modelopt_model.h"
#include "cuda_modelopt_sampling_internal.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct lie_cuda_modelopt_model {
    pthread_t owner;
    int device;
    const lie_qwen_modelopt_text_weights *catalogue;
    lie_cuda_memory *memory;
    lie_io *direct;
    lie_wake *wake;
    lie_cuda_modelopt_model_options options;
    lie_qwen_ple_weights **bindings;
    lie_qwen_ple_pipeline *tables;
    lie_cuda_modelopt_cold *cold;
    lie_cuda_modelopt_resources *resources;
    lie_cuda_modelopt_resource_ticket resource_setup_ticket;
    lie_cuda_completion *completion;
    lie_cuda_completion_ticket init_ticket;
    lie_cuda_modelopt_decode *decode;
    lie_cuda_modelopt_prefill *prefill;
    lie_cuda_modelopt_decode *serial_decode;
    lie_cuda_modelopt_prefill *serial_prefill;
    lie_cuda_modelopt_serial *serial;
    lie_cuda_modelopt_model_phase phase;
    lie_cuda_modelopt_warm_phase warm_phase;
    int32_t *warm_tokens;
    uint32_t warm_rows;
    uint32_t binding_count,tables_pinned,resource_setup_held;
    uint32_t table_reads_ready,resources_ready,decode_ready,prefill_ready,serial_ready;
    uint32_t decode_borrowed,prefill_borrowed,serial_borrowed,failed;
};
static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static lie_status check(lie_cuda_modelopt_model *r,uint32_t allow_failed,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing ModelOpt model owner");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt model belongs to another thread");
    int device;
    cudaError_t code=cudaGetDevice(&device);
    if(code!=cudaSuccess) {
        r->failed=1;r->phase=LIE_MODELOPT_MODEL_FAILED;
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt model CUDA device");
    }
    if(device!=r->device)
        return fail(e,LIE_WRONG_OWNER,"ModelOpt model belongs to another CUDA device");
    if(!allow_failed && r->failed)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt model is poisoned");
    return LIE_OK;
}
static lie_status poison(lie_cuda_modelopt_model *r,lie_status status) {
    r->failed=1;r->phase=LIE_MODELOPT_MODEL_FAILED;return status;
}
lie_status lie_cuda_modelopt_model_create(const lie_qwen_modelopt_text_weights *catalogue,
    lie_cuda_memory *memory,lie_io *direct,lie_wake *wake,
    const lie_cuda_modelopt_model_options *o,lie_cuda_modelopt_model **out,
    lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(catalogue);
    uint32_t decode_rows=o && o->resources.depth<=15?
        (o->resources.depth+1<8?8:o->resources.depth+1):0;
    uint32_t max_rows=o && o->resources.prefill_rows>decode_rows?
        o->resources.prefill_rows:decode_rows;
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       !memory || !wake || !o || !out || *out ||
       o->abi_version!=LIE_CUDA_MODELOPT_MODEL_ABI || o->struct_bytes!=sizeof(*o) ||
       !o->metadata_budget_bytes || o->resources.depth>15 ||
       !o->prefill.kept_device_budget_bytes ||
       o->cold.prefill_fp8!=o->resources.prefill_fp8 ||
       !lie_modelopt_sampling_equal(&o->prefill.sampling,&o->decode.sampling) ||
       o->lock_tables>1 ||
       (o->table_storage!=LIE_QWEN_PLE_MAPPED && o->table_storage!=LIE_QWEN_PLE_SSD) ||
       (o->table_storage==LIE_QWEN_PLE_SSD && o->lock_tables) ||
       (cfg->ple_count && (!direct ||
           (o->table_storage==LIE_QWEN_PLE_MAPPED && !o->table_startup_budget_bytes) ||
           o->tables.max_rows<max_rows || !o->tables.slots)) ||
       (o->lock_tables && (!cfg->ple_count ||
           o->lock_budget_bytes<o->total_estimate_bytes)))
        return fail(e,LIE_INVALID,"Invalid ModelOpt model startup envelope");
    uint64_t metadata=sizeof(lie_cuda_modelopt_model)+
        (uint64_t)cfg->ple_count*sizeof(lie_qwen_ple_weights *);
    if(metadata>o->metadata_budget_bytes || metadata>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt model metadata exceeds budget");
    int device;
    if(cudaGetDevice(&device)!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt model CUDA device");
    lie_cuda_modelopt_model *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt model owner");
    *out=r;r->owner=pthread_self();r->device=device;
    r->catalogue=catalogue;r->memory=memory;r->direct=direct;r->wake=wake;
    r->options=*o;r->failed=1;r->phase=LIE_MODELOPT_MODEL_FAILED;
    lie_status s=LIE_OK;
    if(cfg->ple_count) {
        r->bindings=calloc(cfg->ple_count,sizeof(*r->bindings));
        if(!r->bindings)
            return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt table bindings");
        const lie_weight_index *index=lie_qwen_modelopt_text_weights_index(catalogue);
        for(uint32_t i=0;i<cfg->ple_count;++i) {
            const lie_qwen_modelopt_ple_view *view=lie_qwen_modelopt_text_weights_ple(catalogue,i);
            s=lie_qwen_ple_weights_open_modelopt(index,view,&r->bindings[i],e);
            if(s!=LIE_OK)return s;
            ++r->binding_count;
        }
        s=lie_qwen_ple_pipeline_create_modelopt_deferred_storage(catalogue,
            (const lie_qwen_ple_weights *const *)r->bindings,direct,wake,
            &o->tables,o->table_storage,&r->tables,e);
        if(s!=LIE_OK)return s;
        s=lie_qwen_ple_pipeline_startup_enable(r->tables,
            o->table_startup_budget_bytes,e);
        if(s!=LIE_OK)return s;
    }
    s=lie_cuda_modelopt_cold_create(catalogue,memory,wake,&o->cold,NULL,
        &r->cold,e);if(s!=LIE_OK)return s;
    if(r->tables) {
        s=lie_cuda_modelopt_cold_attach_tables(r->cold,r->tables,
            r->bindings,e);if(s!=LIE_OK)return s;
    }
    s=lie_cuda_modelopt_cold_load(r->cold,e);if(s!=LIE_OK)return s;
    r->failed=0;r->phase=LIE_MODELOPT_MODEL_TABLES;return LIE_OK;
}
static lie_status resources_start(lie_cuda_modelopt_model *r,lie_error *e) {
    const lie_cuda_modelopt_text_weights *weights=lie_cuda_modelopt_cold_weights(r->cold);
    if(!weights)
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt cold weights are not ready");
    lie_status s=lie_cuda_modelopt_resources_create(r->catalogue,weights,
        r->memory,&r->options.resources,&r->resources,e);
    if(s!=LIE_OK)return s;
    r->resources_ready=1;
    if(r->tables) {
        if(r->options.lock_tables) {
            s=lie_qwen_ple_pipeline_startup_lock(r->tables,
                r->options.lock_budget_bytes,r->options.total_estimate_bytes,e);
            if(s!=LIE_OK)return s;
        }
        uint32_t rows=r->options.resources.prefill_rows;
        uint32_t decode=r->options.resources.depth+1<8?8:r->options.resources.depth+1;
        if(decode>rows)rows=decode;
        s=lie_qwen_ple_pipeline_pin_modelopt(r->tables,r->catalogue,
            r->direct,rows,e);
        if(s!=LIE_OK)return s;
        r->tables_pinned=1;
    }
    lie_cuda_modelopt_resource_view view;
    s=lie_cuda_modelopt_resources_borrow(r->resources,&view,
        &r->resource_setup_ticket,e);
    if(s!=LIE_OK)return s;
    r->resource_setup_held=1;
    s=lie_cuda_completion_create(view.stream,&r->options.completion_wake,
        &r->completion,e);
    lie_status release=lie_cuda_modelopt_resources_retire(r->resources,
        r->resource_setup_ticket,e);
    if(release==LIE_OK)r->resource_setup_held=0;
    if(s!=LIE_OK)return s;
    if(release!=LIE_OK)return release;
    s=lie_cuda_completion_arm(r->completion,&r->init_ticket,e);
    if(s!=LIE_OK)return s;
    r->phase=LIE_MODELOPT_MODEL_INIT_GPU;return LIE_OK;
}
lie_status lie_cuda_modelopt_model_advance(lie_cuda_modelopt_model *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!ready)return fail(e,LIE_INVALID,"Missing ModelOpt model readiness output");
    *ready=0;
    if(r->phase==LIE_MODELOPT_MODEL_TABLES) {
        if(r->tables) {
            uint32_t done=0;
            s=lie_qwen_ple_pipeline_startup_poll(r->tables,&done,e);
            if(s!=LIE_OK)return poison(r,s);
            if(!done)return LIE_OK;
            s=lie_qwen_ple_pipeline_startup_ready(r->tables,e);
            if(s!=LIE_OK)return poison(r,s);
        }
        r->table_reads_ready=1;
        s=resources_start(r,e);return s==LIE_OK?s:poison(r,s);
    }
    if(r->phase==LIE_MODELOPT_MODEL_INIT_GPU) {
        uint32_t done=0;
        s=lie_cuda_completion_observe(r->completion,r->init_ticket,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_completion_retire(r->completion,r->init_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->init_ticket=(lie_cuda_completion_ticket){0};
        s=lie_cuda_modelopt_decode_create(r->resources,r->memory,
            r->completion,r->tables,&r->options.decode,&r->decode,e);
        if(s!=LIE_OK)return poison(r,s);
        r->decode_ready=1;
        s=lie_cuda_modelopt_prefill_create(r->resources,r->memory,
            r->completion,r->tables,&r->options.prefill,&r->prefill,e);
        if(s!=LIE_OK)return poison(r,s);
        r->prefill_ready=1;
        lie_cuda_modelopt_decode_options eager=r->options.decode;
        eager.disable_graphs=1;
        s=lie_cuda_modelopt_decode_create(r->resources,r->memory,
            r->completion,r->tables,&eager,&r->serial_decode,e);
        if(s!=LIE_OK)return poison(r,s);
        s=lie_cuda_modelopt_prefill_create(r->resources,r->memory,
            r->completion,r->tables,&r->options.prefill,&r->serial_prefill,e);
        if(s!=LIE_OK)return poison(r,s);
        s=lie_cuda_modelopt_serial_create(r->resources,r->serial_prefill,
            r->serial_decode,&r->options.prefill.sampling,&r->serial,e);
        if(s!=LIE_OK)return poison(r,s);
        r->serial_ready=1;r->phase=LIE_MODELOPT_MODEL_READY;
        s=lie_cuda_modelopt_model_warm_begin(r,e);
        if(s!=LIE_OK)return poison(r,s);
        r->phase=LIE_MODELOPT_MODEL_WARM;
        /* Startup changed owner phase but has no additional event to wake
         * the reactor. Advance the newly started warm frontier now. */
        goto advance_warm;
    }
advance_warm:
    if(r->phase==LIE_MODELOPT_MODEL_WARM) {
        uint32_t done=0;
        s=lie_cuda_modelopt_model_warm_advance(r,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_modelopt_model_warm_release(r,e);
        if(s!=LIE_OK)return poison(r,s);
        r->phase=LIE_MODELOPT_MODEL_READY;*ready=1;return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_MODEL_READY) {*ready=1;return LIE_OK;}
    return fail(e,LIE_INVALID,"ModelOpt model has an invalid phase");
}
int lie_cuda_modelopt_model_completion_fd(const lie_cuda_modelopt_model *r,
    unsigned kind) {
    return r && r->completion && kind<=LIE_WAKE_WATCHDOG?
        lie_cuda_completion_fd(r->completion,kind):-1;
}
static lie_status warm_prefill_start(lie_cuda_modelopt_model *r,lie_error *e) {
    uint32_t keep_at=r->warm_rows>1?r->warm_rows-1:1;
    /* decode.py::warm always samples with None, independently of a later
     * per-request sampling profile. */
    const lie_draft_sampling greedy={0};
    lie_status s=lie_cuda_modelopt_prefill_set_sampling(r->prefill,&greedy,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_prefill_begin_kept(r->prefill,r->warm_tokens,
        r->warm_rows,keep_at,e);
    if(s!=LIE_OK)return s;
    r->warm_phase=LIE_MODELOPT_WARM_PREFILL;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_model_warm_begin(lie_cuda_modelopt_model *r,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_MODEL_READY ||
       r->warm_phase!=LIE_MODELOPT_WARM_IDLE ||
       r->decode_borrowed || r->prefill_borrowed || r->serial_borrowed ||
       !r->decode || !r->prefill || !r->resources || !r->completion ||
       !r->options.prefill.kept_device_budget_bytes)
        return fail(e,LIE_INVALID,"ModelOpt synthetic warm needs idle retained-point resources");
    uint64_t rows=(uint64_t)r->options.resources.prefill_rows+19;
    if(rows>r->options.resources.capacity)rows=r->options.resources.capacity;
    uint64_t metadata=sizeof(*r)+(uint64_t)r->binding_count*sizeof(*r->bindings);
    if(!rows || rows>UINT32_MAX || rows>SIZE_MAX/sizeof(*r->warm_tokens) ||
       metadata>r->options.metadata_budget_bytes ||
       rows*sizeof(*r->warm_tokens)>r->options.metadata_budget_bytes-metadata)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt synthetic warm tokens exceed metadata budget");
    r->warm_tokens=calloc((size_t)rows,sizeof(*r->warm_tokens));
    if(!r->warm_tokens)
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt synthetic warm tokens");
    r->warm_rows=(uint32_t)rows;
    if(!r->options.decode.disable_graphs) {
        uint32_t graph_rows=r->options.resources.depth+1;
        s=lie_cuda_modelopt_decode_graph_warm_begin(r->decode,graph_rows,e);
        if(s==LIE_OK) {
            r->warm_phase=LIE_MODELOPT_WARM_GRAPH;
            return LIE_OK;
        }
    } else s=warm_prefill_start(r,e);
    if(s!=LIE_OK) {
        free(r->warm_tokens);r->warm_tokens=NULL;r->warm_rows=0;
        lie_cuda_modelopt_prefill_state state;
        lie_cuda_modelopt_decode_state decode;
        if(lie_cuda_modelopt_decode_snapshot(r->decode,&decode,NULL)==LIE_OK &&
           decode.failed)return poison(r,s);
        if(lie_cuda_modelopt_prefill_snapshot(r->prefill,&state,NULL)==LIE_OK &&
           state.failed)return poison(r,s);
        return s;
    }
    return LIE_OK;
}
lie_status lie_cuda_modelopt_model_warm_advance(lie_cuda_modelopt_model *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!ready || (r->phase!=LIE_MODELOPT_MODEL_READY &&
                  r->phase!=LIE_MODELOPT_MODEL_WARM) ||
       r->decode_borrowed || r->prefill_borrowed || r->serial_borrowed ||
       r->warm_phase==LIE_MODELOPT_WARM_IDLE)
        return fail(e,LIE_INVALID,"ModelOpt synthetic warm has no active frontier");
    *ready=0;
    if(r->warm_phase==LIE_MODELOPT_WARM_GRAPH) {
        uint32_t done=0;
        s=lie_cuda_modelopt_decode_graph_warm_advance(r->decode,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_modelopt_decode_graph_warm_release(r->decode,e);
        if(s!=LIE_OK)return poison(r,s);
        s=warm_prefill_start(r,e);
        if(s!=LIE_OK)return poison(r,s);
        /* The graph-to-prompt handoff is host-only; start prompt work in
         * this advance rather than waiting for an unrelated watchdog. */
    }
    if(r->warm_phase==LIE_MODELOPT_WARM_PREFILL) {
        uint32_t done=0;
        s=lie_cuda_modelopt_prefill_advance(r->prefill,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        int32_t first=0;
        s=lie_cuda_modelopt_prefill_first(r->prefill,&first,e);
        if(s!=LIE_OK)return poison(r,s);
        s=lie_cuda_modelopt_prefill_release(r->prefill,e);
        if(s!=LIE_OK)return poison(r,s);
        s=lie_cuda_modelopt_prefill_kept_discard(r->prefill,e);
        if(s!=LIE_OK)return poison(r,s);
        lie_cuda_modelopt_resource_view view;
        s=lie_cuda_modelopt_resources_borrow(r->resources,&view,
            &r->resource_setup_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->resource_setup_held=1;
        s=lie_cuda_modelopt_resources_reset(r->resources,
            r->resource_setup_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        s=lie_cuda_modelopt_resources_retire(r->resources,
            r->resource_setup_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->resource_setup_held=0;
        s=lie_cuda_completion_arm(r->completion,&r->init_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->warm_phase=LIE_MODELOPT_WARM_RESET;
        return LIE_OK;
    }
    if(r->warm_phase==LIE_MODELOPT_WARM_RESET) {
        uint32_t done=0;
        s=lie_cuda_completion_observe(r->completion,r->init_ticket,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_completion_retire(r->completion,r->init_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->init_ticket=(lie_cuda_completion_ticket){0};
        free(r->warm_tokens);r->warm_tokens=NULL;
        r->warm_phase=LIE_MODELOPT_WARM_DONE;
        *ready=1;return LIE_OK;
    }
    if(r->warm_phase==LIE_MODELOPT_WARM_DONE) {*ready=1;return LIE_OK;}
    return fail(e,LIE_INVALID,"ModelOpt synthetic warm has an invalid phase");
}
lie_status lie_cuda_modelopt_model_warm_release(lie_cuda_modelopt_model *r,
    lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->warm_phase!=LIE_MODELOPT_WARM_DONE)
        return fail(e,LIE_INVALID,"ModelOpt synthetic warm is not complete");
    s=lie_cuda_modelopt_prefill_set_sampling(r->prefill,
        &r->options.prefill.sampling,e);
    if(s!=LIE_OK)return poison(r,s);
    r->warm_rows=0;r->warm_phase=LIE_MODELOPT_WARM_IDLE;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_model_decode(lie_cuda_modelopt_model *r,
    lie_cuda_modelopt_decode **out,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!out || *out || r->decode_borrowed || r->serial_borrowed ||
       r->warm_phase!=LIE_MODELOPT_WARM_IDLE ||
       r->phase!=LIE_MODELOPT_MODEL_READY || !r->decode)
        return fail(e,LIE_INVALID,"ModelOpt model decode is not ready");
    *out=r->decode;r->decode_borrowed=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_model_decode_release(lie_cuda_modelopt_model *r,
    lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!r->decode_borrowed)
        return fail(e,LIE_INVALID,"ModelOpt model has no borrowed decoder");
    lie_cuda_modelopt_decode_state state;
    s=lie_cuda_modelopt_decode_snapshot(r->decode,&state,e);if(s!=LIE_OK)return s;
    if(state.phase!=LIE_MODELOPT_DECODE_IDLE &&
       state.phase!=LIE_MODELOPT_DECODE_FAILED)
        return fail(e,LIE_INVALID,"ModelOpt decoder still owns a window or result");
    r->decode_borrowed=0;return LIE_OK;
}
lie_status lie_cuda_modelopt_model_prefill(lie_cuda_modelopt_model *r,
    lie_cuda_modelopt_prefill **out,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!out || *out || r->prefill_borrowed || r->serial_borrowed ||
       r->warm_phase!=LIE_MODELOPT_WARM_IDLE ||
       r->phase!=LIE_MODELOPT_MODEL_READY || !r->prefill)
        return fail(e,LIE_INVALID,"ModelOpt model prefill is not ready");
    *out=r->prefill;r->prefill_borrowed=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_model_prefill_release(lie_cuda_modelopt_model *r,
    lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!r->prefill_borrowed)
        return fail(e,LIE_INVALID,"ModelOpt model has no borrowed prefill");
    lie_cuda_modelopt_prefill_state state;
    s=lie_cuda_modelopt_prefill_snapshot(r->prefill,&state,e);if(s!=LIE_OK)return s;
    if(state.phase!=LIE_MODELOPT_PREFILL_IDLE &&
       state.phase!=LIE_MODELOPT_PREFILL_FAILED)
        return fail(e,LIE_INVALID,"ModelOpt prefill still owns a prompt or result");
    r->prefill_borrowed=0;return LIE_OK;
}
lie_status lie_cuda_modelopt_model_serial(lie_cuda_modelopt_model *r,
    lie_cuda_modelopt_serial **out,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!out || *out || r->serial_borrowed ||
       r->warm_phase!=LIE_MODELOPT_WARM_IDLE ||
       r->decode_borrowed || r->prefill_borrowed ||
       r->phase!=LIE_MODELOPT_MODEL_READY || !r->serial)
        return fail(e,LIE_INVALID,"ModelOpt model serial request is not ready");
    *out=r->serial;r->serial_borrowed=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_model_serial_release(lie_cuda_modelopt_model *r,
    lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!r->serial_borrowed)
        return fail(e,LIE_INVALID,"ModelOpt model has no borrowed serial request");
    lie_cuda_modelopt_serial_state state;
    s=lie_cuda_modelopt_serial_snapshot(r->serial,&state,e);if(s!=LIE_OK)return s;
    if(state.phase!=LIE_MODELOPT_SERIAL_IDLE &&
       state.phase!=LIE_MODELOPT_SERIAL_FAILED)
        return fail(e,LIE_INVALID,"ModelOpt serial request still owns a token or frontier");
    r->serial_borrowed=0;return LIE_OK;
}
lie_status lie_cuda_modelopt_model_snapshot(lie_cuda_modelopt_model *r,
    lie_cuda_modelopt_model_state *out,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt model snapshot destination");
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->catalogue);
    *out=(lie_cuda_modelopt_model_state){r->phase,cfg?cfg->ple_count:0,
        r->table_reads_ready,r->resources_ready,r->decode_ready,
        r->prefill_ready,r->serial_ready,r->decode_borrowed,
        r->prefill_borrowed,r->serial_borrowed,r->failed,
        r->warm_phase,r->warm_rows};
    return LIE_OK;
}
lie_status lie_cuda_modelopt_model_close(lie_cuda_modelopt_model **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt model close destination");
    lie_cuda_modelopt_model *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(r->decode_borrowed || r->prefill_borrowed || r->serial_borrowed ||
       (!r->failed && r->warm_phase!=LIE_MODELOPT_WARM_IDLE &&
        r->warm_phase!=LIE_MODELOPT_WARM_DONE))
        return fail(e,LIE_INVALID,"ModelOpt model retains a borrowed inference consumer");
    s=lie_cuda_modelopt_serial_close(&r->serial,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_prefill_close(&r->serial_prefill,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_decode_close(&r->serial_decode,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_prefill_close(&r->prefill,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_decode_close(&r->decode,e);if(s!=LIE_OK)return s;
    if(r->init_ticket.owner && r->completion) {
        lie_cuda_completion_state state;
        s=lie_cuda_completion_snapshot(r->completion,&state,e);if(s!=LIE_OK)return s;
        if(state.phase!=LIE_CUDA_COMPLETION_FAILED) {
            uint32_t done=0;
            s=lie_cuda_completion_observe(r->completion,r->init_ticket,&done,e);
            if(s!=LIE_OK)return s;
            if(!done)return fail(e,LIE_INVALID,"ModelOpt startup CUDA work is still live");
            s=lie_cuda_completion_retire(r->completion,r->init_ticket,e);
            if(s!=LIE_OK)return s;
        }
        r->init_ticket=(lie_cuda_completion_ticket){0};
    }
    s=lie_cuda_completion_close(&r->completion,e);if(s!=LIE_OK)return s;
    if(r->resource_setup_held) {
        s=lie_cuda_modelopt_resources_retire(r->resources,
            r->resource_setup_ticket,e);
        if(s!=LIE_OK)return s;
        r->resource_setup_held=0;
    }
    s=lie_cuda_modelopt_resources_close(&r->resources,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_cold_close(&r->cold,e);if(s!=LIE_OK)return s;
    if(r->tables_pinned) {
        s=lie_qwen_ple_pipeline_unpin(r->tables,e);if(s!=LIE_OK)return s;
        r->tables_pinned=0;
    }
    s=lie_qwen_ple_pipeline_close(&r->tables,e);if(s!=LIE_OK)return s;
    for(uint32_t i=r->binding_count;i--;)lie_qwen_ple_weights_close(&r->bindings[i]);
    free(r->warm_tokens);free(r->bindings);free(r);*out=NULL;return LIE_OK;
}
