/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/weights.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788: ModelOpt cold order.
 * Original LICENSE/NOTICE retained; resource contracts are LIE-owned. */
#include "lie/cuda_modelopt_cold.h"
#include "lie/cuda_direct_reader.h"
#include "lie/cuda_weight_allocator.h"
#include "lie/cuda_weight_ahead.h"
#include "lie/cuda_weight_window.h"
#include "lie/qwen_weight_ahead.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_cuda_modelopt_cold {
    pthread_t owner;
    const lie_qwen_modelopt_text_weights *host;
    lie_cuda_memory *memory;
    lie_wake *wake;
    lie_cuda_modelopt_cold_hooks hooks;
    lie_qwen_ple_pipeline *tables;
    lie_qwen_ple_weights *const *table_bindings;
    lie_cuda_modelopt_text_weights weights;
    lie_cuda_direct_reader *reader;
    lie_cuda_weight_ahead *backend;
    lie_weight_ahead *ahead;
    lie_cuda_weight_source *source;
    lie_cuda_qwen_weight_prepare *prepare;
    lie_cuda_weight_window *window;
    lie_cuda_resident_store *resident;
    lie_weight_run_item *scratch;
    uint64_t *keys;
    const lie_weight_file **file;
    uint8_t *touched;
    uint32_t scratch_capacity,shards,current,layer_cursor,loaded,failed;
    uint32_t compute_pin,upload_pin;
    void *compute_stream,*upload_stream;
};
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static lie_status check(lie_cuda_modelopt_cold *r,uint32_t allow_failed,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing ModelOpt cold owner");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt cold owner belongs to another thread");
    if(r->failed && !allow_failed)return fail(e,LIE_BACKEND_FAILED,"ModelOpt cold owner is poisoned");
    return LIE_OK;
}
static int add(uint64_t *v,uint64_t n) {if(n>UINT64_MAX-*v)return 0;*v+=n;return 1;}
static lie_status touch(void *context,const lie_weight_file *file,lie_error *e) {
    lie_cuda_modelopt_cold *r=context;
    for(uint32_t i=0;i<r->shards;++i)if(r->file[i]==file) {r->touched[i]=1;return LIE_OK;}
    return fail(e,LIE_INVALID,"ModelOpt weight belongs to another checkpoint shard");
}
static lie_status release_pages(lie_cuda_modelopt_cold *r,lie_error *e) {
    for(uint32_t i=0;i<r->shards;++i)if(r->touched[i]) {
        uint32_t advised=0;
        lie_status s=lie_weight_file_release_pages(r->file[i],&advised,e);
        if(s!=LIE_OK)return s;
        r->touched[i]=0;
    }
    return LIE_OK;
}
static lie_status control(void *context,lie_cuda_modelopt_load_phase phase,uint32_t ordinal,lie_error *e) {
    lie_cuda_modelopt_cold *r=context;lie_status s;
    if(phase==LIE_MODELOPT_LOAD_LAYER_BEFORE) {
        if(ordinal!=r->layer_cursor || r->current)
            return fail(e,LIE_INVALID,"ModelOpt cold layer window is out of order");
        s=lie_cuda_weight_window_before_layer(r->window,e);if(s!=LIE_OK)return s;
        uint32_t next=0;
        s=lie_qwen_modelopt_weight_ahead_layer(r->host,ordinal,r->scratch,r->scratch_capacity,&r->current,e);
        if(s!=LIE_OK)return s;
        const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->host);
        if(ordinal+1<cfg->layers) {
            s=lie_qwen_modelopt_weight_ahead_layer(r->host,ordinal+1,r->scratch+r->current,
                r->scratch_capacity-r->current,&next,e);
            if(s!=LIE_OK)return s;
        }
        for(uint32_t i=0;i<r->current;++i) {s=touch(r,r->scratch[i].source.file,e);if(s!=LIE_OK)return s;}
        s=lie_weight_ahead_queue(r->ahead,r->scratch,r->current,e);if(s!=LIE_OK)return s;
        for(uint32_t i=0;i<next;++i) {s=touch(r,r->scratch[r->current+i].source.file,e);if(s!=LIE_OK)return s;}
        if(next) {s=lie_weight_ahead_queue(r->ahead,r->scratch+r->current,next,e);if(s!=LIE_OK)return s;}
    } else if(phase==LIE_MODELOPT_LOAD_LAYER_AFTER) {
        if(ordinal!=r->layer_cursor)return fail(e,LIE_INVALID,"ModelOpt cold layer retirement is out of order");
        s=lie_cuda_weight_window_after_layer(r->window,e);if(s!=LIE_OK)return s;
        for(uint32_t i=0;i<r->current;++i)r->keys[i]=r->scratch[i].key;
        s=lie_weight_ahead_drop(r->ahead,r->keys,r->current,e);if(s!=LIE_OK)return s;
        s=lie_weight_ahead_collect(r->ahead,e);if(s!=LIE_OK)return s;
        s=release_pages(r,e);if(s!=LIE_OK)return s;
        r->current=0;++r->layer_cursor;
        if((ordinal&7u)==7u) {s=lie_cuda_memory_empty(r->memory,e);if(s!=LIE_OK)return s;}
    } else if(r->tables && phase==LIE_MODELOPT_LOAD_PLE_MAP) {
        const lie_qwen_modelopt_ple_view *ple=lie_qwen_modelopt_text_weights_ple(r->host,ordinal);
        if(!ple || !r->table_bindings || !r->table_bindings[ordinal])
            return fail(e,LIE_INVALID,"Missing ModelOpt table at map point");
        s=lie_cuda_qwen_modelopt_ple_check_table(r->prepare,ple,r->table_bindings[ordinal],e);
        if(s!=LIE_OK)return s;
        return lie_qwen_ple_pipeline_startup_map(r->tables,ordinal,e);
    } else if(r->tables && phase==LIE_MODELOPT_LOAD_PLE_START)
        return lie_qwen_ple_pipeline_startup_start(r->tables,ordinal,e);
    else if(r->hooks.phase)return r->hooks.phase(r->hooks.context,phase,ordinal,e);
    else if(phase==LIE_MODELOPT_LOAD_PLE_MAP || phase==LIE_MODELOPT_LOAD_PLE_START)
        return fail(e,LIE_INVALID,"ModelOpt PLE requires mapped-table cold hooks");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_cold_create(const lie_qwen_modelopt_text_weights *host,
    lie_cuda_memory *memory,lie_wake *wake,const lie_cuda_modelopt_cold_options *o,
    const lie_cuda_modelopt_cold_hooks *hooks,lie_cuda_modelopt_cold **out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT || !cfg->layers || !memory || !wake || !o || !out || *out ||
       o->abi_version!=LIE_CUDA_MODELOPT_COLD_ABI || o->struct_bytes!=sizeof(*o) ||
       !o->resident_arrays || !o->resident_bytes || !o->host_metadata_bytes || !o->reader_bytes ||
       !o->ahead_bytes || !o->backend_bytes || !o->source_bytes || o->prefill_fp8>1 ||
       (hooks && (hooks->abi_version!=LIE_CUDA_MODELOPT_COLD_ABI || hooks->struct_bytes!=sizeof(*hooks))))
        return fail(e,LIE_INVALID,"Invalid ModelOpt cold owner envelope or table hooks");
    lie_cache_pool_queue_status queues;
    lie_status s=lie_cuda_memory_snapshot_queues(memory,&queues,e);if(s!=LIE_OK)return s;
    if(!queues.queues)return fail(e,LIE_UNSUPPORTED,"ModelOpt cold load requires queued CUDA memory");
    uint32_t scratch=0;
    for(uint32_t i=0;i<cfg->layers;++i) {
        uint32_t now=0,next=0;
        s=lie_qwen_modelopt_weight_ahead_layer(host,i,NULL,0,&now,e);if(s!=LIE_OK)return s;
        if(i+1<cfg->layers) {s=lie_qwen_modelopt_weight_ahead_layer(host,i+1,NULL,0,&next,e);if(s!=LIE_OK)return s;}
        if(now>UINT32_MAX-next)return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt read-ahead item count overflows");
        if(now+next>scratch)scratch=now+next;
    }
    if(!scratch)return fail(e,LIE_INVALID,"ModelOpt checkpoint has no decoder source tensors");
    uint32_t shards=lie_weight_index_get_stats(lie_qwen_modelopt_text_weights_index(host)).shards;
    uint64_t metadata=sizeof(lie_cuda_modelopt_cold);
    if(!add(&metadata,(uint64_t)cfg->layers*sizeof(lie_cuda_qwen_modelopt_layer_weights)) ||
       !add(&metadata,(uint64_t)cfg->ple_count*sizeof(lie_cuda_qwen_modelopt_ple_weights)) ||
       !add(&metadata,2ull*cfg->ple_count*sizeof(float)) ||
       !add(&metadata,(uint64_t)scratch*(sizeof(lie_weight_run_item)+sizeof(uint64_t))) ||
       !add(&metadata,(uint64_t)shards*(sizeof(lie_weight_file*)+sizeof(uint8_t))) ||
       metadata>o->host_metadata_bytes || metadata>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt cold metadata exceeds admitted envelope");
    lie_cuda_modelopt_cold *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt cold owner");
    *out=r;r->owner=pthread_self();r->host=host;r->memory=memory;r->wake=wake;r->scratch_capacity=scratch;r->shards=shards;
    if(hooks)r->hooks=*hooks;
    r->weights=(lie_cuda_modelopt_text_weights){.abi_version=LIE_CUDA_MODELOPT_TEXT_LOAD_ABI,
        .struct_bytes=sizeof(r->weights),.layer_capacity=cfg->layers,.ple_capacity=cfg->ple_count};
    r->weights.layer=calloc(cfg->layers,sizeof(*r->weights.layer));
    r->weights.ple=calloc(cfg->ple_count?cfg->ple_count:1,sizeof(*r->weights.ple));
    r->weights.ple_scale=calloc(cfg->ple_count?cfg->ple_count:1,sizeof(float));
    r->weights.ple_scale_2=calloc(cfg->ple_count?cfg->ple_count:1,sizeof(float));
    r->scratch=calloc(scratch,sizeof(*r->scratch));r->keys=calloc(scratch,sizeof(*r->keys));
    r->file=calloc(shards?shards:1,sizeof(*r->file));r->touched=calloc(shards?shards:1,sizeof(*r->touched));
    if(!r->weights.layer || !r->weights.ple || !r->weights.ple_scale || !r->weights.ple_scale_2 ||
       !r->scratch || !r->keys || !r->file || !r->touched) {
        r->failed=1;return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt cold metadata");
    }
    const lie_weight_index *index=lie_qwen_modelopt_text_weights_index(host);
    for(uint32_t i=0;i<shards;++i)r->file[i]=lie_weight_index_file(index,i);
#define CREATE(call) do {s=(call);if(s!=LIE_OK)goto failed;} while(0)
    CREATE(lie_cuda_memory_pin(memory,&r->compute_stream,e));r->compute_pin=1;
    CREATE(lie_cuda_direct_reader_create(memory,o->reader_bytes,&r->reader,e));
    CREATE(lie_cuda_memory_pin_upload(memory,&r->upload_stream,e));r->upload_pin=1;
    lie_cuda_weight_ahead_allocator allocator;
    CREATE(lie_cuda_weight_allocator(memory,&allocator,e));
    CREATE(lie_cuda_weight_ahead_create_shared(r->compute_stream,r->upload_stream,&allocator,
        o->backend_bytes,&r->backend,e));
    lie_weight_ahead_options ahead_options={scratch,o->ahead_bytes};
    CREATE(lie_weight_ahead_create(&ahead_options,lie_cuda_direct_reader_reader(r->reader),wake,
        lie_cuda_weight_ahead_operations(r->backend),&r->ahead,e));
    lie_cuda_weight_source_options source_options={scratch,o->source_bytes};
    CREATE(lie_cuda_weight_source_create(index,lie_cuda_direct_reader_reader(r->reader),r->ahead,
        memory,&source_options,&r->source,e));
    CREATE(lie_cuda_weight_source_observe(r->source,r,touch,e));
    CREATE(lie_cuda_resident_store_create(memory,o->resident_arrays,o->resident_bytes,&r->resident,e));
    CREATE(lie_cuda_qwen_weight_prepare_create(r->source,memory,
        lie_cuda_qwen_weight_prepare_storage(),&r->prepare,e));
    lie_cuda_qwen_weight_resident resident={1,sizeof(resident),r->resident,
        lie_cuda_resident_allocate,lie_cuda_resident_take,lie_cuda_resident_adopt};
    CREATE(lie_cuda_qwen_weight_prepare_resident(r->prepare,&resident,e));
    CREATE(lie_cuda_qwen_weight_prepare_modelopt_prompt_precision(
        r->prepare,o->prefill_fp8,e));
    CREATE(lie_cuda_weight_window_create(memory,lie_cuda_weight_window_storage(),&r->window,e));
    return LIE_OK;
failed:r->failed=1;return s;
#undef CREATE
}
lie_status lie_cuda_modelopt_cold_attach_tables(lie_cuda_modelopt_cold *r,
    lie_qwen_ple_pipeline *tables,lie_qwen_ple_weights *const *bindings,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->host);
    if(!tables || !bindings || lie_qwen_ple_pipeline_wake(tables)!=r->wake ||
       !cfg->ple_count || r->tables || r->loaded ||
       r->layer_cursor || !r->prepare)
        return fail(e,LIE_INVALID,"ModelOpt cold table owner is not attachable");
    for(uint32_t i=0;i<cfg->ple_count;++i) {
        const lie_qwen_modelopt_ple_view *view=lie_qwen_modelopt_text_weights_ple(r->host,i);
        if(!view || !bindings[i] ||
           lie_qwen_ple_pipeline_table_binding(tables,i)!=bindings[i] ||
           lie_qwen_ple_weights_ngram(bindings[i])!=view->ngram)
            return fail(e,LIE_INVALID,"ModelOpt cold table differs from catalogue");
    }
    s=lie_qwen_ple_pipeline_startup_bind_modelopt(tables,r->host,e);
    if(s!=LIE_OK)return s;
    r->tables=tables;r->table_bindings=bindings;return LIE_OK;
}
lie_status lie_cuda_modelopt_cold_load(lie_cuda_modelopt_cold *r,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(r->host);
    if(r->loaded || r->layer_cursor || !r->window || !r->prepare ||
       (cfg->ple_count && !r->tables && !r->hooks.phase))
        return fail(e,LIE_INVALID,"ModelOpt cold owner is not fresh");
    lie_cuda_modelopt_load_control c={LIE_CUDA_MODELOPT_TEXT_LOAD_ABI,sizeof(c),r,control};
    s=lie_cuda_modelopt_text_load(r->prepare,r->host,&r->weights,&c,e);
    if(s!=LIE_OK) goto failed;
    /* All loader-only borrowers retire before resident spans are published.
     * The resident store keeps the same shared compute queue pinned. */
    s=lie_cuda_qwen_weight_prepare_close(&r->prepare,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_weight_source_retire_retained(r->source,e);if(s!=LIE_OK)goto failed;
    s=lie_weight_ahead_close(&r->ahead,1,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_weight_source_close(&r->source,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_weight_ahead_close(&r->backend,e);if(s!=LIE_OK)goto failed;
    if(r->upload_pin) {
        s=lie_cuda_memory_unpin_upload(r->memory,e);if(s!=LIE_OK)goto failed;
        r->upload_pin=0;
    }
    s=lie_cuda_weight_window_finish(&r->window,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_direct_reader_close(&r->reader,e);if(s!=LIE_OK)goto failed;
    s=release_pages(r,e);if(s!=LIE_OK)goto failed;
    s=lie_cuda_memory_empty(r->memory,e);if(s!=LIE_OK)goto failed;
    if(r->compute_pin) {
        s=lie_cuda_memory_unpin(r->memory,e);if(s!=LIE_OK)goto failed;
        r->compute_pin=0;
    }
    if(r->tables) {
        s=lie_qwen_ple_pipeline_startup_seal(r->tables,1,e);
        if(s!=LIE_OK)goto failed;
    }
    r->loaded=1;return LIE_OK;
failed:
    if(r->tables) {
        lie_error ignored={0};
        (void)lie_qwen_ple_pipeline_startup_seal(r->tables,0,&ignored);
    }
    r->failed=1;return s;
}
const lie_cuda_modelopt_text_weights *lie_cuda_modelopt_cold_weights(const lie_cuda_modelopt_cold *r) {
    return r && r->loaded && !r->failed?&r->weights:NULL;
}
lie_status lie_cuda_modelopt_cold_snapshot(lie_cuda_modelopt_cold *r,
    lie_cuda_modelopt_cold_state *out,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt cold snapshot");
    lie_cuda_modelopt_cold_state state={.loaded=r->loaded,.failed=r->failed,
        .layer_cursor=r->layer_cursor,.queued_current=r->current};
    if(r->resident) {s=lie_cuda_resident_store_snapshot(r->resident,&state.resident,e);if(s!=LIE_OK)return s;}
    if(r->ahead) {s=lie_weight_ahead_snapshot(r->ahead,&state.ahead,e);if(s!=LIE_OK)return s;}
    if(r->source) {s=lie_cuda_weight_source_snapshot(r->source,&state.source,e);if(s!=LIE_OK)return s;}
    if(r->window) {s=lie_cuda_weight_window_snapshot(r->window,&state.window,e);if(s!=LIE_OK)return s;}
    *out=state;return LIE_OK;
}
lie_status lie_cuda_modelopt_cold_close(lie_cuda_modelopt_cold **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt cold close handle");
    lie_cuda_modelopt_cold *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen_weight_prepare_close(&r->prepare,e);if(s!=LIE_OK)return s;
    if(r->source) {s=lie_cuda_weight_source_retire_retained(r->source,e);if(s!=LIE_OK)return s;}
    s=lie_weight_ahead_close(&r->ahead,1,e);if(s!=LIE_OK)return s;
    s=lie_cuda_weight_source_close(&r->source,e);if(s!=LIE_OK)return s;
    s=lie_cuda_weight_ahead_close(&r->backend,e);if(s!=LIE_OK)return s;
    if(r->upload_pin) {s=lie_cuda_memory_unpin_upload(r->memory,e);if(s!=LIE_OK)return s;r->upload_pin=0;}
    s=lie_cuda_weight_window_close(&r->window,e);if(s!=LIE_OK)return s;
    s=lie_cuda_direct_reader_close(&r->reader,e);if(s!=LIE_OK)return s;
    s=lie_cuda_resident_store_close(&r->resident,e);if(s!=LIE_OK)return s;
    if(r->compute_pin) {s=lie_cuda_memory_unpin(r->memory,e);if(s!=LIE_OK)return s;r->compute_pin=0;}
    free(r->weights.layer);free(r->weights.ple);free(r->weights.ple_scale);free(r->weights.ple_scale_2);
    free(r->scratch);free(r->keys);free(r->file);free(r->touched);free(r);*out=NULL;
    return LIE_OK;
}
