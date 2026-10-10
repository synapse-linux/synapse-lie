/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Complete MLX cold-load ordering: TensorFold v0.6.1 weights.py/reader.py,
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Original LICENSE/NOTICE retained
 * in third_party/tensorfold-v061-path. Bounded C17 ownership is LIE-owned. */
#define _POSIX_C_SOURCE 200809L
#include "cuda_qwen_weights_internal.h"
#include "lie/cuda_weight_allocator.h"
#include "lie/qwen_weight_ahead.h"
#include "lie/qwen_mtp_weights.h"
#include "models/qwen_weight_names.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct {
    lie_cuda_qwen_weight_loading_sizes sizes;
    lie_cuda_weight_ahead *backend;lie_weight_ahead *ahead;
    lie_cuda_weight_source *source;lie_cuda_qwen_weight_prepare *prepare;
    lie_cuda_weight_window *window;
    lie_weight_run_item *scratch;uint64_t *keys;unsigned char *draft_host;
    const lie_weight_file *files[LIE_WEIGHT_SHARD_LIMIT];
    unsigned char touched[LIE_WEIGHT_SHARD_LIMIT];
    uint32_t shards,upload_pin,draft_pending;
    void *upload_stream;
} loading;
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int add(uint64_t *out,uint64_t n) {if(n>UINT64_MAX-*out)return 0;*out+=n;return 1;}
static uint64_t clock_ns(void) {
    struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static int starts(const char *name,const char *prefix) {return !strncmp(name,prefix,strlen(prefix));}
static int selected_layer(const char *name,uint32_t layers) {
    if(!starts(name,"layers."))return 0;
    const char *p=name+7;uint32_t index=0;
    if(*p<'0' || *p>'9')return 0;
    do {
        uint32_t digit=(uint32_t)(*p-'0');
        if(index>(UINT32_MAX-digit)/10)return 0;
        index=index*10+digit;++p;
    } while(*p>='0' && *p<='9');
    /* _Reader.layer_names constructs canonical "layers.{i}." keys for the
     * selected indices, so an extra or zero-padded checkpoint name is not
     * queued by the original two-layer read-ahead. */
    return *p=='.' && index<layers && (p==name+8 || name[7]!='0');
}
static int source_selected(const char *name,uint32_t layers,uint32_t mtp,lie_qwen_weight_names names) {
    if(strstr(name,".ngram_embedding."))return 0;
    if(starts(name,names.model)) {
        const char *suffix=name+strlen(names.model);
        if(selected_layer(suffix,layers) || starts(suffix,"hyper_connection_mixer."))return 1;
    }
    if(starts(name,names.outer)) {
        const char *suffix=name+strlen(names.outer);
        if(starts(suffix,"model.embed_tokens.") || starts(suffix,"lm_head.") ||
           (mtp && starts(suffix,"mtp.")))return 1;
    }
    return 0;
}
lie_status lie_cuda_qwen_weight_loading_plan(const lie_qwen_model_weights *host,lie_cuda_qwen_weight_loading_sizes *out,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    const lie_weight_index *index=lie_qwen_model_weights_index(host);
    if(!c || !index || !out)return fail(e,LIE_INVALID,"Missing native CUDA weight-loading metadata");
    lie_cuda_qwen_weight_loading_sizes p={0};lie_qwen_model_weight_info info;
    lie_status s=lie_qwen_model_weights_info(host,&info,e);if(s!=LIE_OK)return s;
    p.resident_bytes=info.packed_bytes;
    p.resident_arrays=qww_array_capacity(c,lie_qwen_model_weights_draft(host)!=NULL);
    p.resident_metadata_bytes=sizeof(lie_cuda_qwen_weights)+(uint64_t)p.resident_arrays*sizeof(lie_cuda_span);
    if(!p.resident_arrays || !add(&p.resident_bytes,128))return fail(e,LIE_RESOURCE_LIMIT,"Native resident array plan overflows");
    uint32_t counts[LIE_QWEN_MLX_LAYERS+1]={0},maximum=0,total=0,domains=c->layers+(c->mtp_layers!=0);
    for(uint32_t i=0;i<domains;++i) {
        s=lie_qwen_weight_ahead_layer(host,i<c->layers?(int32_t)i:-1,NULL,0,counts+i,e);if(s!=LIE_OK)return s;
        if(counts[i]>LIE_WEIGHT_INDEX_TENSOR_LIMIT-total)return fail(e,LIE_RESOURCE_LIMIT,"Native weight read-ahead key bound overflows");
        total+=counts[i];if(counts[i]>maximum)maximum=counts[i];
    }
    if(!total || !maximum)return fail(e,LIE_INVALID,"Native CUDA weight-loading catalogue has no layer keys");
    p.ahead.max_items=total;p.ahead.memory_budget_bytes=UINT64_MAX;
    s=lie_weight_ahead_plan(&p.ahead,&p.ahead_sizes,e);if(s!=LIE_OK)return s;
    p.max_events=total+128u;
    for(uint32_t i=0;i<c->layers;++i) {
        uint32_t n=counts[i]+(i+1<domains?counts[i+1]:0);
        if(n>p.scratch_items)p.scratch_items=n;
    }
    p.source=(lie_cuda_weight_source_options){32,UINT64_MAX};
    uint64_t source_bytes;s=lie_cuda_weight_source_plan(&p.source,&source_bytes,e);if(s!=LIE_OK)return s;
    p.source.metadata_budget_bytes=source_bytes;
    uint64_t ids=0;const lie_qwen_draft_weights *draft=lie_qwen_model_weights_draft(host);
    if(draft) {lie_qwen_draft_weight_view d;s=lie_qwen_draft_weights_view(draft,&d,e);if(s!=LIE_OK)return s;ids=d.ids_bytes;}
    p.metadata_bytes=sizeof(loading)+(uint64_t)p.scratch_items*(sizeof(lie_weight_run_item)+sizeof(uint64_t));
    if(!add(&p.metadata_bytes,ids) || !add(&p.metadata_bytes,source_bytes) ||
       !add(&p.metadata_bytes,lie_cuda_weight_ahead_storage()) || !add(&p.metadata_bytes,lie_cuda_qwen_weight_prepare_storage()) ||
       !add(&p.metadata_bytes,lie_cuda_weight_window_storage()))return fail(e,LIE_RESOURCE_LIMIT,"Native CUDA loading metadata overflows");
    s=lie_direct_reader_plan(&p.reader.reader,e);if(s!=LIE_OK)return s;
    lie_weight_index_stats stats=lie_weight_index_get_stats(index);
    lie_qwen_weight_names names=lie_qwen_weight_names_select(index);
    for(uint32_t i=0;i<stats.tensors;++i) {
        const lie_weight_info *tensor=lie_weight_index_at(index,i);
        if(tensor && source_selected(tensor->name,c->layers,c->mtp_layers!=0,names) && tensor->bytes>p.reader.fallback_bytes)
            p.reader.fallback_bytes=tensor->bytes;
    }
    p.reader.total_bytes=p.reader.reader.total_bytes;
    if(!add(&p.reader.total_bytes,p.reader.fallback_bytes))return fail(e,LIE_RESOURCE_LIMIT,"Native direct-reader fallback overflows");
    size_t workspace_bytes;s=lie_weight_runs_workspace(maximum,&workspace_bytes,e);if(s!=LIE_OK)return s;
    /* Only temporary planning metadata. No worker, mapping or payload. */
    lie_weight_run_item *items=calloc(maximum,sizeof(*items)),*ordered=calloc(maximum,sizeof(*ordered));
    lie_weight_run *runs=calloc(maximum,sizeof(*runs));void *workspace=malloc(workspace_bytes);
    uint64_t maximum_payload=0;
    if(!items || !ordered || !runs || !workspace) {s=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate native weight-loading plan metadata");goto done;}
    for(uint32_t i=0;i<domains;++i) {
        uint32_t count=0,nruns=0;s=lie_qwen_weight_ahead_layer(host,i<c->layers?(int32_t)i:-1,items,maximum,&count,e);if(s!=LIE_OK)goto done;
        s=lie_weight_runs_build(items,count,maximum,workspace,workspace_bytes,ordered,runs,&nruns,e);if(s!=LIE_OK)goto done;
        uint64_t payload=0;
        for(uint32_t k=0;k<count;++k)if(!add(&payload,items[k].source.bytes))goto overflow;
        if(payload>maximum_payload)maximum_payload=payload;
        for(uint32_t k=0;k<nruns;++k) {
            lie_weight_run *run=runs+k;uint64_t host_bytes,device_bytes,metadata,cut_bytes=0;
            for(uint32_t j=0;j<run->count;++j)if(!add(&cut_bytes,ordered[run->first+j].source.bytes))goto overflow;
            s=lie_direct_reader_host_plan(&run->source,1,&host_bytes,e);if(s!=LIE_OK)goto done;
            s=lie_cuda_weight_allocator_plan((size_t)run->source.bytes,run->count,cut_bytes,&device_bytes,e);if(s!=LIE_OK)goto done;
            s=lie_cuda_weight_ahead_packet_storage(run->count,&metadata,e);if(s!=LIE_OK)goto done;
            if(!add(&p.read_host_bound,host_bytes) || !add(&p.read_device_bound,device_bytes) ||
               !add(&p.packet_metadata_bytes,metadata))goto overflow;
        }
    }
    /* Deliberate conservative envelope: complete named source tensors, raw
     * concatenation, separate gate/up expert packs and selected-head planes,
     * for up to two queued layers plus the current submission. This does not
     * replace the eventual original startup/serving capacity estimator. */
    lie_qwen_io_weight_layout io;s=lie_qwen_io_weights_layout(lie_qwen_model_weights_io(host),&io,e);if(s!=LIE_OK)goto done;
    p.preparation_device_bound=UINT64_C(1048576);
    if(maximum_payload>UINT64_MAX/4 || io.head_raw.bytes>UINT64_MAX/2 ||
       !add(&p.preparation_device_bound,maximum_payload*4) || !add(&p.preparation_device_bound,(uint64_t)io.head_raw.bytes*2) ||
       p.preparation_device_bound>UINT64_MAX/3)goto overflow;
    p.preparation_device_bound*=3;
    p.ahead.memory_budget_bytes=p.ahead_sizes.total_bytes;
    if(!add(&p.ahead.memory_budget_bytes,p.read_host_bound) || !add(&p.ahead.memory_budget_bytes,p.read_device_bound) ||
       !add(&p.ahead.memory_budget_bytes,p.packet_metadata_bytes))goto overflow;
    p.host_bytes=p.metadata_bytes;p.device_bytes=p.resident_bytes;
    if(!add(&p.host_bytes,p.resident_metadata_bytes) || !add(&p.host_bytes,p.reader.total_bytes) || !add(&p.host_bytes,p.ahead_sizes.total_bytes) ||
       !add(&p.host_bytes,p.read_host_bound) || !add(&p.host_bytes,p.packet_metadata_bytes) ||
       !add(&p.device_bytes,p.read_device_bound) || !add(&p.device_bytes,p.preparation_device_bound) ||
       p.host_bytes>SIZE_MAX || p.device_bytes>SIZE_MAX || p.metadata_bytes>SIZE_MAX)goto overflow;
    *out=p;s=LIE_OK;goto done;
overflow:s=fail(e,LIE_RESOURCE_LIMIT,"Native complete weight-loading envelope overflows");
done:free(items);free(ordered);free(runs);free(workspace);return s;
}
static lie_status touch(void *context,const lie_weight_file *file,lie_error *e) {
    loading *p=context;
    for(uint32_t i=0;i<p->shards;++i)if(p->files[i]==file) {p->touched[i]=1;return LIE_OK;}
    return fail(e,LIE_INVALID,"Native weight get touched a foreign checkpoint shard");
}
static lie_status release_pages(lie_cuda_qwen_weights *w,lie_error *e) {
    loading *p=w->native;
    for(uint32_t i=0;i<p->shards;++i)if(p->touched[i]) {
        uint32_t advised=0;lie_status s=lie_weight_file_release_pages(p->files[i],&advised,e);if(s!=LIE_OK)return s;
        ++w->native_state.page_release_calls;w->native_state.page_release_advised+=advised;p->touched[i]=0;
    }
    return LIE_OK;
}
static lie_status capture(lie_cuda_qwen_weights *w,lie_error *e) {
    loading *p=w->native;lie_status s=LIE_OK;
    if(!p)return LIE_OK;
    if(p->source) {s=lie_cuda_weight_source_snapshot(p->source,&w->native_state.source,e);if(s!=LIE_OK)return s;}
    if(p->ahead) {s=lie_weight_ahead_snapshot(p->ahead,&w->native_state.ahead,e);if(s!=LIE_OK)return s;}
    if(p->window) {s=lie_cuda_weight_window_snapshot(p->window,&w->native_state.window,e);if(s!=LIE_OK)return s;}
    if(w->reader)s=lie_direct_reader_snapshot(w->reader,&w->native_state.reader,e);
    return s;
}
static lie_status retire_loading(lie_cuda_qwen_weights *w,lie_error *e) {
    loading *p=w->native;if(!p)return LIE_OK;lie_status s;
    if(p->draft_pending) {
        cudaError_t code=cudaStreamSynchronize(w->stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
        p->draft_pending=0;
    }
    /* Break the failure-retirement cycle before joining foreign Reader calls:
     * preparation loans -> retained failed takes -> ReadAhead -> source pins. */
    s=lie_cuda_qwen_weight_prepare_close(&p->prepare,e);if(s!=LIE_OK)return s;
    if(p->source) {s=lie_cuda_weight_source_retire_retained(p->source,e);if(s!=LIE_OK)return s;}
    s=capture(w,e);if(s!=LIE_OK)return s;
    s=lie_weight_ahead_close(&p->ahead,1,e);if(s!=LIE_OK)return s;
    s=lie_cuda_weight_source_close(&p->source,e);if(s!=LIE_OK)return s;
    s=lie_cuda_weight_ahead_close(&p->backend,e);if(s!=LIE_OK)return s;
    if(p->upload_pin) {s=lie_cuda_memory_unpin_upload(w->memory,e);if(s!=LIE_OK)return s;p->upload_pin=0;}
    s=w->native_state.failed?lie_cuda_weight_window_close(&p->window,e):lie_cuda_weight_window_finish(&p->window,e);
    if(s!=LIE_OK)return s;
    s=qww_reader_close(w,e);if(s!=LIE_OK)return s;
    if(!w->native_state.failed) {
        s=release_pages(w,e);if(s!=LIE_OK)return s;
        s=lie_cuda_memory_empty(w->memory,e);if(s!=LIE_OK)return s;++w->native_state.cache_releases;
    }
    /* These zeros follow successful checked closes, not queue counters. */
    w->native_state.ahead.workers_retired=w->native_state.ahead.workers_started;
    w->native_state.ahead.queued_runs=w->native_state.ahead.running_runs=w->native_state.ahead.ready_runs=0;
    w->native_state.ahead.queued_keys=0;w->native_state.ahead.admitted_bytes=0;
    w->native_state.ahead.tensor_loans=0;w->native_state.source.loans=w->native_state.source.retained=0;
    w->native_state.reader.borrowers=w->native_state.reader.host_loans=w->native_state.reader.active_host_reads=0;
    w->native_state.reader.pending_slots=0;w->native_state.window.queued_layers=0;
    w->native_state.window.retained_events=w->native_state.window.layer_open=0;
    w->native_state.active=0;w->native_state.retired=1;
    w->touch=NULL;w->touch_context=NULL;free(p);w->native=NULL;w->native_close=NULL;return LIE_OK;
}
static lie_status begin(lie_cuda_qwen_weights *w,uint32_t group,lie_qwen_model_weight_group *out,lie_error *e) {
    lie_status s=lie_qwen_model_weights_group(w->host,group,out,e);if(s!=LIE_OK)return s;
    if(w->groups[group].bytes || w->state.device_bytes>w->options.device_budget_bytes ||
       out->packed_bytes>w->options.device_budget_bytes-w->state.device_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Native resident weight group exceeds the admitted envelope");
    w->current=group;w->cursor=0;w->groups[group].bytes=out->packed_bytes;return LIE_OK;
}
static lie_status matrix_view(lie_cuda_qwen_weights *w,lie_affine4_layout l,lie_cuda_qwen_matrix *out,lie_error *e) {
    lie_cuda_span all;lie_status s=qww_reserve(w,l.bytes,&all,e);if(s!=LIE_OK)return s;
    *out=(lie_cuda_qwen_matrix){.layout=l};return LIE_OK;
}
static lie_status hc_view(lie_cuda_qwen_weights *w,const lie_qwen_hc_weight_layout *l,lie_cuda_qwen_hc_weights *out,lie_error *e) {
    lie_status s;
#define V(call) do {s=(call);if(s!=LIE_OK)return s;} while(0)
    V(matrix_view(w,l->down_frag,&out->down,e));V(matrix_view(w,l->down_tiled,&out->down_tiled,e));
    V(matrix_view(w,l->up_frag,&out->up,e));V(matrix_view(w,l->up_tiled,&out->up_tiled,e));
    return qww_reserve(w,l->scale_bytes,&out->scale,e);
}
static lie_status layer_view(lie_cuda_qwen_weights *w,const lie_qwen_layer_weights *host,lie_cuda_qwen_layer_weights *out,lie_error *e) {
    lie_status s;V(hc_view(w,host->hc_layout,&out->hc[0],e));V(hc_view(w,host->hc_layout+1,&out->hc[1],e));
    lie_affine4_layout input=host->gdn?host->gdn_layout.input_frag:host->attention_layout.input_frag;
    lie_affine4_layout output=host->gdn?host->gdn_layout.output_frag:host->attention_layout.output_frag;
    size_t parameters=host->gdn?host->gdn_layout.parameter_bytes:host->attention_layout.parameter_bytes;
    V(matrix_view(w,input,&out->branch.input,e));V(matrix_view(w,output,&out->branch.output,e));
    V(qww_reserve(w,parameters,&out->branch.parameters,e));
    out->branch.separate_parameters=1;
    const lie_qwen_moe_weight_layout *l=&host->moe_layout;
    V(qww_reserve(w,l->gate_up_expert_bytes*l->experts,&out->gate_up,e));
    V(qww_reserve(w,l->down_expert_bytes*l->experts,&out->down,e));
    return qww_reserve(w,l->router_bytes,&out->router,e);
}
static lie_status ple_view(lie_cuda_qwen_weights *w,uint32_t ordinal,lie_error *e) {
    lie_qwen_ple_weight_layout l;lie_status s=lie_qwen_ple_weights_layout(lie_qwen_model_weights_ple(w->host,ordinal),&l,e);if(s!=LIE_OK)return s;
    V(matrix_view(w,l.key_frag,&w->ple[ordinal].key,e));V(matrix_view(w,l.value_frag,&w->ple[ordinal].value,e));
    w->ple[ordinal].separate_parameters=1;
    return qww_reserve(w,l.parameter_bytes,&w->ple[ordinal].parameters,e);
}
static lie_status group_exact(lie_cuda_qwen_weights *w,const lie_qwen_model_weight_group *g,lie_error *e) {
    return w->cursor==g->packed_bytes?LIE_OK:fail(e,LIE_INVALID,"Native resident weight layout differs from the catalogue");
}
static lie_status mtp_view(lie_cuda_qwen_weights *w,lie_error *e) {
    lie_qwen_mtp_weight_view v;lie_status s=lie_qwen_mtp_weights_view(lie_qwen_model_weights_mtp(w->host),&v,e);if(s!=LIE_OK)return s;
    const lie_qwen_draft_weights *draft=lie_qwen_model_weights_draft(w->host);
    if(draft) {
        lie_qwen_draft_weight_view d;V(lie_qwen_draft_weights_view(draft,&d,e));
        V(matrix_view(w,d.fragment,&w->draft.head,e));V(qww_reserve(w,d.ids_bytes,&w->draft.ids,e));
    }
    V(matrix_view(w,v.fc_frag[0],&w->mtp.fc[0],e));V(matrix_view(w,v.fc_frag[1],&w->mtp.fc[1],e));
    V(qww_reserve(w,v.norm_bytes[0],&w->mtp.norms[0],e));V(qww_reserve(w,v.norm_bytes[1],&w->mtp.norms[1],e));
    V(layer_view(w,v.layer,&w->mtp.layer,e));return hc_view(w,&v.mixer_layout,&w->mtp.mixer,e);
}
#undef V
static lie_status queue_layer(lie_cuda_qwen_weights *w,int32_t layer,uint32_t *current,lie_error *e) {
    loading *p=w->native;uint32_t next=0;
    lie_status s=lie_qwen_weight_ahead_layer(w->host,layer,p->scratch,p->sizes.scratch_items,current,e);if(s!=LIE_OK)return s;
    int32_t following=(uint32_t)layer+1<w->config->layers?layer+1:w->config->mtp_layers?-1:-2;
    if(following!=-2) {
        s=lie_qwen_weight_ahead_layer(w->host,following,p->scratch+*current,p->sizes.scratch_items-*current,&next,e);if(s!=LIE_OK)return s;
    }
    /* Independent queue domains and original touch-before-queue, including
     * already queued names. No cross-layer physical run merging. */
    for(uint32_t i=0;i<*current;++i) {s=touch(p,p->scratch[i].source.file,e);if(s!=LIE_OK)return s;}
    s=lie_weight_ahead_queue(p->ahead,p->scratch,*current,e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<next;++i) {s=touch(p,p->scratch[*current+i].source.file,e);if(s!=LIE_OK)return s;}
    return following!=-2?lie_weight_ahead_queue(p->ahead,p->scratch+*current,next,e):LIE_OK;
}
static lie_status notice(const lie_cuda_qwen_weight_load_control *c,lie_cuda_qwen_weight_load_phase phase,uint32_t ordinal,lie_error *e) {
    return c && c->before?c->before(c->context,phase,ordinal,e):LIE_OK;
}
lie_status lie_cuda_qwen_weights_create_native(lie_qwen_model_weights *host,const lie_cuda_qwen_weight_options *o,
    lie_cuda_memory *memory,lie_cuda_qwen_weights **out,lie_error *e) {
    lie_cache_pool_queue_status state;lie_status s=lie_cuda_memory_snapshot_queues(memory,&state,e);if(s!=LIE_OK)return s;
    if(!state.queues)return fail(e,LIE_UNSUPPORTED,"Native CUDA weights require the queued memory profile");
    return qww_create_native(host,o,memory,out,e);
}
lie_status lie_cuda_qwen_weights_load_native(lie_cuda_qwen_weights *w,lie_wake *wake,
    const lie_cuda_qwen_weight_load_control *input,lie_error *e) {
    lie_status s=qww_check(w,0,e);if(s!=LIE_OK)return s;
    if(!w->native_host || !wake || w->loading || w->native || w->state.pins || w->state.device_bytes || w->state.loaded_groups ||
       (input && ((uintptr_t)input%_Alignof(lie_cuda_qwen_weight_load_control) || sizeof(*input)>UINTPTR_MAX-(uintptr_t)input ||
        input->abi_version!=1 || input->struct_bytes!=sizeof(*input))))
        return fail(e,LIE_INVALID,"Native whole text loading requires a fresh exclusive store");
    lie_cuda_qwen_weight_loading_sizes sizes;s=lie_cuda_qwen_weight_loading_plan(w->host,&sizes,e);if(s!=LIE_OK)return s;
    if(sizes.host_bytes>w->options.staging_budget_bytes || sizes.device_bytes>w->options.device_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Native whole text loading exceeds its admitted complete envelope");
    lie_cuda_qwen_weight_load_control control={0};if(input)control=*input;
    uint64_t own=sizes.metadata_bytes-sizes.source.metadata_budget_bytes-lie_cuda_weight_ahead_storage()-
        lie_cuda_qwen_weight_prepare_storage()-lie_cuda_weight_window_storage();
    loading *p=calloc(1,(size_t)own);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate native whole-loader metadata");
    p->sizes=sizes;p->scratch=(void*)(p+1);p->keys=(void*)(p->scratch+sizes.scratch_items);
    p->draft_host=(void*)(p->keys+sizes.scratch_items);w->native=p;w->native_close=retire_loading;w->loading=1;
    w->native_state=(lie_cuda_qwen_weight_loading_state){.active=1};w->touch_context=p;w->touch=touch;
    const lie_weight_index *index=lie_qwen_model_weights_index(w->host);p->shards=lie_weight_index_get_stats(index).shards;
    for(uint32_t i=0;i<p->shards;++i)p->files[i]=lie_weight_index_file(index,i);
    uint64_t start=clock_ns(),timed=0;
#define LOAD(call) do {s=(call);if(s!=LIE_OK)goto failed;} while(0)
    if(!start) {s=fail(e,LIE_BACKEND_FAILED,"Cannot observe native weight-loading clock");goto failed;}
    LOAD(qww_reader_open(w,sizes.reader.total_bytes,e));
    LOAD(lie_cuda_memory_pin_upload(w->memory,&p->upload_stream,e));p->upload_pin=1;
    lie_cuda_weight_ahead_allocator allocator;LOAD(lie_cuda_weight_allocator(w->memory,&allocator,e));
    LOAD(lie_cuda_weight_ahead_create_shared(w->stream,p->upload_stream,&allocator,lie_cuda_weight_ahead_storage(),&p->backend,e));
    LOAD(lie_weight_ahead_create(&sizes.ahead,w->reader,wake,lie_cuda_weight_ahead_operations(p->backend),&p->ahead,e));
    LOAD(lie_cuda_weight_source_create(index,w->reader,p->ahead,w->memory,&sizes.source,&p->source,e));
    LOAD(lie_cuda_weight_source_observe(p->source,p,touch,e));
    LOAD(lie_cuda_qwen_weight_prepare_create(p->source,w->memory,lie_cuda_qwen_weight_prepare_storage(),&p->prepare,e));
    lie_cuda_qwen_weight_resident resident={1,sizeof(resident),w,qww_array_allocate,qww_array_take,qww_array_adopt};
    LOAD(lie_cuda_qwen_weight_prepare_resident(p->prepare,&resident,e));
    LOAD(lie_cuda_weight_window_create(w->memory,lie_cuda_weight_window_storage(),&p->window,e));
    start=clock_ns();if(!start) {s=fail(e,LIE_BACKEND_FAILED,"Cannot observe native calibration start");goto failed;}
    LOAD(notice(&control,LIE_QW_LOAD_CALIBRATION,0,e));
    LOAD(lie_cuda_qwen_norm_calibrate(p->prepare,w->host,&w->norm,e));
    timed=clock_ns();if(!timed) {s=fail(e,LIE_BACKEND_FAILED,"Cannot observe original weight-loading start");goto failed;}
    w->native_state.calibration_ns=timed-start;
    lie_qwen_model_weight_group global_group;lie_qwen_io_weight_layout io;
    LOAD(notice(&control,LIE_QW_LOAD_EMBEDDING,0,e));LOAD(begin(w,0,&global_group,e));
    LOAD(qww_embedding(w,e));size_t embedding_end=w->cursor;
    LOAD(lie_qwen_io_weights_layout(lie_qwen_model_weights_io(w->host),&io,e));
    uint32_t ordinal=0;
    for(uint32_t i=0;i<w->config->layers;++i) {
        LOAD(notice(&control,LIE_QW_LOAD_DECODER,i,e));LOAD(lie_cuda_weight_window_before_layer(p->window,e));
        uint32_t current=0;LOAD(queue_layer(w,(int32_t)i,&current,e));
        lie_qwen_model_weight_group group;LOAD(begin(w,i+1,&group,e));
        const lie_qwen_layer_weights *layer=lie_qwen_model_weights_layer(w->host,i);
        LOAD(layer_view(w,layer,w->layer+i,e));LOAD(group_exact(w,&group,e));
        LOAD(lie_cuda_qwen_layer_prepare(p->prepare,layer,w->norm.mode,w->layer+i,e));
        if(ordinal<w->config->ple_count && w->config->ple_layers[ordinal]==i) {
            LOAD(lie_cuda_qwen_ple_check(p->prepare,w->host,ordinal,e));
            LOAD(notice(&control,LIE_QW_LOAD_PLE_MAP,ordinal,e));
            LOAD(lie_cuda_qwen_ple_scale(p->prepare,lie_qwen_model_weights_ple(w->host,ordinal),&w->ple[ordinal].embedding_scale,e));
            LOAD(notice(&control,LIE_QW_LOAD_PLE,ordinal,e));
            LOAD(begin(w,1+w->config->layers+ordinal,&group,e));LOAD(ple_view(w,ordinal,e));LOAD(group_exact(w,&group,e));
            LOAD(lie_cuda_qwen_ple_prepare(p->prepare,lie_qwen_model_weights_ple(w->host,ordinal),w->norm.mode,w->ple+ordinal,e));++ordinal;
        }
        LOAD(lie_cuda_weight_window_after_layer(p->window,e));
        for(uint32_t k=0;k<current;++k)p->keys[k]=p->scratch[k].key;
        LOAD(lie_weight_ahead_drop(p->ahead,p->keys,current,e));LOAD(lie_weight_ahead_collect(p->ahead,e));
        LOAD(release_pages(w,e));
        if(i%8==7) {LOAD(lie_cuda_memory_empty(w->memory,e));++w->native_state.cache_releases;}
    }
    if(ordinal!=w->config->ple_count) {s=fail(e,LIE_INVALID,"Native whole text load missed an attached PLE");goto failed;}
    size_t head_at=(embedding_end+15u)&~(size_t)15u,mixer_at=(head_at+io.head_frag.bytes+15u)&~(size_t)15u;
    LOAD(notice(&control,LIE_QW_LOAD_MIXER,0,e));w->current=0;w->cursor=mixer_at;
    lie_qwen_hc_weight_layout mixer;LOAD(lie_qwen_hc_weights_layout(lie_qwen_model_weights_mixer(w->host),&mixer,e));
    LOAD(hc_view(w,&mixer,&w->global.mixer,e));size_t global_end=w->cursor;LOAD(group_exact(w,&global_group,e));
    LOAD(lie_cuda_qwen_hc_prepare(p->prepare,lie_qwen_model_weights_mixer(w->host),w->norm.mode,&w->global.mixer,e));
    LOAD(notice(&control,LIE_QW_LOAD_HEAD,0,e));w->cursor=head_at;LOAD(matrix_view(w,io.head_frag,&w->global.head,e));
    if(w->cursor>mixer_at) {s=fail(e,LIE_INVALID,"Native full head overlaps final mixer");goto failed;}
    w->cursor=global_end;LOAD(lie_cuda_qwen_matrix_prepare(p->prepare,lie_qwen_io_weights_head(lie_qwen_model_weights_io(w->host)),LIE_CUDA_WEIGHT_FRAGMENT,&w->global.head,e));
    lie_qwen_model_weight_group mtp_group={0};
    if(w->mtp_group!=UINT32_MAX) {
        LOAD(begin(w,w->mtp_group,&mtp_group,e));LOAD(mtp_view(w,e));LOAD(group_exact(w,&mtp_group,e));
        const lie_qwen_draft_weights *draft=lie_qwen_model_weights_draft(w->host);
        if(draft) {
            LOAD(notice(&control,LIE_QW_LOAD_DRAFT,0,e));lie_qwen_draft_weight_view view;LOAD(lie_qwen_draft_weights_view(draft,&view,e));
            LOAD(qww_array_allocate(w,view.ids_bytes,&w->draft.ids,e));
            LOAD(lie_qwen_draft_weights_ids(draft,p->draft_host,view.ids_bytes,e));p->draft_pending=1;
            cudaError_t code=cudaMemcpyAsync(w->draft.ids.data,p->draft_host,view.ids_bytes,cudaMemcpyHostToDevice,w->stream);
            if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}
            code=cudaStreamSynchronize(w->stream);if(code!=cudaSuccess) {s=fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));goto failed;}p->draft_pending=0;
            uint32_t sm,grid_y;LOAD(lie_cuda_qwen_weight_prepare_limits(p->prepare,&sm,&grid_y,e));
            LOAD(lie_cuda_qwen_draft_prepare(p->prepare,draft,sm,grid_y,&w->draft,e));
        } else w->draft.head=w->global.head;
    }
    LOAD(notice(&control,LIE_QW_LOAD_ROPE,0,e));lie_cuda_span rope={0};
    LOAD(lie_cuda_qwen_rope_prepare(p->prepare,w->config->rope_theta,&rope,e));
    LOAD(lie_cuda_qwen_rope_transfer(p->prepare,&w->global.inv_freq,e));rope=w->global.inv_freq;
    for(uint32_t i=0;i<w->config->layers;++i) {
        const lie_qwen_layer_weights *layer=lie_qwen_model_weights_layer(w->host,i);
        if(layer->attention)LOAD(lie_cuda_qwen_attn_rope_bind(p->prepare,layer->attention,rope,&w->layer[i].branch,e));
    }
    if(w->mtp_group!=UINT32_MAX) {
        LOAD(notice(&control,LIE_QW_LOAD_MTP,0,e));const lie_qwen_mtp_weights *mtp=lie_qwen_model_weights_mtp(w->host);
        /* Last decoder already queued the MTP names. No second queue here. */
        LOAD(lie_cuda_qwen_mtp_prepare(p->prepare,mtp,w->norm.mode,&w->mtp,e));
        lie_qwen_mtp_weight_view view;LOAD(lie_qwen_mtp_weights_view(mtp,&view,e));
        LOAD(lie_cuda_qwen_attn_rope_bind(p->prepare,view.layer->attention,rope,&w->mtp.layer.branch,e));
    }
    LOAD(notice(&control,LIE_QW_LOAD_RETIRE,0,e));LOAD(retire_loading(w,e));
    LOAD(lie_qwen_model_weights_accept_gpu_norm(w->native_host,&w->norm,e));
    uint64_t end=clock_ns();if(!end || end<timed) {s=fail(e,LIE_BACKEND_FAILED,"Cannot observe original weight-loading completion");goto failed;}
    w->native_state.load_ns=end-timed;
    lie_qwen_model_weight_info info;LOAD(lie_qwen_model_weights_info(w->host,&info,e));
    for(uint32_t i=0;i<w->state.total_groups;++i)w->ready[i]=1;
    w->state.source_bytes=info.payload_bytes;
    w->state.loaded_groups=w->state.total_groups;w->state.ready=1;w->loading=0;return LIE_OK;
failed:w->loading=0;w->state.failed=1;w->state.ready=0;w->native_state.failed=1;lie_qwen_model_weights_revoke(w->native_host);return s;
#undef LOAD
}
typedef struct {lie_qwen_ple_pipeline *pipeline;lie_cuda_qwen_weight_load_control client;} tables;
static lie_status before_table(void *context,lie_cuda_qwen_weight_load_phase phase,uint32_t ordinal,lie_error *e) {
    tables *t=context;lie_status s=notice(&t->client,phase,ordinal,e);if(s!=LIE_OK)return s;
    uint32_t ready;s=lie_qwen_ple_pipeline_startup_poll(t->pipeline,&ready,e);if(s!=LIE_OK)return s;
    if(phase==LIE_QW_LOAD_PLE_MAP)return lie_qwen_ple_pipeline_startup_map(t->pipeline,ordinal,e);
    return phase==LIE_QW_LOAD_PLE?lie_qwen_ple_pipeline_startup_start(t->pipeline,ordinal,e):LIE_OK;
}
lie_status lie_cuda_qwen_weights_load_native_tables(lie_cuda_qwen_weights *w,lie_qwen_ple_pipeline *pipeline,
    const lie_cuda_qwen_weight_load_control *input,lie_error *e) {
    if(input && ((uintptr_t)input%_Alignof(lie_cuda_qwen_weight_load_control) || sizeof(*input)>UINTPTR_MAX-(uintptr_t)input ||
       input->abi_version!=1 || input->struct_bytes!=sizeof(*input)))return fail(e,LIE_INVALID,"Invalid native table-loading control");
    lie_status s=lie_qwen_ple_pipeline_startup_bind_deferred(pipeline,lie_cuda_qwen_weights_catalogue(w),e);if(s!=LIE_OK)return s;
    tables t={.pipeline=pipeline};if(input)t.client=*input;
    lie_cuda_qwen_weight_load_control control={1,sizeof(control),&t,before_table};
    s=lie_cuda_qwen_weights_load_native(w,lie_qwen_ple_pipeline_wake(pipeline),&control,e);
    lie_error cleanup={0};lie_status closed=lie_qwen_ple_pipeline_startup_seal(pipeline,s==LIE_OK,&cleanup);
    if(s!=LIE_OK)return s;
    if(closed!=LIE_OK && e)*e=cleanup;
    return closed;
}
lie_status lie_cuda_qwen_weights_loading_snapshot(lie_cuda_qwen_weights *w,lie_cuda_qwen_weight_loading_state *out,lie_error *e) {
    lie_status s=qww_check(w,1,e);if(s!=LIE_OK)return s;
    if(!w->native_host || !out)return fail(e,LIE_INVALID,"Missing native CUDA weight-loading state output");
    s=capture(w,e);if(s==LIE_OK)*out=w->native_state;return s;
}
