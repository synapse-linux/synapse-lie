/* SPDX-License-Identifier: MIT */
/* C17 loading/ownership. Numerical expansion stays in the selected CUDA port. */
#include "lie/cuda_qwen_weights.h"
#include "lie/cuda_affine4.h"
#include "lie/qwen_mtp_weights.h"
#include "lie/qwen_draft_weights.h"
#include "cuda_qwen_weights_internal.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static lie_status cuda_error(cudaError_t c,lie_error *e) { if(c==cudaSuccess)return LIE_OK;if(e)snprintf(e->message,sizeof(e->message),"CUDA weight operation failed: %s",cudaGetErrorString(c));return LIE_BACKEND_FAILED; }
static int owner(const lie_cuda_qwen_weights *w) { return w && pthread_equal(w->owner,pthread_self()); }
static lie_status check(const lie_cuda_qwen_weights *w,int allow_failed,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing CUDA weight store");
    if(!owner(w))return fail(e,LIE_WRONG_OWNER,"CUDA weights belong to another thread");
    int device;lie_status s=cuda_error(cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
    if(device!=w->device)return fail(e,LIE_WRONG_OWNER,"CUDA weights belong to another device");
    if(w->state.failed && !allow_failed)return fail(e,LIE_BACKEND_FAILED,"CUDA weight store is poisoned");
    return LIE_OK;
}
static lie_status direct_allocate(void *context,size_t bytes,uint32_t pinned,void **out,lie_error *e) {
    (void)context;
    if(pinned)return cuda_error(cudaMallocHost(out,bytes),e);
    *out=malloc(bytes);return *out?LIE_OK:fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original buffered weight source");
}
static lie_status direct_release(void *context,void *p,uint32_t pinned,lie_error *e) {
    (void)context;if(pinned)return cuda_error(cudaFreeHost(p),e);free(p);return LIE_OK;
}
static lie_status direct_copy(void *context,void *device,const void *host,size_t bytes,uint32_t blocking,uint32_t slot,lie_error *e) {
    lie_cuda_qwen_weights *w=context;
    if(!blocking) {if(slot>=2)return fail(e,LIE_INVALID,"Invalid original weight upload slot");w->read_recorded[slot]=0;}
    lie_status s=cuda_error(cudaMemcpyAsync(device,host,bytes,cudaMemcpyHostToDevice,w->stream),e);if(s!=LIE_OK)return s;
    return blocking?cuda_error(cudaStreamSynchronize(w->stream),e):LIE_OK;
}
static lie_status direct_record(void *context,uint32_t slot,lie_error *e) {
    lie_cuda_qwen_weights *w=context;if(slot>=2)return fail(e,LIE_INVALID,"Invalid original weight copy event slot");
    lie_status s;
    /* Original Reader creates a new event for each copy. Prior slot work was
     * already waited before reuse; failed replacement retains the old event. */
    if(w->read_events[slot]) {
        s=cuda_error(cudaEventDestroy(w->read_events[slot]),e);if(s!=LIE_OK)return s;w->read_events[slot]=NULL;
    }
    s=cuda_error(cudaEventCreateWithFlags(&w->read_events[slot],cudaEventDisableTiming),e);if(s!=LIE_OK)return s;
    s=cuda_error(cudaEventRecord(w->read_events[slot],w->stream),e);if(s==LIE_OK)w->read_recorded[slot]=1;return s;
}
static lie_status direct_wait(void *context,uint32_t slot,lie_error *e) {
    lie_cuda_qwen_weights *w=context;if(slot>=2)return fail(e,LIE_INVALID,"Invalid original weight wait slot");
    return cuda_error(w->read_recorded[slot]?cudaEventSynchronize(w->read_events[slot]):cudaStreamSynchronize(w->stream),e);
}
static lie_status direct_drain(void *context,lie_error *e) {return cuda_error(cudaStreamSynchronize(((lie_cuda_qwen_weights*)context)->stream),e);}
static lie_status direct_close(lie_cuda_qwen_weights *w,lie_error *e) {
    lie_status s=lie_direct_reader_close(&w->reader,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<2;++i)if(w->read_events[i]) {
        s=cuda_error(cudaEventDestroy(w->read_events[i]),e);if(s!=LIE_OK)return s;
        w->read_events[i]=NULL;w->read_recorded[i]=0;
    }
    return LIE_OK;
}
static lie_status reserve(lie_cuda_qwen_weights *w,size_t n,lie_cuda_span *out,lie_error *e) {
    lie_cuda_span group=w->groups[w->current];
    if(w->cursor>SIZE_MAX-15u)return fail(e,LIE_INVALID,"CUDA weight arena offset overflows");
    size_t at=(w->cursor+15u)&~(size_t)15u;
    if(at>group.bytes || n>group.bytes-at)return fail(e,LIE_INVALID,"CUDA weight arena accounting differs from catalogue");
    *out=(lie_cuda_span){w->native_host?NULL:(char*)group.data+at,n};w->cursor=at+n;return LIE_OK;
}
static lie_cuda_span slice(lie_cuda_span s,size_t at,size_t n) { return (lie_cuda_span){(char*)s.data+at,n}; }
static lie_status upload(lie_cuda_qwen_weights *w,lie_cuda_span out,const void *p,size_t n,lie_error *e) {
    if(n>out.bytes)return fail(e,LIE_INVALID,"CUDA weight upload exceeds destination");
    lie_status s=cuda_error(cudaMemcpyAsync(out.data,p,n,cudaMemcpyHostToDevice,w->stream),e);if(s!=LIE_OK)return s;
    return cuda_error(cudaStreamSynchronize(w->stream),e);
}
/* Reader kinds keep model bindings typed; no incompatible function-pointer casts. */
enum { READ_HC,READ_GDN,READ_ATTN,READ_PLE,READ_IO,READ_MTP };
static lie_status pack_upload(lie_cuda_qwen_weights *w,lie_affine4_layout raw,lie_affine4_layout packed,
                              unsigned layout,lie_cuda_qwen_matrix *out,lie_error *e) {
    if(layout>2 || raw.bytes>w->staging_bytes || (layout && packed.bytes>w->staging_bytes-raw.bytes))
        return fail(e,LIE_INVALID,"Insufficient matrix staging accounting");
    void *data=w->staging;lie_status s;
    if(layout) {
        data=w->staging+raw.bytes;
        s=layout==2?lie_affine4_pack_tiled(raw.rows,raw.columns,w->staging,raw.bytes,data,packed.bytes,e):
                    lie_affine4_pack(raw.rows,raw.columns,w->staging,raw.bytes,data,packed.bytes,e);
        if(s!=LIE_OK)return s;
    } else packed=raw;
    lie_cuda_span all;s=reserve(w,packed.bytes,&all,e);if(s!=LIE_OK)return s;
    s=upload(w,all,data,packed.bytes,e);if(s!=LIE_OK)return s;
    *out=(lie_cuda_qwen_matrix){packed,slice(all,0,packed.words_bytes),
        slice(all,packed.scales_offset,packed.biases_offset-packed.scales_offset),
        slice(all,packed.biases_offset,packed.bytes-packed.biases_offset)};
    return LIE_OK;
}
static lie_status matrix(lie_cuda_qwen_weights *w,unsigned kind,const void *binding,unsigned which,
                         lie_affine4_layout raw,lie_affine4_layout packed,int fragment,lie_cuda_qwen_matrix *out,lie_error *e) {
    if(raw.bytes>w->staging_bytes || (fragment && packed.bytes>w->staging_bytes-raw.bytes))return fail(e,LIE_INVALID,"Insufficient matrix staging accounting");
    lie_status s;
    if(kind==READ_HC)s=lie_qwen_hc_weights_matrix(binding,which,w->staging,raw.bytes,e);
    else if(kind==READ_GDN)s=lie_qwen_gdn_weights_matrix(binding,which,w->staging,raw.bytes,e);
    else if(kind==READ_ATTN)s=lie_qwen_attn_weights_matrix(binding,which,w->staging,raw.bytes,e);
    else if(kind==READ_PLE)s=lie_qwen_ple_weights_matrix(binding,which,w->staging,raw.bytes,e);
    else if(kind==READ_MTP)s=lie_qwen_mtp_weights_matrix(binding,which,w->staging,raw.bytes,e);
    else s=lie_qwen_io_weights_read(binding,which,0,raw.rows,w->staging,raw.bytes,e);
    if(s!=LIE_OK)return s;
    return pack_upload(w,raw,packed,(unsigned)fragment,out,e);
}
static lie_status direct_embedding(lie_cuda_qwen_weights *w,const lie_qwen_io_weights *binding,lie_affine4_layout raw,lie_error *e) {
    lie_weight_source sources[3];lie_status s=lie_affine4_sources(lie_qwen_io_weights_embedding(binding),sources,e);if(s!=LIE_OK)return s;
    lie_cuda_span all;s=reserve(w,raw.bytes,&all,e);if(s!=LIE_OK)return s;
    size_t offsets[]={0,raw.scales_offset,raw.biases_offset};
    size_t bytes[]={raw.words_bytes,raw.biases_offset-raw.scales_offset,raw.bytes-raw.biases_offset};
    lie_cuda_span planes[3]={{0}};
    if(w->native_host)w->global.embedding.layout=raw;
    for(unsigned i=0;i<3;++i) {
        if(sources[i].bytes!=bytes[i])return fail(e,LIE_INVALID,"Direct embedding plane differs from raw matrix layout");
        if(w->native_host) {
            lie_cuda_span *destination=i==0?&w->global.embedding.words:i==1?&w->global.embedding.scales:&w->global.embedding.biases;
            s=qww_array_allocate(w,bytes[i],destination,e);if(s!=LIE_OK)return s;planes[i]=*destination;
        } else planes[i]=slice(all,offsets[i],bytes[i]);
        s=lie_direct_reader_device(w->reader,sources+i,planes[i].data,bytes[i],e);if(s!=LIE_OK)return s;
        if(w->touch) {s=w->touch(w->touch_context,sources[i].file,e);if(s!=LIE_OK)return s;}
    }
    for(unsigned i=0;i<3;++i) {s=lie_weight_source_check(sources+i,e);if(s!=LIE_OK)return s;}
    w->global.embedding=(lie_cuda_qwen_matrix){raw,planes[0],planes[1],planes[2]};
    return LIE_OK;
}
static lie_status hc(lie_cuda_qwen_weights *w,const lie_qwen_hc_weights *host,lie_cuda_qwen_hc_weights *out,lie_error *e) {
    lie_qwen_hc_weight_layout l;lie_status s=lie_qwen_hc_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    for(unsigned up=0;up<2;++up) {
        lie_affine4_layout raw=up?l.up_raw:l.down_raw;
        if(raw.bytes>w->staging_bytes)return fail(e,LIE_INVALID,"Insufficient HC raw staging accounting");
        s=lie_qwen_hc_weights_matrix(host,up,w->staging,raw.bytes,e);if(s!=LIE_OK)return s;
        s=pack_upload(w,raw,up?l.up_frag:l.down_frag,1,up?&out->up:&out->down,e);if(s!=LIE_OK)return s;
        // Raw bytes stay intact; both layouts use one verified source read.
        s=pack_upload(w,raw,up?l.up_tiled:l.down_tiled,2,up?&out->up_tiled:&out->down_tiled,e);if(s!=LIE_OK)return s;
    }
    s=lie_qwen_hc_weights_scale(host,w->norm.mode,w->staging,w->staging_bytes,e);if(s!=LIE_OK)return s;
    s=reserve(w,l.scale_bytes,&out->scale,e);return s==LIE_OK?upload(w,out->scale,w->staging,l.scale_bytes,e):s;
}
static lie_status global(lie_cuda_qwen_weights *w,lie_error *e) {
    const lie_qwen_io_weights *host=lie_qwen_model_weights_io(w->host);lie_qwen_io_weight_layout l;lie_status s=lie_qwen_io_weights_layout(host,&l,e);if(s!=LIE_OK)return s;
    s=matrix(w,READ_IO,host,0,l.embedding_raw,l.embedding_raw,0,&w->global.embedding,e);if(s!=LIE_OK)return s;
    s=matrix(w,READ_IO,host,1,l.head_raw,l.head_frag,1,&w->global.head,e);if(s!=LIE_OK)return s;
    return hc(w,lie_qwen_model_weights_mixer(w->host),&w->global.mixer,e);
}
static lie_status moe(lie_cuda_qwen_weights *w,const lie_qwen_layer_weights *host,lie_cuda_qwen_layer_weights *out,lie_error *e) {
    const lie_qwen_moe_weight_layout *l=&host->moe_layout;
    lie_status s=reserve(w,l->gate_up_expert_bytes*l->experts,&out->gate_up,e);if(s!=LIE_OK)return s;
    s=reserve(w,l->down_expert_bytes*l->experts,&out->down,e);if(s!=LIE_OK)return s;
    s=reserve(w,l->router_bytes,&out->router,e);if(s!=LIE_OK)return s;
    for(unsigned down=0;down<2;++down) {
        lie_affine4_layout raw=down?l->down_raw:l->gate_raw;size_t packed_n=down?l->down_expert_bytes:l->gate_up_expert_bytes;unsigned matrices=down?1:2;
        if(raw.bytes>w->staging_bytes || packed_n>w->staging_bytes-raw.bytes)return fail(e,LIE_INVALID,"Insufficient expert staging accounting");
        unsigned char *packed=w->staging+raw.bytes;
        for(unsigned expert=0;expert<l->experts;++expert) {
            memset(packed,0,packed_n);
            for(unsigned mat=0;mat<matrices;++mat) {
                s=lie_qwen_moe_weights_expert(host->moe,expert,down?2:mat,w->staging,raw.bytes,e);if(s!=LIE_OK)return s;
                s=lie_expert4_pack(raw.rows,raw.columns,matrices,mat,w->staging,raw.bytes,packed,packed_n,e);if(s!=LIE_OK)return s;
            }
            s=upload(w,slice(down?out->down:out->gate_up,expert*packed_n,packed_n),packed,packed_n,e);if(s!=LIE_OK)return s;
        }
    }
    s=lie_qwen_moe_weights_router(host->moe,w->staging,w->staging_bytes,e);if(s!=LIE_OK)return s;
    s=upload(w,out->router,w->staging,l->router_source_bytes,e);if(s!=LIE_OK)return s;
    s=lie_qwen_moe_weights_shared_gate(host->moe,w->staging,w->staging_bytes,e);if(s!=LIE_OK)return s;
    /* Temporary storage was admitted and allocated before any source read. */
    lie_cuda_span input=w->temporary;s=upload(w,input,w->staging,l->shared_gate_raw.bytes,e);
    if(s==LIE_OK) {
        lie_affine4_layout r=l->shared_gate_raw;lie_cuda_affine4_expand_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=1,.columns=l->dims,.stream=w->stream,
            .words=slice(input,0,r.words_bytes),.scales=slice(input,r.scales_offset,r.biases_offset-r.scales_offset),.biases=slice(input,r.biases_offset,r.bytes-r.biases_offset),
            .output=slice(out->router,l->router_source_bytes,(size_t)l->dims*2)};
        s=lie_cuda_affine4_expand_enqueue(&a,e);
    }
    return s;
}
static lie_status load_layer(lie_cuda_qwen_weights *w,const lie_qwen_layer_weights *host,lie_cuda_qwen_layer_weights *out,lie_error *e) {
    lie_status s=hc(w,host->hc[0],&out->hc[0],e);if(s!=LIE_OK)return s;s=hc(w,host->hc[1],&out->hc[1],e);if(s!=LIE_OK)return s;
    lie_affine4_layout ir,ifr,orr,of;size_t params;
    if(host->gdn) { ir=host->gdn_layout.input_raw;ifr=host->gdn_layout.input_frag;orr=host->gdn_layout.output_raw;of=host->gdn_layout.output_frag;params=host->gdn_layout.parameter_bytes; }
    else { ir=host->attention_layout.input_raw;ifr=host->attention_layout.input_frag;orr=host->attention_layout.output_raw;of=host->attention_layout.output_frag;params=host->attention_layout.parameter_bytes; }
    const void *binding=host->gdn?(const void*)host->gdn:(const void*)host->attention;unsigned kind=host->gdn?READ_GDN:READ_ATTN;
    s=matrix(w,kind,binding,0,ir,ifr,1,&out->branch.input,e);if(s!=LIE_OK)return s;
    s=matrix(w,kind,binding,1,orr,of,1,&out->branch.output,e);if(s!=LIE_OK)return s;
    s=host->gdn?lie_qwen_gdn_weights_parameters(host->gdn,w->staging,w->staging_bytes,e):lie_qwen_attn_weights_parameters(host->attention,w->norm.mode,w->staging,w->staging_bytes,e);if(s!=LIE_OK)return s;
    s=reserve(w,params,&out->branch.parameters,e);if(s!=LIE_OK)return s;s=upload(w,out->branch.parameters,w->staging,params,e);if(s!=LIE_OK)return s;
    return moe(w,host,out,e);
}
static lie_status layer(lie_cuda_qwen_weights *w,unsigned index,lie_error *e) {
    return load_layer(w,lie_qwen_model_weights_layer(w->host,index),&w->layer[index],e);
}
static lie_status mtp(lie_cuda_qwen_weights *w,lie_error *e) {
    const lie_qwen_mtp_weights *host=lie_qwen_model_weights_mtp(w->host);lie_qwen_mtp_weight_view v;
    lie_status s=lie_qwen_mtp_weights_view(host,&v,e);if(s!=LIE_OK)return s;
    const lie_qwen_draft_weights *draft=lie_qwen_model_weights_draft(w->host);lie_qwen_draft_weight_view d;
    if(draft) {
        s=lie_qwen_draft_weights_view(draft,&d,e);if(s!=LIE_OK)return s;
        if(d.staging_bytes>w->staging_bytes)return fail(e,LIE_INVALID,"Insufficient selected draft staging accounting");
        size_t scratch_at=(d.raw.bytes+7u)&~(size_t)7u;
        s=lie_qwen_draft_weights_read(draft,w->staging,d.raw.bytes,w->staging+scratch_at,w->staging_bytes-scratch_at,e);if(s!=LIE_OK)return s;
        s=pack_upload(w,d.raw,d.fragment,1,&w->draft.head,e);if(s!=LIE_OK)return s;
        s=lie_qwen_draft_weights_ids(draft,w->staging,w->staging_bytes,e);if(s!=LIE_OK)return s;
        s=reserve(w,d.ids_bytes,&w->draft.ids,e);if(s!=LIE_OK)return s;
        s=upload(w,w->draft.ids,w->staging,d.ids_bytes,e);if(s!=LIE_OK)return s;
    }
    else {w->draft.head=w->global.head;w->draft.ids=(lie_cuda_span){0};}
    for(unsigned i=0;i<2;++i) {
        s=matrix(w,READ_MTP,host,i,v.fc_raw[i],v.fc_frag[i],1,&w->mtp.fc[i],e);if(s!=LIE_OK)return s;
    }
    for(unsigned i=0;i<2;++i) {
        s=lie_qwen_mtp_weights_norm(host,i,w->norm.mode,w->staging,w->staging_bytes,e);if(s!=LIE_OK)return s;
        s=reserve(w,v.norm_bytes[i],&w->mtp.norms[i],e);if(s!=LIE_OK)return s;
        s=upload(w,w->mtp.norms[i],w->staging,v.norm_bytes[i],e);if(s!=LIE_OK)return s;
    }
    s=load_layer(w,v.layer,&w->mtp.layer,e);if(s!=LIE_OK)return s;
    return hc(w,v.mixer,&w->mtp.mixer,e);
}
static lie_status ple(lie_cuda_qwen_weights *w,unsigned ordinal,lie_error *e) {
    const lie_qwen_ple_weights *host=lie_qwen_model_weights_ple(w->host,ordinal);lie_qwen_ple_weight_layout l;
    lie_status s=lie_qwen_ple_weights_layout(host,&l,e);if(s!=LIE_OK)return s;lie_cuda_qwen_ple_weights *out=&w->ple[ordinal];
    s=lie_qwen_ple_weights_scale(host,&out->embedding_scale,e);if(s!=LIE_OK)return s;
    s=matrix(w,READ_PLE,host,0,l.key_raw,l.key_frag,1,&out->key,e);if(s!=LIE_OK)return s;s=matrix(w,READ_PLE,host,1,l.value_raw,l.value_frag,1,&out->value,e);if(s!=LIE_OK)return s;
    s=lie_qwen_ple_weights_parameters(host,w->norm.mode,w->staging,w->staging_bytes,e);if(s!=LIE_OK)return s;
    s=reserve(w,l.parameter_bytes,&out->parameters,e);return s==LIE_OK?upload(w,out->parameters,w->staging,l.parameter_bytes,e):s;
}
static lie_status allocate(lie_cuda_qwen_weights *w,lie_cuda_span *out,size_t bytes,lie_error *e) {
    void *p=NULL;lie_status r=w->memory?lie_cuda_memory_allocate(w->memory,bytes,&p,e):cuda_error(cudaMalloc(&p,bytes),e);if(r!=LIE_OK)return r;
    *out=(lie_cuda_span){p,bytes};w->state.device_bytes+=bytes;
    if(w->state.device_bytes>w->state.peak_device_bytes)w->state.peak_device_bytes=w->state.device_bytes;
    return LIE_OK;
}
static lie_status release(lie_cuda_qwen_weights *w,lie_cuda_span *p,lie_error *e) {
    if(!p->data)return LIE_OK;
    lie_status s=w->memory?lie_cuda_memory_retire(w->memory,(lie_cache_buffer){p->data,p->bytes},e):cuda_error(cudaFree(p->data),e);if(s!=LIE_OK)return s;
    w->state.device_bytes-=p->bytes;*p=(lie_cuda_span){0};return LIE_OK;
}
uint32_t qww_array_capacity(const lie_qwen_mlx_config *c,uint32_t has_draft) {
    if(!c || c->layers>LIE_QWEN_MLX_LAYERS || c->ple_count>LIE_QWEN_MLX_PLE_LAYERS || has_draft>1)return 0;
    /* embedding/head + mixer + one global frequency; each layer has two HC,
     * branch triple pairs/four parameters and three complete MoE tensors. */
    return 20+39*c->layers+10*c->ple_count+(c->mtp_layers?60+4*has_draft:0);
}
static lie_status array_slot(lie_cuda_qwen_weights *w,uint64_t bytes,lie_cuda_span **out,lie_error *e) {
    lie_status s=check(w,0,e);if(s!=LIE_OK)return s;
    if(!w->native_host || !w->loading || !w->native_arrays || !bytes || bytes>SIZE_MAX ||
       w->native_array_count>=w->native_array_capacity || w->state.device_bytes>w->options.device_budget_bytes ||
       bytes>w->options.device_budget_bytes-w->state.device_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Persistent native weight array exceeds its admitted owner");
    *out=w->native_arrays+w->native_array_count++;return LIE_OK;
}
lie_status qww_array_allocate(void *context,uint64_t bytes,lie_cuda_span *out,lie_error *e) {
    lie_cuda_qwen_weights *w=context;
    if(!out || out->data)return fail(e,LIE_INVALID,"Native weight array destination is already allocated");
    lie_cuda_span *slot;lie_status s=array_slot(w,bytes,&slot,e);if(s!=LIE_OK)return s;
    s=allocate(w,slot,(size_t)bytes,e);if(s==LIE_OK)*out=*slot;return s;
}
lie_status qww_array_take(void *context,lie_cuda_weight_tensor **loan,lie_cuda_span *out,lie_error *e) {
    lie_cuda_qwen_weights *w=context;
    if(!loan || !*loan || !out || out->data)return fail(e,LIE_INVALID,"Invalid persistent original weight tensor transfer");
    lie_cuda_span source=lie_cuda_weight_tensor_span(*loan),*slot;
    lie_status s=array_slot(w,source.bytes,&slot,e);if(s!=LIE_OK)return s;
    s=lie_cuda_weight_tensor_detach(loan,slot,e);if(s!=LIE_OK)return s;
    w->state.device_bytes+=slot->bytes;if(w->state.device_bytes>w->state.peak_device_bytes)w->state.peak_device_bytes=w->state.device_bytes;
    *out=*slot;return LIE_OK;
}
lie_status qww_array_adopt(void *context,lie_cuda_span *source,lie_error *e) {
    lie_cuda_qwen_weights *w=context;
    if(!source || !source->data)return fail(e,LIE_INVALID,"Missing persistent native weight allocation transfer");
    lie_cuda_span *slot;lie_status s=array_slot(w,source->bytes,&slot,e);if(s!=LIE_OK)return s;
    *slot=*source;w->state.device_bytes+=slot->bytes;
    if(w->state.device_bytes>w->state.peak_device_bytes)w->state.peak_device_bytes=w->state.device_bytes;
    *source=(lie_cuda_span){0};return LIE_OK;
}
static void forget(lie_cuda_qwen_weights *w,unsigned group) {
    if(w->ready[group]) { --w->state.loaded_groups;w->ready[group]=0; }
    w->state.ready=0;
    if(!group)memset(&w->global,0,sizeof(w->global));
    else if(group<=w->config->layers)memset(&w->layer[group-1],0,sizeof(w->layer[0]));
    else if(group==w->mtp_group) { memset(&w->mtp,0,sizeof(w->mtp));memset(&w->draft,0,sizeof(w->draft)); }
    else memset(&w->ple[group-1-w->config->layers],0,sizeof(w->ple[0]));
}
static lie_status create(const lie_qwen_model_weights *host,lie_qwen_model_weights *native_host,const lie_cuda_qwen_weight_options *options,lie_cuda_memory *memory,lie_cuda_qwen_weights **out,lie_error *e) {
    if(!host || !options || !out || *out || !options->device_budget_bytes || (!native_host && !options->staging_budget_bytes))
        return fail(e,LIE_INVALID,"Invalid CUDA weight store request");
    lie_qwen_norm_convention norm={0};lie_status s=LIE_OK;
    if(!native_host) {s=lie_qwen_model_weights_norm(host,&norm,e);if(s!=LIE_OK)return s;}
    lie_cuda_qwen_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA weight store");
    w->host=host;w->native_host=native_host;w->config=lie_qwen_model_weights_config(host);w->norm=norm;w->options=*options;w->owner=pthread_self();
    w->state.total_groups=lie_qwen_model_weights_groups(host);
    w->mtp_group=lie_qwen_model_weights_mtp(host)?w->state.total_groups-1:UINT32_MAX;
    if(native_host) {
        w->native_array_capacity=qww_array_capacity(w->config,lie_qwen_model_weights_draft(host)!=NULL);
        uint64_t metadata=sizeof(*w)+(uint64_t)w->native_array_capacity*sizeof(lie_cuda_span);
        if(!w->native_array_capacity || metadata>options->staging_budget_bytes) {free(w);return fail(e,LIE_RESOURCE_LIMIT,"Native resident array metadata exceeds HOST admission");}
        w->native_arrays=calloc(w->native_array_capacity,sizeof(*w->native_arrays));
        if(!w->native_arrays) {free(w);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate native resident array ownership");}
    }
    s=cuda_error(cudaGetDevice(&w->device),e);if(s!=LIE_OK) {free(w->native_arrays);free(w);return s;}
    if(memory) { void *stream=NULL;s=lie_cuda_memory_pin(memory,&stream,e);if(s==LIE_OK) { w->stream=stream;w->memory=memory; } }
    else s=cuda_error(cudaStreamCreateWithFlags(&w->stream,cudaStreamNonBlocking),e);
    if(s!=LIE_OK) {free(w->native_arrays);free(w);return s;}
    if(native_host)lie_qwen_model_weights_revoke(native_host);
    *out=w;return LIE_OK;
}
lie_status lie_cuda_qwen_weights_create(const lie_qwen_model_weights *host,const lie_cuda_qwen_weight_options *options,lie_cuda_qwen_weights **out,lie_error *e) {
    return create(host,NULL,options,NULL,out,e);
}
lie_status lie_cuda_qwen_weights_create_shared(const lie_qwen_model_weights *host,const lie_cuda_qwen_weight_options *options,lie_cuda_memory *memory,lie_cuda_qwen_weights **out,lie_error *e) {
    if(!memory)return fail(e,LIE_INVALID,"Missing shared CUDA weight allocator");
    return create(host,NULL,options,memory,out,e);
}
lie_status qww_create_native(lie_qwen_model_weights *host,const lie_cuda_qwen_weight_options *options,lie_cuda_memory *memory,lie_cuda_qwen_weights **out,lie_error *e) {
    if(!memory)return fail(e,LIE_INVALID,"Native CUDA loading requires a shared queued memory owner");
    return create(host,host,options,memory,out,e);
}
lie_status qww_check(const lie_cuda_qwen_weights *w,uint32_t allow_failed,lie_error *e) {return check(w,allow_failed!=0,e);}
lie_status qww_reserve(lie_cuda_qwen_weights *w,size_t n,lie_cuda_span *out,lie_error *e) {return reserve(w,n,out,e);}
lie_status qww_reader_open(lie_cuda_qwen_weights *w,uint64_t budget,lie_error *e) {
    lie_direct_reader_backend b={1,sizeof(b),w,direct_allocate,direct_release,direct_copy,direct_record,direct_wait,direct_drain};
    return lie_direct_reader_create(&b,budget,&w->reader,e);
}
lie_status qww_reader_close(lie_cuda_qwen_weights *w,lie_error *e) {return direct_close(w,e);}
lie_status qww_embedding(lie_cuda_qwen_weights *w,lie_error *e) {
    const lie_qwen_io_weights *binding=lie_qwen_model_weights_io(w->host);lie_qwen_io_weight_layout io;
    lie_status s=lie_qwen_io_weights_layout(binding,&io,e);return s==LIE_OK?direct_embedding(w,binding,io.embedding_raw,e):s;
}
static lie_status staging_begin(lie_cuda_qwen_weights *w,const lie_qwen_model_weight_group *g,lie_error *e) {
    if(w->staging || g->staging_bytes>w->options.staging_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight staging is unavailable");
    w->staging=malloc((size_t)g->staging_bytes);if(!w->staging)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate weight staging");
    w->staging_bytes=(size_t)g->staging_bytes;
    if(g->staging_bytes>w->state.peak_staging_bytes)w->state.peak_staging_bytes=g->staging_bytes;
    return LIE_OK;
}
static lie_status group_begin(lie_cuda_qwen_weights *w,uint32_t group,lie_qwen_model_weight_group *g,lie_error *e) {
    lie_status s=lie_qwen_model_weights_group(w->host,group,g,e);if(s!=LIE_OK)return s;
    uint64_t room=w->options.device_budget_bytes-w->state.device_bytes;
    if(g->packed_bytes>room || g->temporary_device_bytes>room-g->packed_bytes || g->staging_bytes>w->options.staging_budget_bytes ||
       g->payload_bytes>UINT64_MAX-w->state.source_bytes)return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight group exceeds loading budget");
    s=staging_begin(w,g,e);if(s!=LIE_OK)return s;
    w->current=group;w->cursor=0;
    s=allocate(w,&w->groups[group],(size_t)g->packed_bytes,e);
    if(s==LIE_OK && g->temporary_device_bytes)s=allocate(w,&w->temporary,(size_t)g->temporary_device_bytes,e);
    if(s!=LIE_OK) {w->state.failed=1;w->state.ready=0;}
    return s;
}
static lie_status staging_end(lie_cuda_qwen_weights *w,lie_error *e) {
    lie_status s=cuda_error(cudaStreamSynchronize(w->stream),e);if(s!=LIE_OK)return s;
    s=release(w,&w->temporary,e);if(s!=LIE_OK)return s;
    free(w->staging);w->staging=NULL;w->staging_bytes=0;
    return LIE_OK;
}
static lie_status group_end(lie_cuda_qwen_weights *w,uint32_t group,const lie_qwen_model_weight_group *g,lie_error *e) {
    if(w->cursor!=g->packed_bytes)return fail(e,LIE_INVALID,"CUDA weight arena does not match planned size");
    lie_status s=staging_end(w,e);if(s!=LIE_OK)return s;
    w->ready[group]=1;++w->state.loaded_groups;w->state.source_bytes+=g->payload_bytes;
    /* ALL borrows the actual existing main head. Publish/update the alias only
     * when both groups are ready, including arbitrary load/reload order. */
    if(w->mtp_group!=UINT32_MAX && w->ready[0] && w->ready[w->mtp_group] && !lie_qwen_model_weights_draft(w->host))
        w->draft.head=w->global.head;
    w->state.ready=w->state.loaded_groups==w->state.total_groups;return LIE_OK;
}
static lie_status load_group(lie_cuda_qwen_weights *w,uint32_t group,lie_error *e) {
    lie_qwen_model_weight_group g;lie_status s=group_begin(w,group,&g,e);if(s!=LIE_OK)return s;
    s=!group?global(w,e):group<=w->config->layers?layer(w,group-1,e):group==w->mtp_group?mtp(w,e):ple(w,group-1-w->config->layers,e);if(s!=LIE_OK)goto failed;
    s=group_end(w,group,&g,e);if(s==LIE_OK)return s;
failed:
    /* No partial group publication. Keep all storage until close has proved the
     * transfer stream drained, including failed copies/launches/drains. */
    w->state.failed=1;w->state.ready=0;return s;
}
lie_status lie_cuda_qwen_weights_load(lie_cuda_qwen_weights *w,uint32_t group,lie_error *e) {
    lie_status s=check(w,0,e);if(s!=LIE_OK)return s;
    if(w->native_host)return fail(e,LIE_INVALID,"Native CUDA weights require the complete native cold loader");
    if(w->loading || group>=w->state.total_groups || w->ready[group])return fail(e,LIE_INVALID,"Invalid or already loaded CUDA weight group");
    if(w->state.pins)return fail(e,LIE_INVALID,"CUDA weights have active consumers");
    return load_group(w,group,e);
}
static lie_status load_notice(const lie_cuda_qwen_weight_load_control *c,lie_cuda_qwen_weight_load_phase phase,uint32_t ordinal,lie_error *e) {
    return c && c->before?c->before(c->context,phase,ordinal,e):LIE_OK;
}
static lie_status load_text(lie_cuda_qwen_weights *w,const lie_cuda_qwen_weight_load_control *input,uint32_t direct,uint64_t reader_budget,lie_error *e) {
    lie_status s=check(w,0,e);if(s!=LIE_OK)return s;
    if(w->native_host)return fail(e,LIE_INVALID,"Native CUDA weights cannot select legacy text preparation");
    if(w->loading || w->state.pins || w->state.loaded_groups || w->state.device_bytes || w->staging ||
       (input && ((uintptr_t)input%_Alignof(lie_cuda_qwen_weight_load_control) ||
                  input->abi_version!=1 || input->struct_bytes!=sizeof(*input))))
        return fail(e,LIE_INVALID,"Whole text loading requires a fresh unpinned CUDA store");
    lie_cuda_qwen_weight_load_control control={0};if(input)control=*input;
    lie_qwen_model_weight_info info;s=lie_qwen_model_weights_info(w->host,&info,e);if(s!=LIE_OK)return s;
    uint64_t temporary=0;
    for(uint32_t i=0;i<w->state.total_groups;++i) {
        lie_qwen_model_weight_group g;s=lie_qwen_model_weights_group(w->host,i,&g,e);if(s!=LIE_OK)return s;
        if(g.temporary_device_bytes>temporary)temporary=g.temporary_device_bytes;
    }
    if(info.packed_bytes>w->options.device_budget_bytes || temporary>w->options.device_budget_bytes-info.packed_bytes ||
       info.staging_bytes>w->options.staging_budget_bytes || info.payload_bytes>UINT64_MAX-w->state.source_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Whole text weights exceed the complete loading envelope");
    lie_cuda_qwen_weight_reader_sizes reader_plan;
    if(direct) {
        s=lie_cuda_qwen_weights_reader_plan(w->host,&reader_plan,e);if(s!=LIE_OK)return s;
        if(reader_budget<reader_plan.total_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Whole text loading excludes the original direct reader envelope");
    }
    w->loading=1;lie_qwen_model_weight_group global_group;lie_qwen_io_weight_layout io;
#define LOAD_TRY(x) do {s=(x);if(s!=LIE_OK)goto failed_text;} while(0)
    if(direct) {
        lie_direct_reader_backend b={1,sizeof(b),w,direct_allocate,direct_release,direct_copy,direct_record,direct_wait,direct_drain};
        LOAD_TRY(lie_direct_reader_create(&b,reader_budget,&w->reader,e));
    }
    LOAD_TRY(load_notice(&control,LIE_QW_LOAD_EMBEDDING,0,e));
    if(direct) {
        LOAD_TRY(lie_qwen_model_weights_group(w->host,0,&global_group,e));w->current=0;w->cursor=0;
        LOAD_TRY(allocate(w,&w->groups[0],(size_t)global_group.packed_bytes,e));
    } else LOAD_TRY(group_begin(w,0,&global_group,e));
    const lie_qwen_io_weights *binding=lie_qwen_model_weights_io(w->host);
    LOAD_TRY(lie_qwen_io_weights_layout(binding,&io,e));
    if(direct)LOAD_TRY(direct_embedding(w,binding,io.embedding_raw,e));
    else LOAD_TRY(matrix(w,READ_IO,binding,0,io.embedding_raw,io.embedding_raw,0,&w->global.embedding,e));
    size_t embedding_end=w->cursor;if(!direct)LOAD_TRY(staging_end(w,e));
    uint32_t ordinal=0;
    for(uint32_t i=0;i<w->config->layers;++i) {
        LOAD_TRY(load_notice(&control,LIE_QW_LOAD_DECODER,i,e));LOAD_TRY(load_group(w,i+1,e));
        if(ordinal<w->config->ple_count && w->config->ple_layers[ordinal]==i) {
            LOAD_TRY(load_notice(&control,LIE_QW_LOAD_PLE,ordinal,e));
            LOAD_TRY(load_group(w,1+w->config->layers+ordinal,e));++ordinal;
        }
    }
    if(ordinal!=w->config->ple_count) {s=fail(e,LIE_INVALID,"Text loading missed an attached PLE table");goto failed_text;}
    LOAD_TRY(load_notice(&control,LIE_QW_LOAD_MIXER,0,e));LOAD_TRY(staging_begin(w,&global_group,e));w->current=0;
    /* Preserve historical arena offsets while executing mixer before head. */
    size_t head_at=(embedding_end+15u)&~(size_t)15u;
    size_t mixer_at=(head_at+io.head_frag.bytes+15u)&~(size_t)15u;
    w->cursor=mixer_at;LOAD_TRY(hc(w,lie_qwen_model_weights_mixer(w->host),&w->global.mixer,e));
    size_t global_end=w->cursor;
    LOAD_TRY(load_notice(&control,LIE_QW_LOAD_HEAD,0,e));w->cursor=head_at;
    LOAD_TRY(matrix(w,READ_IO,binding,1,io.head_raw,io.head_frag,1,&w->global.head,e));
    if(w->cursor>mixer_at) {s=fail(e,LIE_INVALID,"Text head overlaps final mixer storage");goto failed_text;}
    w->cursor=global_end;LOAD_TRY(group_end(w,0,&global_group,e));
    if(w->mtp_group!=UINT32_MAX) {LOAD_TRY(load_notice(&control,LIE_QW_LOAD_MTP,0,e));LOAD_TRY(load_group(w,w->mtp_group,e));}
    if(direct)LOAD_TRY(direct_close(w,e));
    w->loading=0;return LIE_OK;
failed_text:w->loading=0;w->state.failed=1;w->state.ready=0;return s;
#undef LOAD_TRY
}
lie_status lie_cuda_qwen_weights_load_text(lie_cuda_qwen_weights *w,const lie_cuda_qwen_weight_load_control *input,lie_error *e) {
    return load_text(w,input,0,0,e);
}
lie_status lie_cuda_qwen_weights_load_text_direct(lie_cuda_qwen_weights *w,const lie_cuda_qwen_weight_load_control *input,uint64_t budget,lie_error *e) {
    return load_text(w,input,1,budget,e);
}
lie_status lie_cuda_qwen_weights_unload(lie_cuda_qwen_weights *w,uint32_t group,lie_error *e) {
    lie_status s=check(w,0,e);if(s!=LIE_OK)return s;
    if(w->native_host)return fail(e,LIE_INVALID,"Native CUDA weights retire as one complete store");
    if(w->loading || group>=w->state.total_groups || !w->ready[group])return fail(e,LIE_INVALID,"CUDA weight group is not loaded");
    if(w->state.pins)return fail(e,LIE_INVALID,"CUDA weights have active consumers");
    s=release(w,&w->groups[group],e);
    if(s!=LIE_OK) { w->state.failed=1;w->state.ready=0;return s; }
    forget(w,group);return LIE_OK;
}
lie_status lie_cuda_qwen_weights_snapshot(lie_cuda_qwen_weights *w,lie_cuda_qwen_weight_state *out,lie_error *e) {
    lie_status s=check(w,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight state output");
    *out=w->state;return LIE_OK;
}
lie_status lie_cuda_qwen_weights_arrays_snapshot(lie_cuda_qwen_weights *w,lie_cuda_qwen_weight_array_state *out,lie_error *e) {
    lie_status s=check(w,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing native weight array ownership output");
    lie_cuda_qwen_weight_array_state state={.native=w->native_host!=NULL,.allocated_slots=w->native_array_count,
        .capacity=w->native_array_capacity,.metadata_bytes=sizeof(*w)+(uint64_t)w->native_array_capacity*sizeof(lie_cuda_span)};
    uint32_t rope_live=0;
    for(uint32_t i=0;i<w->native_array_count;++i) {
        lie_cuda_span a=w->native_arrays[i];if(!a.data)continue;
        if(a.bytes>UINT64_MAX-state.live_device_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Native weight array accounting overflows");
        ++state.live_arrays;state.live_device_bytes+=a.bytes;
        if(a.data==w->global.inv_freq.data && a.bytes==w->global.inv_freq.bytes)rope_live=1;
    }
    if(rope_live) {
        for(uint32_t i=0;i<w->config->layers;++i) {
            const lie_cuda_qwen_branch_weights *b=&w->layer[i].branch;
            state.shared_rope_bindings+=b->separate_parameters==1 && b->parameter_arrays[4].data==w->global.inv_freq.data &&
                b->parameter_arrays[4].bytes==w->global.inv_freq.bytes;
        }
        const lie_cuda_qwen_branch_weights *b=&w->mtp.layer.branch;
        state.shared_rope_bindings+=w->mtp_group!=UINT32_MAX && b->separate_parameters==1 &&
            b->parameter_arrays[4].data==w->global.inv_freq.data && b->parameter_arrays[4].bytes==w->global.inv_freq.bytes;
    }
    *out=state;return LIE_OK;
}
lie_status lie_cuda_qwen_weights_pin(lie_cuda_qwen_weights *w,lie_error *e) {
    lie_status s=check(w,0,e);if(s!=LIE_OK)return s;
    if(w->loading)return fail(e,LIE_INVALID,"CUDA weights are loading the text backbone");
    if(w->native_host && !w->state.ready)return fail(e,LIE_INVALID,"Native CUDA weights are not completely loaded");
    if(w->state.pins==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight pin counter exhausted");
    ++w->state.pins;return LIE_OK;
}
lie_status lie_cuda_qwen_weights_unpin(lie_cuda_qwen_weights *w,lie_error *e) {
    lie_status s=check(w,1,e);if(s!=LIE_OK)return s;
    if(!w->state.pins)return fail(e,LIE_INVALID,"CUDA weight store has no consumer pin");
    --w->state.pins;return LIE_OK;
}
const lie_cuda_qwen_global_weights *lie_cuda_qwen_weights_global(const lie_cuda_qwen_weights *w) {
    return check(w,0,NULL)==LIE_OK && w->state.pins && w->ready[0]?&w->global:NULL;
}
const lie_qwen_model_weights *lie_cuda_qwen_weights_catalogue(const lie_cuda_qwen_weights *w) {
    return check(w,0,NULL)==LIE_OK?w->host:NULL;
}
const lie_cuda_qwen_layer_weights *lie_cuda_qwen_weights_layer(const lie_cuda_qwen_weights *w,uint32_t i) {
    return check(w,0,NULL)==LIE_OK && w->state.pins && i<w->config->layers && w->ready[i+1]?&w->layer[i]:NULL;
}
const lie_cuda_qwen_ple_weights *lie_cuda_qwen_weights_ple(const lie_cuda_qwen_weights *w,uint32_t i) {
    return check(w,0,NULL)==LIE_OK && w->state.pins && i<w->config->ple_count && w->ready[1+w->config->layers+i]?&w->ple[i]:NULL;
}
const lie_cuda_qwen_mtp_weights *lie_cuda_qwen_weights_mtp(const lie_cuda_qwen_weights *w) {
    return check(w,0,NULL)==LIE_OK && w->state.pins && w->mtp_group!=UINT32_MAX && w->ready[w->mtp_group]?&w->mtp:NULL;
}
const lie_cuda_qwen_draft_weights *lie_cuda_qwen_weights_draft(const lie_cuda_qwen_weights *w) {
    return check(w,0,NULL)==LIE_OK && w->state.pins && w->mtp_group!=UINT32_MAX && w->ready[0] && w->ready[w->mtp_group]?&w->draft:NULL;
}
lie_status lie_cuda_qwen_weights_draft_map_host(const lie_cuda_qwen_weights *w,const uint32_t **out,uint32_t *count,lie_error *e) {
    lie_status r=check(w,0,e);if(r!=LIE_OK)return r;
    if(!w->state.pins || w->mtp_group==UINT32_MAX || !w->ready[0] || !w->ready[w->mtp_group] || !out || !count ||
       (uintptr_t)out%_Alignof(uint32_t *) || (uintptr_t)count%_Alignof(uint32_t) ||
       sizeof(*out)>UINTPTR_MAX-(uintptr_t)out || sizeof(*count)>UINTPTR_MAX-(uintptr_t)count)
        return fail(e,LIE_INVALID,"Selected draft map requires pinned ready weights and valid output loans");
    uintptr_t a=(uintptr_t)out,b=(uintptr_t)count;
    if(a<=b?b-a<sizeof(*out):a-b<sizeof(*count))return fail(e,LIE_INVALID,"Aliased selected draft map outputs");
    uintptr_t owner=(uintptr_t)w;
    if((a<=owner?owner-a<sizeof(*out):a-owner<sizeof(*w)) ||
       (b<=owner?owner-b<sizeof(*count):b-owner<sizeof(*w)))return fail(e,LIE_INVALID,"Selected draft map outputs overlap weight owner");
    const lie_qwen_draft_weights *draft=lie_qwen_model_weights_draft(w->host);
    if(draft)return lie_qwen_draft_weights_map_host(draft,out,count,e);
    *out=NULL;*count=w->config->vocab;return LIE_OK;
}
lie_status lie_cuda_qwen_weights_close(lie_cuda_qwen_weights **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight store handle");
    if(!*out)return LIE_OK;
    lie_cuda_qwen_weights *w=*out;lie_status s=check(w,1,e);if(s!=LIE_OK)return s;
    if(w->loading || w->state.pins)return fail(e,LIE_INVALID,"CUDA weights have active consumers or loading work");
    if(w->native_close) {s=w->native_close(w,e);if(s!=LIE_OK)goto failed;}
    s=cuda_error(cudaStreamSynchronize(w->stream),e);if(s!=LIE_OK)goto failed;
    s=direct_close(w,e);if(s!=LIE_OK)goto failed;
    free(w->staging);w->staging=NULL;w->staging_bytes=0;
    s=release(w,&w->temporary,e);if(s!=LIE_OK)goto failed;
    for(uint32_t i=0;i<w->native_array_count;++i) {s=release(w,w->native_arrays+i,e);if(s!=LIE_OK)goto failed;}
    for(unsigned i=0;i<w->state.total_groups;++i) { s=release(w,&w->groups[i],e);if(s!=LIE_OK)goto failed;forget(w,i); }
    s=w->memory?lie_cuda_memory_unpin(w->memory,e):cuda_error(cudaStreamDestroy(w->stream),e);if(s!=LIE_OK)goto failed;
    free(w->native_arrays);free(w);*out=NULL;return LIE_OK;
failed:w->state.failed=1;w->state.ready=0;if(w->native_host)w->native_state.failed=1;return s;
}
