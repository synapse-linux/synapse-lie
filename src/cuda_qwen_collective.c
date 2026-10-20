/* SPDX-License-Identifier: MIT */
/* Original collective forward ownership. No CPU model arithmetic. */
#include "cuda_qwen_collective_internal.h"
#include "cuda_qwen_gdn_internal.h"
#include "cuda_gdn_cycle_internal.h"
#include <cuda_runtime_api.h>
#include <sys/epoll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status s,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s;}
static lie_status result(cudaError_t ce,lie_error *e) {return ce==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));}
static lie_status retire_queued_gdn(lie_cuda_qwen_collective *p,lie_error *e) {
    if(!p->queued_gdn_active)return LIE_OK;
    lie_status accepted=LIE_OK,r;
    if(!p->queued_gdn_settled) {
        uint32_t done=0;r=lie_cuda_completion_observe(p->gdn_completion,p->gdn_completion_ticket,&done,e);
        if(r!=LIE_OK || !done)return r;
        done=0;accepted=lie_cuda_gdn_cycle_accept_poll(p->queued_gdn_cycle,p->queued_gdn_ticket,&done,e);
        if(!done)return accepted;
        /* The GDN result and its table loans are already settled. If bridge
         * retirement fails, a later close must retry only that bridge. */
        p->queued_gdn_ticket=(lie_pending_rows_ticket){0};p->queued_gdn_cycle=NULL;p->queued_gdn_settled=1;
    }
    r=lie_cuda_completion_retire(p->gdn_completion,p->gdn_completion_ticket,e);if(r!=LIE_OK)return r;
    p->gdn_completion_ticket=(lie_cuda_completion_ticket){0};
    p->queued_gdn_active=p->queued_gdn_settled=0;
    return accepted;
}
static uint64_t aligned(uint64_t x) {return (x+15)&~UINT64_C(15);}
static uint64_t flag_bytes(const lie_cuda_qwen_buffers_layout *b) {return aligned((uint64_t)(b->options.rows+16)*5*4);}
static uint64_t table_bytes(const lie_cuda_qwen_slots_layout *s) {
    return aligned((uint64_t)(s->gdn.core.max_rows*2+s->options.slots*3)*4)+aligned((uint64_t)s->state.attention_layers*6*s->options.slots*8);
}
static uint64_t mtp_table_bytes(const lie_cuda_qwen_slots_layout *s) {
    if(!s->state.has_mtp)return 0;
    uint64_t rows=s->buffers.roles[LIE_QWB_DRAFT].options.rows,slots=s->options.slots;
    return aligned((rows*2+slots*3)*4)+aligned(slots*6*8);
}
lie_status lie_cuda_qwen_collective_plan(const lie_qwen_model_weights *host,const lie_cuda_qwen_collective_options *o,lie_cuda_qwen_collective_sizes *out,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(!c || !o || !out || o->abi_version!=LIE_CUDA_QWEN_COLLECTIVE_ABI || o->struct_bytes!=sizeof(*o) || !o->slots || o->slots>LIE_QCOL_SLOTS ||
       (o->kv_bits!=0 && o->kv_bits!=4 && o->kv_bits!=8) || c->ple_count>1 || c->heads!=24 || c->kv_heads!=2 || c->head_dim!=256 || c->index_heads!=4 ||
       c->index_dim!=128 || c->index_ratio!=4 || c->index_budget!=2048 || c->conv_kernel!=4)
        return fail(e,LIE_INVALID,"Unsupported original collective text geometry");
    lie_cuda_qwen_slots_options so={1,sizeof(so),o->slots,o->depth,o->prefill_rows,o->capacity,o->kv_bits,1,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    lie_cuda_qwen_collective_sizes z={0};TRY(lie_cuda_qwen_slots_plan(c,&so,&z.slots,e));
    uint64_t tables=table_bytes(&z.slots),control=LIE_QCOL_FLAGS*(flag_bytes(&z.slots.buffers.roles[LIE_QWB_DECODE])+flag_bytes(&z.slots.buffers.roles[LIE_QWB_PREFILL]));
    tables+=mtp_table_bytes(&z.slots);
    if(z.slots.state.has_mtp)control+=LIE_QCOL_FLAGS*flag_bytes(&z.slots.buffers.roles[LIE_QWB_DRAFT]);
    z.temporary_bytes=(uint64_t)o->prefill_rows*((uint64_t)c->key_heads*128*8+(uint64_t)c->value_heads*128*4+(uint64_t)c->value_heads*8);
    uint64_t prep=lie_cuda_hc_upmix_scratch_bytes();if(lie_cuda_hc_write_norm_scratch_bytes()>prep)prep=lie_cuda_hc_write_norm_scratch_bytes();
    if(z.temporary_bytes<prep)z.temporary_bytes=prep;
    z.device_bytes=z.slots.admitted_device_bytes+control+tables+z.temporary_bytes;
    z.device_bytes+=(uint64_t)o->slots*c->hidden*c->hc_streams*2;
    z.pinned_bytes=z.slots.pinned_bytes+128+tables;
    uint64_t policy;TRY(lie_qcol_policy_plan(o->slots,o->depth,&policy,e));
    z.metadata_bytes=z.slots.metadata_bytes+sizeof(lie_cuda_qwen_collective)+(uint64_t)z.slots.buffers.roles[LIE_QWB_PREFILL].options.rows*c->ngram_heads*2*8+2u*lie_cuda_completion_storage()+lie_wake_storage()+policy;
    size_t verification;TRY(lie_draft_accept_plan(o->depth+1,&verification,e));
    z.metadata_bytes+=verification+(uint64_t)(o->depth+1)*(2+o->slots)*4+(uint64_t)o->slots*(o->depth+1)*16;
    if(z.slots.state.has_mtp)z.metadata_bytes+=(uint64_t)o->prefill_rows*2*4;
    if(z.slots.state.has_mtp) {
        lie_draft_chain_options d={LIE_DRAFT_ABI,sizeof(d),o->slots,o->depth,c->vocab,SIZE_MAX};size_t n;
        TRY(lie_draft_chain_plan(&d,&n,e));z.metadata_bytes+=n+(uint64_t)o->slots*(o->depth+1)*4;
    }
    if(z.device_bytes<z.slots.admitted_device_bytes || z.device_bytes>o->device_budget_bytes || z.pinned_bytes>o->pinned_budget_bytes || z.metadata_bytes>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original collective exceeds its admitted budgets");
    *out=z;return LIE_OK;
}
lie_status lie_qcol_owner(lie_cuda_qwen_collective *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original collective owner");
    if(p->request_callback)return fail(e,LIE_INVALID,"Original request callback cannot reenter the collective");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original collective belongs to another thread");
    int d;TRY(result(cudaGetDevice(&d),e));if(d!=p->device)return fail(e,LIE_WRONG_OWNER,"Original collective belongs to another device");
    if(!failed && p->phase==LIE_QCOL_FAILED)return fail(e,LIE_BACKEND_FAILED,"Original collective is poisoned");
    if(!failed && p->queued_gdn_active) {lie_status r=retire_queued_gdn(p,e);
        if(r!=LIE_OK){p->verify_valid=p->verify_pending=0;p->phase=LIE_QCOL_FAILED;return r;}}
    if(!failed && p->warm_active && !p->warm_call)return fail(e,LIE_INVALID,"Original warmup exclusively owns inference progress");
    return LIE_OK;
}
lie_status lie_qcol_allocate(lie_cuda_qwen_collective *p,uint64_t n,lie_cuda_span *s,lie_error *e) {
    if(s->data || s->bytes)return fail(e,LIE_INVALID,"Collective temporary is still borrowed");
    void *v=NULL;lie_status r=lie_cuda_memory_allocate(p->memory,n,&v,e);*s=(lie_cuda_span){v,v?n:0};return r;
}
lie_status lie_qcol_retire(lie_cuda_qwen_collective *p,lie_cuda_span *s,lie_error *e) {
    if(!s->data)return LIE_OK;
    TRY(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){s->data,s->bytes},e));*s=(lie_cuda_span){0};return LIE_OK;
}
lie_status lie_qcol_prepare(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_cuda_gdn_prepare(&p->gdn_launch,e));TRY(lie_cuda_gdn_io_prepare(&p->gdn_io_launch,e));TRY(lie_cuda_experts_prepare_shared(p->kernel_setup,&p->experts,e));TRY(lie_cuda_window_shift_prepare(&p->shift,e));
    int major,minor,sms,threads;
    TRY(result(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,p->device),e));TRY(result(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,p->device),e));
    TRY(result(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,p->device),e));TRY(result(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,p->device),e));
    uint64_t n=lie_cuda_hc_upmix_scratch_bytes();if(lie_cuda_hc_write_norm_scratch_bytes()>n)n=lie_cuda_hc_write_norm_scratch_bytes();
    TRY(lie_qcol_allocate(p,n,p->temporary,e));
    TRY(lie_cuda_hc_write_norm_prepare(p->device,major,minor,(uint32_t)sms,(uint32_t)threads,p->stream,p->temporary[0],&p->write_norm,e));
    if(p->options.prefill_rows>=512 && p->c->hidden==2560 && p->c->hc_streams==4 && p->c->hc_lowrank==320)
        TRY(lie_cuda_hc_upmix_prepare(p->device,major,minor,(uint32_t)sms,(uint32_t)threads,p->stream,p->temporary[0],&p->upmix,e));
    return lie_qcol_retire(p,p->temporary,e);
}
lie_status lie_cuda_qwen_collective_create(lie_cuda_qwen_weights *weights,lie_cuda_memory *memory,lie_io *io,lie_qwen_ple_pipeline *pipeline,
    const lie_cuda_qwen_collective_options *o,lie_cuda_qwen_collective **out,lie_error *e) {
    lie_memory_live_options live;TRY(lie_memory_live_options_parse(NULL,&live,e));
    return lie_cuda_qwen_collective_create_with_memory(weights,memory,io,pipeline,o,&live,out,e);
}
lie_status lie_cuda_qwen_collective_create_with_memory(lie_cuda_qwen_weights *weights,lie_cuda_memory *memory,lie_io *io,lie_qwen_ple_pipeline *pipeline,
    const lie_cuda_qwen_collective_options *o,const lie_memory_live_options *live,lie_cuda_qwen_collective **out,lie_error *e) {
    if(!out || *out || !memory || !io || !pipeline)return fail(e,LIE_INVALID,"Invalid collective construction loans");
    if(!live || live->abi_version!=LIE_MEMORY_LIVE_ABI || live->struct_bytes!=sizeof(*live))return fail(e,LIE_INVALID,"Invalid collective memory reserve");
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(weights);lie_cuda_qwen_collective_sizes sizes;TRY(lie_cuda_qwen_collective_plan(host,o,&sizes,e));
    lie_cuda_qwen_weight_state ws;TRY(lie_cuda_qwen_weights_snapshot(weights,&ws,e));if(!ws.ready || ws.failed)return fail(e,LIE_INVALID,"Collective requires all text weights resident");
    int device;TRY(result(cudaGetDevice(&device),e));lie_cuda_qwen_collective *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate collective metadata");
    *out=p;p->completion_mux_fd=-1;p->owner=pthread_self();p->device=device;p->phase=LIE_QCOL_FAILED;p->options=*o;p->sizes=sizes;p->weights=weights;p->memory=memory;p->host=host;p->c=lie_qwen_model_weights_config(host);p->io=io;p->pipeline=pipeline;p->live_options=*live;
    TRY(lie_cuda_qwen_weights_pin(weights,e));p->weights_pinned=1;TRY(lie_cuda_memory_pin(memory,&p->stream,e));p->memory_pinned=1;
    TRY(lie_cuda_memory_kernel_setup(memory,&p->kernel_setup,e));
    uint32_t max_rows=sizes.slots.buffers.roles[LIE_QWB_PREFILL].options.rows;
    TRY(lie_qwen_ple_pipeline_pin(pipeline,host,io,max_rows,e));p->pipeline_pinned=1;
    lie_cuda_qwen_slots_options so=sizes.slots.options;TRY(lie_cuda_qwen_slots_create(p->c,&so,memory,&p->slots,e));TRY(lie_cuda_qwen_slots_hold(p->slots,&p->view,e));p->slots_held=1;
    p->batch[0].b=p->view.buffers[LIE_QWB_DECODE];p->batch[1].b=p->view.buffers[LIE_QWB_PREFILL];
    if(sizes.slots.state.has_mtp) {p->mtp.b=p->view.buffers[LIE_QWB_DRAFT];p->mtp.mtp=1;}
    uint64_t bytes=0;for(unsigned i=0;i<2;++i)bytes+=LIE_QCOL_FLAGS*flag_bytes(p->batch[i].b.layout);
    if(sizes.slots.state.has_mtp)bytes+=LIE_QCOL_FLAGS*flag_bytes(p->mtp.b.layout);
    TRY(lie_qcol_allocate(p,bytes,&p->controls,e));uint64_t at=0;
    for(unsigned i=0;i<2;++i)for(unsigned f=0;f<LIE_QCOL_FLAGS;++f) {uint64_t n=flag_bytes(p->batch[i].b.layout);p->batch[i].flags[f]=lie_qcol_slice(p->controls,at,n);at+=n;}
    if(sizes.slots.state.has_mtp)for(unsigned f=0;f<LIE_QCOL_FLAGS;++f) {uint64_t n=flag_bytes(p->mtp.b.layout);p->mtp.flags[f]=lie_qcol_slice(p->controls,at,n);at+=n;}
    bytes=128+table_bytes(&sizes.slots)+mtp_table_bytes(&sizes.slots);void *v=NULL;cudaError_t ce=cudaMallocHost(&v,(size_t)bytes);p->pinned=(lie_cuda_span){v,v?bytes:0};TRY(result(ce,e));
    p->ngram_ids=calloc((size_t)max_rows*p->c->ngram_heads*2,sizeof(uint64_t));if(!p->ngram_ids)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate collective n-gram indices");
    TRY(lie_draft_accept_plan(o->depth+1,&p->verify_workspace_bytes,e));
    p->verify_workspace=calloc(1,p->verify_workspace_bytes);
    p->verify_parents=calloc((size_t)o->depth+1,sizeof(int32_t));
    p->verify_path=calloc((size_t)o->depth+1,sizeof(uint32_t));
    p->verify_tokens=calloc((size_t)o->slots*(o->depth+1),sizeof(int32_t));
    p->verify_rows=calloc((size_t)o->slots*(o->depth+1),sizeof(int64_t));
    p->verify_positions=calloc((size_t)o->slots*(o->depth+1),sizeof(uint64_t));
    if(!p->verify_workspace || !p->verify_parents || !p->verify_path || !p->verify_tokens || !p->verify_rows || !p->verify_positions)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate collective verification metadata");
    for(uint32_t i=0;i<=o->depth;++i)p->verify_parents[i]=(int32_t)i-1;
    if(sizes.slots.state.has_mtp) {p->absorb_tokens=calloc((size_t)o->prefill_rows*2,sizeof(int32_t));if(!p->absorb_tokens)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate immutable prompt MTP metadata");p->prompt_tokens=p->absorb_tokens+o->prefill_rows;}
    if(sizes.slots.state.has_mtp) {
        lie_draft_chain_options d={LIE_DRAFT_ABI,sizeof(d),o->slots,o->depth,p->c->vocab,SIZE_MAX};
        TRY(lie_draft_chain_create(&d,&p->draft_chain,e));
        p->draft_keep=calloc((size_t)o->slots*(o->depth+1),sizeof(int32_t));
        if(!p->draft_keep)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate kept draft row metadata");
    }
    lie_wake_options wake={10,SIZE_MAX};TRY(lie_cuda_completion_create(p->stream,&wake,&p->completion,e));
    TRY(lie_cuda_completion_create(p->stream,&wake,&p->gdn_completion,e));
    p->completion_mux_fd=epoll_create1(EPOLL_CLOEXEC);
    if(p->completion_mux_fd<0)return fail(e,LIE_RESOURCE_LIMIT,"Cannot create collective completion multiplexer");
    const lie_cuda_completion *bridges[]={p->completion,p->gdn_completion};
    for(unsigned i=0;i<2;++i)for(unsigned kind=0;kind<2;++kind) {
        int fd=lie_cuda_completion_fd(bridges[i],kind);
        struct epoll_event event={.events=EPOLLIN,.data.u32=i*2u+kind};
        if(fd<0 || epoll_ctl(p->completion_mux_fd,EPOLL_CTL_ADD,fd,&event))
            return fail(e,LIE_BACKEND_FAILED,"Cannot register collective completion wake");
    }
    for(uint32_t i=0;i<o->slots;++i) {
        p->capacities[i]=sizes.slots.state.initial_capacity;TRY(lie_pending_rows_add(p->view.gdn.core,i+1,e));
        uint32_t nl=sizes.slots.state.linear_layers;uint64_t bytes=p->view.states[i].conv.bytes/nl;
        for(uint32_t li=0;li<nl;++li)p->windows[i][li]=lie_qcol_slice(p->view.states[i].conv,li*bytes,bytes);
        p->windows[i][nl]=p->view.states[i].ple_tail;
    }
    TRY(lie_qcol_policy_create(p,e));TRY(lie_qcol_prepare(p,e));p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
lie_status lie_qcol_cache_resize(lie_cuda_qwen_collective *p,uint32_t slot,uint32_t need,lie_error *e) {
    TRY(lie_qcol_prefix_check(p,e));
    lie_qwen_owned_slot *st=p->slots->states+slot;
    TRY(lie_cache_storage_resize(st->base,need,p->positions[slot],e));uint32_t done=0;while(!done)TRY(lie_cache_storage_step(st->base,&done,e));
    lie_cache_storage_status status;TRY(lie_cache_storage_snapshot(st->base,&status,e));
    if(st->head) {TRY(lie_cache_storage_resize(st->head,status.positions,p->mtp_positions[slot],e));done=0;while(!done)TRY(lie_cache_storage_step(st->head,&done,e));}
    for(uint32_t li=0;li<p->view.layout->state.attention_layers;++li)for(unsigned f=0;f<6;++f) {
        lie_cache_buffer v;TRY(lie_cache_storage_borrow(st->base,li,f,&v,e));p->slots->views[slot].cache[li][f]=(lie_cuda_span){v.data,v.bytes};}
    if(st->head)for(unsigned f=0;f<6;++f) {lie_cache_buffer v;TRY(lie_cache_storage_borrow(st->head,0,f,&v,e));p->slots->views[slot].head_cache[f]=(lie_cuda_span){v.data,v.bytes};}
    p->capacities[slot]=status.positions;
    return LIE_OK;
}
lie_status lie_qcol_tables(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_qcol_batch *b=p->batch;if(!b->rows)return LIE_OK;
    uint32_t nl=p->view.layout->state.linear_layers,na=p->view.layout->state.attention_layers;
    uint64_t cv=(uint64_t)3*(2*p->c->key_heads+p->c->value_heads)*128*2,rv=(uint64_t)p->c->value_heads*128*128*4;
    lie_pending_rows_input inputs[LIE_QCOL_SLOTS];
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment s=b->segments[i];const lie_cuda_qwen_slot_view *st=p->view.states+s.slot;inputs[i]=(lie_pending_rows_input){s.slot+1,s.rows};
        for(uint32_t li=0;li<nl;++li) {p->conv[i][li]=lie_qcol_slice(st->conv,li*cv,cv);p->rec[i][li]=lie_qcol_slice(st->rec,((uint64_t)st->cur[li]*nl+li)*rv,rv);}
        p->gdn_states[i]=(lie_cuda_gdn_pending_state){s.slot+1,{p->conv[i],(uint64_t)nl*sizeof(lie_cuda_span)},{p->rec[i],(uint64_t)nl*sizeof(lie_cuda_span)}};
        for(uint32_t li=0;li<na;++li)for(unsigned f=0;f<6;++f) {lie_cuda_span v=st->cache[li][f];if(!p->options.kv_bits && (f==2 || f==3))v=(lie_cuda_span){0};p->cache[i][li][f]=(lie_row_pointer_loan){(uint64_t)(uintptr_t)v.data,v.bytes};}
        p->attn_segments[i]=(lie_row_tables_segment){p->positions[s.slot],s.rows,{p->cache[i],(uint64_t)na*6*sizeof(lie_row_pointer_loan)},{0}};
        p->attn_positions[i]=st->pos;p->attn_capacities[i]=p->capacities[s.slot];
    }
    /* Consecutive cohorts use independent round-control records. One earlier
     * acceptance may still own its result while this cohort begins. */
    p->active_gdn_cycle=p->next_gdn_cycle?p->slots->gdn->secondary_cycle:p->view.gdn.cycle;
    if(!p->active_gdn_cycle)return fail(e,LIE_BACKEND_FAILED,"Original shared GDN has no selected cycle");
    TRY(lie_pending_rows_begin(p->view.gdn.core,inputs,b->count,&p->ticket,e));p->cycle_active=1;
    TRY(lie_cuda_gdn_cycle_begin(p->active_gdn_cycle,p->ticket,(lie_cuda_span){p->gdn_states,(uint64_t)b->count*sizeof(*p->gdn_states)},e));
    if(!na)return LIE_OK;
    p->attn_tables=(lie_row_tables_args){1,sizeof(p->attn_tables),b->count,na,6,0,16,{p->attn_segments,(uint64_t)b->count*sizeof(lie_row_tables_segment)}};
    TRY(lie_row_tables_layout(&p->attn_tables,&p->attn_info,e));uint64_t ptr_at=128+aligned(p->attn_info.i32_bytes+(uint64_t)b->count*4);
    lie_row_tables_span ints={(char *)p->pinned.data+128,p->attn_info.i32_bytes},ptrs={(char *)p->pinned.data+ptr_at,p->attn_info.i64_bytes};
    TRY(lie_row_tables_pack(&p->attn_tables,ints,ptrs,(lie_row_tables_span){0},&p->attn_info,e));
    TRY(lie_qcol_allocate(p,ints.bytes,&p->attn_ints,e));TRY(lie_qcol_allocate(p,ptrs.bytes,&p->attn_ptrs,e));TRY(lie_qcol_allocate(p,(uint64_t)b->count*4,&p->attn_caps,e));
    void *caps=(char *)ints.data+ints.bytes;memcpy(caps,p->attn_capacities,(size_t)b->count*4);
    TRY(result(cudaMemcpyAsync(p->attn_ints.data,ints.data,(size_t)ints.bytes,cudaMemcpyHostToDevice,p->stream),e));
    TRY(result(cudaMemcpyAsync(p->attn_ptrs.data,ptrs.data,(size_t)ptrs.bytes,cudaMemcpyHostToDevice,p->stream),e));
    return result(cudaMemcpyAsync(p->attn_caps.data,caps,(size_t)b->count*4,cudaMemcpyHostToDevice,p->stream),e);
}
lie_status lie_qcol_mtp_tables(lie_cuda_qwen_collective *p,lie_qcol_batch *b,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(!b || !b->mtp || !b->b.layout || b->b.layout->options.prefill || !b->rows || !b->count || b->count>p->options.slots ||
       b->rows>b->b.layout->options.rows || !p->sizes.slots.state.has_mtp || p->mtp_ints.data || p->mtp_ptrs.data || p->mtp_caps.data)
        return fail(e,LIE_INVALID,"Invalid or still borrowed MTP decode tables");
    uint32_t rows=0,seen=0;
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment s=b->segments[i];
        if(s.slot>=p->options.slots || !s.rows || s.at!=rows || s.rows>b->rows-rows || (seen&(1u<<s.slot)) ||
           lie_qcol_mtp_first(p,b,s.slot)>p->capacities[s.slot] || s.rows>p->capacities[s.slot]-lie_qcol_mtp_first(p,b,s.slot))
            return fail(e,LIE_INVALID,"MTP segments exceed their independent cache capacity");
        rows+=s.rows;seen|=1u<<s.slot;
    }
    if(rows!=b->rows)return fail(e,LIE_INVALID,"MTP rows differ from staged segments");
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment s=b->segments[i];const lie_cuda_qwen_slot_view *st=p->view.states+s.slot;
        for(unsigned f=0;f<6;++f) {lie_cuda_span v=st->head_cache[f];if(!p->options.kv_bits && (f==2 || f==3))v=(lie_cuda_span){0};p->mtp_cache[i][f]=(lie_row_pointer_loan){(uint64_t)(uintptr_t)v.data,v.bytes};}
        p->mtp_segments[i]=(lie_row_tables_segment){lie_qcol_mtp_first(p,b,s.slot),s.rows,{p->mtp_cache[i],6*sizeof(lie_row_pointer_loan)},{0}};
        p->mtp_position_loans[i]=st->mtp_pos;p->mtp_capacities[i]=p->capacities[s.slot];
    }
    p->mtp_tables=(lie_row_tables_args){1,sizeof(p->mtp_tables),b->count,1,6,0,16,{p->mtp_segments,(uint64_t)b->count*sizeof(lie_row_tables_segment)}};
    TRY(lie_row_tables_layout(&p->mtp_tables,&p->mtp_info,e));
    uint64_t at=128+table_bytes(&p->sizes.slots),ptr_at=at+aligned(p->mtp_info.i32_bytes+(uint64_t)b->count*4);
    lie_row_tables_span ints={(char*)p->pinned.data+at,p->mtp_info.i32_bytes},ptrs={(char*)p->pinned.data+ptr_at,p->mtp_info.i64_bytes};
    if(at>p->pinned.bytes || ints.bytes>p->pinned.bytes-at || ptr_at>p->pinned.bytes || ptrs.bytes>p->pinned.bytes-ptr_at)
        return fail(e,LIE_INVALID,"MTP pinned table accounting differs from admitted plan");
    TRY(lie_row_tables_pack(&p->mtp_tables,ints,ptrs,(lie_row_tables_span){0},&p->mtp_info,e));
    TRY(lie_qcol_allocate(p,ints.bytes,&p->mtp_ints,e));TRY(lie_qcol_allocate(p,ptrs.bytes,&p->mtp_ptrs,e));TRY(lie_qcol_allocate(p,(uint64_t)b->count*4,&p->mtp_caps,e));
    void *caps=(char*)ints.data+ints.bytes;memcpy(caps,p->mtp_capacities,(size_t)b->count*4);
    TRY(result(cudaMemcpyAsync(p->mtp_ints.data,ints.data,(size_t)ints.bytes,cudaMemcpyHostToDevice,p->stream),e));
    TRY(result(cudaMemcpyAsync(p->mtp_ptrs.data,ptrs.data,(size_t)ptrs.bytes,cudaMemcpyHostToDevice,p->stream),e));
    return result(cudaMemcpyAsync(p->mtp_caps.data,caps,(size_t)b->count*4,cudaMemcpyHostToDevice,p->stream),e);
}
static lie_status gather(lie_cuda_qwen_collective *p,lie_qcol_batch *b,lie_error *e) {
    if(!b->rows)return LIE_OK;
    if(!b->ids_staged) {
        TRY(result(cudaMemcpyAsync(b->b.tensors[LIE_QWB_IDS].data,b->b.tensors[LIE_QWB_IDS_HOST].data,(size_t)b->rows*4,cudaMemcpyHostToDevice,p->stream),e));
        b->ids_staged=1;
    }
    if(!p->c->ple_count || b->io_segment==b->count)return LIE_OK;
    if(b->io_active || b->io_segment>b->count)return fail(e,LIE_INVALID,"Collective PLE segment is already active or outside batch");
    const lie_qwen_ngram *ng=lie_qwen_ple_weights_ngram(lie_qwen_model_weights_ple(p->host,0));lie_qwen_ngram_info ni;TRY(lie_qwen_ngram_get_info(ng,&ni,e));
    lie_qcol_segment s=b->segments[b->io_segment];int32_t history[32];for(uint32_t j=0;j<ni.n-1;++j)history[j]=(int32_t)p->view.states[s.slot].history[j];
    TRY(lie_qwen_ngram_ids(ng,history,(int32_t *)b->b.tensors[LIE_QWB_IDS_HOST].data+s.at,s.rows,p->ngram_ids,(size_t)s.rows*ni.heads,e));
    uint32_t accepted=0;TRY(lie_qwen_ple_pipeline_gather(p->pipeline,0,p->ngram_ids,s.rows*ni.heads,&b->io,&accepted,e));
    if(!accepted)return fail(e,LIE_RESOURCE_LIMIT,"Collective PLE read was not admitted");
    b->io_active=1;return LIE_OK;
}
static lie_status staged_copies_ready(lie_cuda_qwen_collective *p,uint32_t roles,uint32_t *ready,lie_error *e) {
    *ready=1;
    for(unsigned role=0;role<2;++role)if(roles&(1u<<role)) {
        cudaEvent_t event=p->batch[role].b.staged_event;
        if(!event){p->phase=LIE_QCOL_FAILED;return fail(e,LIE_BACKEND_FAILED,"Collective staging event is missing");}
        cudaError_t q=cudaEventQuery(event);
        if(q==cudaErrorNotReady){*ready=0;continue;}
        if(q!=cudaSuccess){p->phase=LIE_QCOL_FAILED;return result(q,e);}
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_stage_ready(lie_cuda_qwen_collective *p,uint32_t roles,uint32_t *ready,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(!ready || !roles || roles>3 || p->phase!=LIE_QCOL_IDLE || p->failed_prompt_mask || lie_qcol_request_active(p))
        return fail(e,LIE_INVALID,"Collective staging readiness requires an idle round");
    return staged_copies_ready(p,roles,ready,e);
}
/* MultiDecoder._pass/_round fail all selected prompt pieces when their
 * read-ahead, prompt staging, prompt-only compute or absorb fails. In a mixed
 * round, prompt staging failure keeps the already staged decode windows. A
 * mixed forward failure and an undrainable DEVICE operation retain the
 * poisoned-owner policy. */
static lie_status prompt_fail(lie_cuda_qwen_collective *p,lie_status cause,lie_error *e) {
    lie_qcol_batch *b=p->batch+1;
    if(!b->count || p->absorb_enabled)return cause;
    p->mixed_deferred=p->mixed_ahead_done=p->mixed_prefetch=0;
    uint32_t mask=0;
    for(uint32_t i=0;i<b->count;++i)mask|=1u<<b->segments[i].slot;
    p->failed_prompt_mask|=mask;p->prompt_failure_status=cause;
    p->prompt_failure_error=e?*e:(lie_error){0};
    if(e)*e=(lie_error){0};
    p->prompt_cancel_requested=0;p->phase=LIE_QCOL_PROMPT_CANCEL;
    return LIE_OK;
}
static lie_status prefetch(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,uint32_t *,lie_error *);
static lie_status begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t count,const lie_cuda_qwen_collective_window *future,uint32_t future_count,uint32_t with_prefetch,const lie_cuda_qwen_collective_absorb *absorb,uint32_t absorb_count,uint32_t with_absorb,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || p->failed_prompt_mask || !windows || !count || count>p->options.slots)return fail(e,LIE_INVALID,"Collective cannot begin these windows");
    if(p->ahead_prepared && (!with_prefetch || p->ahead_windows!=windows || p->ahead_count!=count ||
       p->ahead_future!=future || p->ahead_future_count!=future_count))
        return fail(e,LIE_INVALID,"Collective begin differs from prepared prompt read-ahead");
    if(future_count>p->options.slots || (future_count && !future))return fail(e,LIE_INVALID,"Invalid collective forecast windows");
    uint32_t used=0,rows[2]={0},ends=0,forecast_count=0;
    for(uint32_t i=0;i<count;++i) {const lie_cuda_qwen_collective_window *w=windows+i;
        if(w->slot>=p->options.slots || w->prefill>1 || w->logits>1 || !w->rows || !w->tokens || (used&(1u<<w->slot)) || w->rows>p->options.capacity-p->positions[w->slot] ||
           (!w->prefill && w->rows>p->options.depth+1) || (w->prefill && p->pending_kept[w->slot]))return fail(e,LIE_INVALID,"Invalid collective window or pending State");
        lie_qwen_request_slot_status request;TRY(lie_qwen_request_policy_slot(p->policy,w->slot,&request,e));
        if(request.waiting || request.done || request.phase!=(w->prefill?LIE_QWEN_REQUEST_SLOT_FILLING:LIE_QWEN_REQUEST_SLOT_LIVE) ||
           w->rows>p->capacities[w->slot]-p->positions[w->slot] ||
           (w->prefill && (w->rows>p->prompt_rows[w->slot]-p->positions[w->slot] ||
            w->logits!=(w->rows==p->prompt_rows[w->slot]-p->positions[w->slot]))))
            return fail(e,LIE_INVALID,"Collective window does not match an admitted request");
        used|=1u<<w->slot;rows[w->prefill]+=w->rows;ends+=w->prefill && w->logits;
        forecast_count+=p->c->ple_count && w->prefill && !w->logits;
        for(uint32_t j=0;j<w->rows;++j)if(w->tokens[j]<0 || (uint32_t)w->tokens[j]>=p->c->vocab)return fail(e,LIE_INVALID,"Collective token is outside vocabulary");
        if(w->prefill && p->source_counts[w->slot] && memcmp(w->tokens,p->source_prompts[w->slot]+p->positions[w->slot],(size_t)w->rows*4))
            return fail(e,LIE_INVALID,"Prompt window differs from admitted immutable source");
        if(w->prefill && p->source_draft[w->slot] && !with_absorb)
            return fail(e,LIE_INVALID,"Drafting text requests require original absorbing forward");
        TRY(lie_qcol_grammar_validate_forward(p,w,e));
    }
    if(rows[1]>p->options.prefill_rows || rows[0]>p->view.layout->gdn.core.max_rows || ends>16)return fail(e,LIE_RESOURCE_LIMIT,"Collective row capacity exceeded");
    TRY(lie_qcol_absorb_validate(p,windows,count,absorb,absorb_count,e));
    if(ends>UINT64_MAX-p->next_join_id)return fail(e,LIE_RESOURCE_LIMIT,"Collective join order exhausted");
    if(with_prefetch && future_count!=forecast_count)return fail(e,LIE_INVALID,"Every selected unfinished prompt requires its forecast");
    uint32_t future_used=0;
    for(uint32_t i=0;i<future_count;++i) {
        const lie_cuda_qwen_collective_window *f=future+i,*w=NULL;
        for(uint32_t j=0;j<count;++j)if(windows[j].slot==f->slot)w=windows+j;
        if(!w || !w->prefill || w->logits || f->prefill!=1 || !f->tokens || (future_used&(1u<<f->slot)))return fail(e,LIE_INVALID,"Forecast does not follow a selected unfinished prompt");
        uint32_t left=p->prompt_rows[w->slot]-p->positions[w->slot]-w->rows,take=left<p->options.prefill_rows?left:p->options.prefill_rows;
        if(f->rows!=take || f->logits!=(take==left))return fail(e,LIE_INVALID,"Forecast does not preserve original next-piece width");
        if(p->source_counts[f->slot] && memcmp(f->tokens,p->source_prompts[f->slot]+p->positions[f->slot]+w->rows,(size_t)take*4))
            return fail(e,LIE_INVALID,"Forecast differs from admitted immutable prompt");
        for(uint32_t j=0;j<f->rows;++j)if(f->tokens[j]<0 || (uint32_t)f->tokens[j]>=p->c->vocab)return fail(e,LIE_INVALID,"Forecast token is outside vocabulary");
        future_used|=1u<<f->slot;
    }
    /* Python stage synchronizes the previous staged event before it writes
     * pinned ids/PLE planes. Keep that lifetime boundary without blocking
     * the C17 owner; callers observe readiness before invoking begin. */
    uint32_t mixed_deferred=rows[0] && rows[1];
    if(mixed_deferred)for(uint32_t i=0;i<count;++i)if(windows[i].prefill && !p->source_counts[windows[i].slot])mixed_deferred=0;
    uint32_t staging_ready=0,staging_roles=mixed_deferred?1u:(rows[0]?1u:0u)|(rows[1]?2u:0u);
    TRY(staged_copies_ready(p,staging_roles,&staging_ready,e));
    if(!staging_ready)return fail(e,LIE_RESOURCE_LIMIT,"Previous collective staging copies still borrow HOST buffers");
    /* Everything below can submit ordered copies: uncertain failure poisons. */
    TRY(lie_qcol_replay_prepare(p,windows,count,e));
    p->phase=LIE_QCOL_FAILED;
    p->draft_valid=p->draft_initial=p->initial_mask=0;p->verify_valid=p->verify_pending=p->verify_count=0;p->sample_valid=p->sample_count=p->sample_joined=0;
    if(rows[1])for(uint32_t i=0;i<p->options.slots;++i) {
        lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,i,&s,e));
        if(s.phase==LIE_QWEN_REQUEST_SLOT_FILLING) {
            p->passed[i]=used&(1u<<i)?0:p->passed[i]==UINT64_MAX?UINT64_MAX:p->passed[i]+1;
        } else p->passed[i]=0;
    }
    for(unsigned r=0;r<2;++r) {lie_qcol_batch *b=p->batch+r;b->rows=b->count=b->ends_count=b->pending_active=b->staged=b->ids_staged=b->io_segment=0;b->pending=(lie_cuda_hc_writeback_args){0};}
    TRY(lie_qcol_absorb_begin(p,windows,count,absorb,absorb_count,e));
    p->absorb_enabled=with_absorb;
    p->layer=p->linear=p->embedded=p->head_rows[0]=p->head_rows[1]=p->commit_queued=0;
    for(uint32_t i=0;i<count;++i) {const lie_cuda_qwen_collective_window *w=windows+i;lie_qcol_batch *b=p->batch+w->prefill;
        b->segments[b->count++]=(lie_qcol_segment){w->slot,b->rows,w->rows,w->logits};
        p->kept[w->slot]=(int32_t)w->rows;
        if(!mixed_deferred || !w->prefill)
            memcpy((int32_t *)b->b.tensors[LIE_QWB_IDS_HOST].data+b->rows,w->tokens,(size_t)w->rows*4);
        b->rows+=w->rows;
        if(w->prefill && w->logits)b->ends[b->ends_count++]=b->rows-1;
    }
    TRY(lie_qcol_checkpoints_begin(p,e));
    TRY(gather(p,p->batch,e));
    uint32_t ahead_prepared=p->ahead_prepared;p->ahead_prepared=0;
    p->mixed_deferred=mixed_deferred;p->mixed_ahead_done=0;p->mixed_prefetch=with_prefetch;
    if(ahead_prepared && p->ahead_status!=LIE_OK) {
        if(e)*e=p->ahead_error;
        return prompt_fail(p,p->ahead_status,e);
    }
    if(!mixed_deferred && !ahead_prepared)for(uint32_t i=0;i<future_count;++i) {uint32_t accepted;lie_status r=prefetch(p,future+i,1,&accepted,e);
        if(r!=LIE_OK)return prompt_fail(p,r,e);}
    if(!mixed_deferred) {
        lie_status prompt_read=gather(p,p->batch+1,e);
        if(prompt_read!=LIE_OK)return prompt_fail(p,prompt_read,e);
    }
    p->phase=LIE_QCOL_IO;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t count,lie_error *e) {
    return begin(p,windows,count,NULL,0,0,NULL,0,0,e);
}
lie_status lie_cuda_qwen_collective_begin_prefetched(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t count,const lie_cuda_qwen_collective_window *future,uint32_t future_count,lie_error *e) {
    return begin(p,windows,count,future,future_count,1,NULL,0,0,e);
}
lie_status lie_cuda_qwen_collective_begin_absorbing(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t count,const lie_cuda_qwen_collective_window *future,uint32_t future_count,const lie_cuda_qwen_collective_absorb *absorb,uint32_t absorb_count,lie_error *e) {
    /* MultiDecoder._read_ahead derives the next piece from the immutable
     * admitted prompt. Generic callers without that source may still absorb
     * MTP streams; they simply have no future IDs to prefetch. */
    lie_cuda_qwen_collective_window generated[LIE_QCOL_SLOTS];
    if(!future_count && p && windows && count<=p->options.slots && p->c->ple_count) {
        for(uint32_t i=0;i<count && future_count<LIE_QCOL_SLOTS;++i) {
            const lie_cuda_qwen_collective_window *w=windows+i;
            if(w->slot>=p->options.slots || !w->prefill || w->logits || !p->source_prompts[w->slot] ||
               p->positions[w->slot]>p->prompt_rows[w->slot] || w->rows>p->prompt_rows[w->slot]-p->positions[w->slot])continue;
            uint32_t left=p->prompt_rows[w->slot]-p->positions[w->slot]-w->rows;
            if(!left)continue;
            uint32_t take=left<p->options.prefill_rows?left:p->options.prefill_rows;
            generated[future_count++]=(lie_cuda_qwen_collective_window){w->slot,1,take,take==left,
                p->source_prompts[w->slot]+p->positions[w->slot]+w->rows};
        }
        if(future_count)future=generated;
    }
    uint32_t with_prefetch=future_count || (p && p->ahead_prepared);
    return begin(p,windows,count,future,future_count,with_prefetch,absorb,absorb_count,1,e);
}
static lie_status prefetch(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t count,uint32_t *accepted,lie_error *e) {
    *accepted=0;if(!p->c->ple_count)return LIE_OK;
    if(lie_qwen_ple_pipeline_table_storage(p->pipeline,0)!=LIE_QWEN_PLE_SSD) {*accepted=1;return LIE_OK;}
    const lie_qwen_ngram *ng=lie_qwen_ple_weights_ngram(lie_qwen_model_weights_ple(p->host,0));lie_qwen_ngram_info ni;TRY(lie_qwen_ngram_get_info(ng,&ni,e));
    uint32_t rows=0,used=0;
    for(uint32_t i=0;i<count;++i) {const lie_cuda_qwen_collective_window *w=windows+i;
        if(w->slot>=p->options.slots || w->prefill!=1 || !w->rows || !w->tokens || w->rows>p->options.prefill_rows-rows || (used&(1u<<w->slot)))return fail(e,LIE_INVALID,"Invalid future prompt batch");
        used|=1u<<w->slot;rows+=w->rows;
        for(uint32_t j=0;j<w->rows;++j)if(w->tokens[j]<0 || (uint32_t)w->tokens[j]>=p->c->vocab)return fail(e,LIE_INVALID,"Future prompt token is outside vocabulary");
    }
    for(uint32_t i=0;i<count;++i) {const lie_cuda_qwen_collective_window *w=windows+i;
        int32_t history[32];for(uint32_t j=0;j<ni.n-1;++j)history[j]=(int32_t)p->view.states[w->slot].history[j];
        for(unsigned role=0;role<2;++role)for(uint32_t j=0;j<p->batch[role].count;++j) {lie_qcol_segment s=p->batch[role].segments[j];if(s.slot==w->slot)
            TRY(lie_qwen_ngram_history(ng,history,(int32_t *)p->batch[role].b.tensors[LIE_QWB_IDS_HOST].data+s.at,s.rows,history,e));}
        TRY(lie_qwen_ngram_ids(ng,history,w->tokens,w->rows,p->ngram_ids,(size_t)w->rows*ni.heads,e));
        uint32_t yes=0;TRY(lie_qwen_ple_pipeline_prefetch(p->pipeline,0,p->ngram_ids,w->rows*ni.heads,&yes,e));if(!yes)return LIE_OK;
    }
    *accepted=1;return LIE_OK;
}
static lie_status prefetch_next(lie_cuda_qwen_collective *p,const lie_qwen_ngram *ng,
    const lie_qwen_ngram_info *ni,uint32_t slot,const int32_t *current,uint32_t current_rows,
    const int32_t *future,uint32_t future_rows,lie_error *e) {
    int32_t history[32];
    for(uint32_t j=0;j<ni->n-1;++j)history[j]=(int32_t)p->view.states[slot].history[j];
    TRY(lie_qwen_ngram_history(ng,history,current,current_rows,history,e));
    TRY(lie_qwen_ngram_ids(ng,history,future,future_rows,p->ngram_ids,(size_t)future_rows*ni->heads,e));
    uint32_t accepted=0;
    return lie_qwen_ple_pipeline_prefetch(p->pipeline,0,p->ngram_ids,future_rows*ni->heads,&accepted,e);
}
lie_status lie_cuda_qwen_collective_prompt_read_ahead(lie_cuda_qwen_collective *p,
    const lie_cuda_qwen_collective_window *current,uint32_t count,
    const lie_cuda_qwen_collective_window *future,uint32_t future_count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || p->failed_prompt_mask || p->ahead_prepared ||
       !current || !count || count>p->options.slots || future_count>count || (future_count && !future))
        return fail(e,LIE_INVALID,"Invalid prompt-only read-ahead cohort");
    uint32_t used=0,forecast=0;
    for(uint32_t i=0;i<count;++i) {
        const lie_cuda_qwen_collective_window *w=current+i;
        if(w->slot>=p->options.slots || !w->prefill || !w->rows || !w->tokens ||
           (used&(1u<<w->slot)) || w->rows>p->options.prefill_rows ||
           p->positions[w->slot]>p->prompt_rows[w->slot] ||
           w->rows>p->prompt_rows[w->slot]-p->positions[w->slot] ||
           w->logits!=(w->rows==p->prompt_rows[w->slot]-p->positions[w->slot]))
            return fail(e,LIE_INVALID,"Read-ahead current prompt differs from selected piece");
        lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,w->slot,&s,e));
        if(s.phase!=LIE_QWEN_REQUEST_SLOT_FILLING || s.done || s.waiting ||
           (p->source_counts[w->slot] && memcmp(w->tokens,p->source_prompts[w->slot]+p->positions[w->slot],(size_t)w->rows*4)))
            return fail(e,LIE_INVALID,"Read-ahead prompt is not an admitted filling request");
        for(uint32_t row=0;row<w->rows;++row)if(w->tokens[row]<0 || (uint32_t)w->tokens[row]>=p->c->vocab)
            return fail(e,LIE_INVALID,"Read-ahead current token is outside vocabulary");
        used|=1u<<w->slot;forecast+=!w->logits;
    }
    if(future_count!=forecast)return fail(e,LIE_INVALID,"Read-ahead forecast omits an unfinished prompt");
    uint32_t future_used=0;
    for(uint32_t i=0;i<future_count;++i) {
        const lie_cuda_qwen_collective_window *f=future+i,*w=NULL;
        for(uint32_t j=0;j<count;++j)if(current[j].slot==f->slot)w=current+j;
        if(!w || w->logits || !f->prefill || !f->tokens || (future_used&(1u<<f->slot)))
            return fail(e,LIE_INVALID,"Read-ahead future does not follow a selected piece");
        uint32_t left=p->prompt_rows[f->slot]-p->positions[f->slot]-w->rows;
        uint32_t take=left<p->options.prefill_rows?left:p->options.prefill_rows;
        if(f->rows!=take || f->logits!=(take==left) ||
           (p->source_counts[f->slot] && memcmp(f->tokens,p->source_prompts[f->slot]+p->positions[f->slot]+w->rows,(size_t)take*4)))
            return fail(e,LIE_INVALID,"Read-ahead future differs from the original next piece");
        for(uint32_t row=0;row<f->rows;++row)if(f->tokens[row]<0 || (uint32_t)f->tokens[row]>=p->c->vocab)
            return fail(e,LIE_INVALID,"Read-ahead future token is outside vocabulary");
        future_used|=1u<<f->slot;
    }
    p->ahead_windows=current;p->ahead_count=count;p->ahead_future=future;p->ahead_future_count=future_count;
    p->ahead_status=LIE_OK;p->ahead_error=(lie_error){0};p->ahead_prepared=1;
    if(!future_count || !p->c->ple_count || lie_qwen_ple_pipeline_table_storage(p->pipeline,0)!=LIE_QWEN_PLE_SSD)return LIE_OK;
    const lie_qwen_ngram *ng=lie_qwen_ple_weights_ngram(lie_qwen_model_weights_ple(p->host,0));
    lie_qwen_ngram_info ni;lie_status r=lie_qwen_ngram_get_info(ng,&ni,e);
    for(uint32_t i=0;r==LIE_OK && i<count;++i) {
        const lie_cuda_qwen_collective_window *w=current+i,*f=NULL;
        if(w->logits)continue;
        for(uint32_t j=0;j<future_count;++j)if(future[j].slot==w->slot)f=future+j;
        if(!f){r=fail(e,LIE_INVALID,"Read-ahead selected piece has no future window");break;}
        r=prefetch_next(p,ng,&ni,w->slot,w->tokens,w->rows,f->tokens,f->rows,e);
    }
    if(r!=LIE_OK) {p->ahead_status=r;p->ahead_error=e?*e:(lie_error){0};if(e)*e=(lie_error){0};}
    return LIE_OK;
}
static lie_status prefetch_mixed(lie_cuda_qwen_collective *p,lie_error *e) {
    if(!p->mixed_prefetch || !p->c->ple_count ||
       lie_qwen_ple_pipeline_table_storage(p->pipeline,0)!=LIE_QWEN_PLE_SSD)return LIE_OK;
    const lie_qwen_ngram *ng=lie_qwen_ple_weights_ngram(lie_qwen_model_weights_ple(p->host,0));
    lie_qwen_ngram_info ni;TRY(lie_qwen_ngram_get_info(ng,&ni,e));
    lie_qcol_batch *b=p->batch+1;
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment s=b->segments[i];if(s.logits)continue;
        uint32_t start=p->positions[s.slot],left=p->prompt_rows[s.slot]-start-s.rows;
        uint32_t take=left<p->options.prefill_rows?left:p->options.prefill_rows;
        const int32_t *source=p->source_prompts[s.slot];
        TRY(prefetch_next(p,ng,&ni,s.slot,source+start,s.rows,source+start+s.rows,take,e));
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_prefetch(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t count,uint32_t *accepted,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(!accepted || !windows || !count || count>p->options.slots || (p->phase!=LIE_QCOL_IO && p->phase!=LIE_QCOL_RUNNABLE))return fail(e,LIE_INVALID,"Invalid collective prompt read-ahead");
    return prefetch(p,windows,count,accepted,e);
}
static lie_status stage(lie_cuda_qwen_collective *p,lie_qcol_batch *b,uint32_t *ready,lie_error *e) {
    *ready=0;if(!b->rows || b->staged) {*ready=1;return LIE_OK;}
    while(p->c->ple_count && b->io_segment<b->count) {
        if(!b->io_active) {
            lie_status read=gather(p,b,e);
            if(read!=LIE_OK)return read;
        }
        lie_qwen_ple_pipeline_result io;TRY(lie_qwen_ple_pipeline_observe(p->pipeline,b->io,&io,e));if(!io.ready)return LIE_OK;
        if(io.cancelled || io.status!=LIE_OK) {
            if(e)*e=io.error;
            if(!e || !e->message[0])return fail(e,LIE_BACKEND_FAILED,"Collective PLE lookup failed");
            return io.cancelled?LIE_BACKEND_FAILED:io.status;
        }
        const lie_qwen_ple_weights *w=lie_qwen_model_weights_ple(p->host,0);lie_qwen_ngram_info ni;TRY(lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(w),&ni,e));
        lie_qcol_segment s=b->segments[b->io_segment];
        lie_affine4_layout l;size_t scratch;TRY(lie_qwen_ple_weights_gather_layout(w,s.rows*ni.heads,&l,&scratch,e));
        if(io.bytes!=l.bytes)return fail(e,LIE_INVALID,"Collective PLE layout changed");
        uint32_t bf16=lie_qwen_ple_weights_table_bits(w)==16,planes=bf16?1:3;
        const uint64_t widths[3]={bf16?ni.head_dim*2:ni.head_dim/2,ni.head_dim/16,ni.head_dim/16};
        const uint64_t offsets[3]={0,l.scales_offset,l.biases_offset};unsigned host[3]={LIE_QWB_PLE_HW,LIE_QWB_PLE_HS,LIE_QWB_PLE_HB},dev[3]={LIE_QWB_PLE_W,LIE_QWB_PLE_S,LIE_QWB_PLE_B};
        if(bf16) {host[0]=LIE_QWB_PLE_HV;dev[0]=LIE_QWB_PLE_V;}
        for(unsigned j=0;j<planes;++j) {
            uint64_t at=(uint64_t)s.at*ni.heads*widths[j],bytes=(uint64_t)s.rows*ni.heads*widths[j];
            if(at>b->b.tensors[host[j]].bytes || bytes>b->b.tensors[host[j]].bytes-at ||
               at>b->b.tensors[dev[j]].bytes || bytes>b->b.tensors[dev[j]].bytes-at ||
               offsets[j]>io.bytes || bytes>io.bytes-offsets[j])return fail(e,LIE_INVALID,"Collective PLE loan exceeds admitted storage");
        }
        for(unsigned j=0;j<planes;++j)memcpy((char *)b->b.tensors[host[j]].data+(uint64_t)s.at*ni.heads*widths[j],(const char *)io.data+offsets[j],(size_t)s.rows*ni.heads*widths[j]);
        for(unsigned j=0;j<planes;++j) {
            uint64_t at=(uint64_t)s.at*ni.heads*widths[j];size_t bytes=(size_t)s.rows*ni.heads*widths[j];
            TRY(result(cudaMemcpyAsync((char *)b->b.tensors[dev[j]].data+at,(char *)b->b.tensors[host[j]].data+at,bytes,cudaMemcpyHostToDevice,p->stream),e));
        }
        TRY(lie_qwen_ple_pipeline_release(p->pipeline,b->io,e));b->io_active=0;++b->io_segment;
    }
    if(b->ends_count) {memcpy(b->b.tensors[LIE_QWB_LAST_HOST].data,b->ends,(size_t)b->ends_count*4);TRY(result(cudaMemcpyAsync(b->b.tensors[LIE_QWB_LAST].data,b->b.tensors[LIE_QWB_LAST_HOST].data,(size_t)b->ends_count*4,cudaMemcpyHostToDevice,p->stream),e));}
    TRY(result(cudaEventRecord(b->b.staged_event,p->stream),e));b->staged=1;*ready=1;return LIE_OK;
}
static lie_status prompt_cancel_step(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_qcol_batch *b=p->batch+1;
    if(b->io_active) {
        lie_qwen_ple_pipeline_result io;TRY(lie_qwen_ple_pipeline_observe(p->pipeline,b->io,&io,e));
        if(!io.ready) {
            if(!p->prompt_cancel_requested) {TRY(lie_qwen_ple_pipeline_cancel(p->pipeline,b->io,e));p->prompt_cancel_requested=1;}
            return LIE_OK;
        }
        TRY(lie_qwen_ple_pipeline_release(p->pipeline,b->io,e));b->io_active=0;
    }
    /* A previous segment may have queued a copy from pinned staging. Drain
     * that same queue before the client can reuse the prompt buffers. */
    TRY(lie_cuda_completion_arm(p->completion,&p->completion_ticket,e));
    p->phase=LIE_QCOL_PROMPT_DRAIN;return LIE_OK;
}
static lie_status prompt_drain_step(lie_cuda_qwen_collective *p,lie_error *e) {
    uint32_t done=0;TRY(lie_cuda_completion_observe(p->completion,p->completion_ticket,&done,e));if(!done)return LIE_OK;
    TRY(lie_cuda_completion_retire(p->completion,p->completion_ticket,e));p->completion_ticket=(lie_cuda_completion_ticket){0};
    lie_qcol_batch *b=p->batch+1;
    for(uint32_t i=0;i<b->count;++i) {
        uint32_t slot=b->segments[i].slot;lie_qwen_request_slot_status s;
        TRY(lie_qwen_request_policy_slot(p->policy,slot,&s,e));
        s.done=1;s.waiting=0;s.phase=LIE_QWEN_REQUEST_SLOT_RETIRED;
        TRY(lie_qwen_request_policy_set_slot(p->policy,slot,&s,e));
        p->passed[slot]=0;p->kept[slot]=0;
    }
    b->rows=b->count=b->ends_count=b->io_segment=b->ids_staged=b->staged=0;
    p->phase=p->batch[0].rows?LIE_QCOL_IO:LIE_QCOL_IDLE;
    return LIE_OK;
}
static lie_cuda_span final_status(lie_cuda_qwen_collective *p) {return lie_qcol_slice(p->batch[p->batch[0].rows?0:1].flags[0],0,4);}
static lie_status arm(lie_cuda_qwen_collective *p,uint32_t acceptance,lie_error *e) {
    /* The active GDN cycle has already copied this same sticky status to its
     * own pinned word and will reject a nonzero value at poll/accept_poll.
     * Keep the completion bridge's event/FD wake, but avoid a second D2H. */
    if(!p->cycle_active)
        TRY(result(cudaMemcpyAsync(p->pinned.data,final_status(p).data,4,cudaMemcpyDeviceToHost,p->stream),e));
    return acceptance && p->cycle_active?
        lie_cuda_completion_arm(p->gdn_completion,&p->gdn_completion_ticket,e):
        lie_cuda_completion_arm(p->completion,&p->completion_ticket,e);
}
static void publish_role(lie_cuda_qwen_collective *p,unsigned role) {
    lie_qcol_batch *b=p->batch+role;
    for(uint32_t i=0;i<b->count;++i) {lie_qcol_segment s=b->segments[i];
        uint32_t kept=(uint32_t)p->kept[s.slot];
        if(p->c->ple_count) {int64_t *history=p->slots->states[s.slot].history;uint32_t n=p->view.layout->state.history_rows;const int32_t *ids=role && p->absorb.count?p->prompt_tokens+s.at:(int32_t *)b->b.tensors[LIE_QWB_IDS_HOST].data+s.at;
            for(uint32_t j=0;j<n;++j) {int64_t at=(int64_t)kept-n+j;history[j]=at>=0?ids[at]:history[n+at];}}
        p->positions[s.slot]+=kept;p->pending_kept[s.slot]=role?0:kept;
    }
    if(role && p->absorb_complete)for(uint32_t i=0;i<p->absorb.count;++i) {uint32_t slot=p->absorb.segments[i].slot;p->mtp_positions[slot]=p->absorb_next[slot];}
}
static lie_status finish_commit(lie_cuda_qwen_collective *p,lie_error *e) {
    if(!p->decode_published)publish_role(p,0);
    if(!p->prompt_published)publish_role(p,1);
    lie_qcol_batch *b=p->batch+1;
    for(uint32_t i=0;i<b->count;++i) {lie_qcol_segment s=b->segments[i];
        if(p->positions[s.slot]==p->prompt_rows[s.slot]) {
            p->joined[s.slot]=p->next_join_id++;
            lie_qwen_request_slot_status request;TRY(lie_qwen_request_policy_slot(p->policy,s.slot,&request,e));request.phase=LIE_QWEN_REQUEST_SLOT_LIVE;
            TRY(lie_qwen_request_policy_set_slot(p->policy,s.slot,&request,e));
        }
    }
    TRY(lie_qcol_checkpoints_remember(p,e));
    TRY(lie_qcol_retire(p,&p->attn_ints,e));TRY(lie_qcol_retire(p,&p->attn_ptrs,e));TRY(lie_qcol_retire(p,&p->attn_caps,e));
    p->verify_valid=p->verify_pending;p->verify_pending=0;
    if(p->cycle_active)p->next_gdn_cycle^=1u;
    p->cycle_active=0;p->active_gdn_cycle=NULL;p->phase=LIE_QCOL_IDLE;++p->rounds;return LIE_OK;
}
static lie_status step(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->phase==LIE_QCOL_PROMPT_CANCEL)return prompt_cancel_step(p,e);
    if(p->phase==LIE_QCOL_PROMPT_DRAIN)return prompt_drain_step(p,e);
    if(p->phase==LIE_QCOL_RESUME_STAGE || p->phase==LIE_QCOL_RESUME_DEVICE)return lie_qcol_resume_step(p,e);
    if(p->phase==LIE_QCOL_GRAMMAR)return lie_qcol_grammar_step(p,e);
    if(p->phase==LIE_QCOL_SAMPLING)return lie_qcol_sample_step(p,e);
    if(p->phase==LIE_QCOL_DRAFT_STAGE || p->phase==LIE_QCOL_DRAFT_DEVICE)return lie_qcol_draft_step(p,e);
    if(p->phase==LIE_QCOL_IO) {uint32_t ready[2];
        TRY(stage(p,p->batch,ready,e));
        if(p->mixed_deferred) {
            if(!ready[0])return LIE_OK;
            if(!p->mixed_ahead_done) {
                lie_status read=prefetch_mixed(p,e);
                if(read!=LIE_OK)return prompt_fail(p,read,e);
                p->mixed_ahead_done=1;
            }
            uint32_t prompt_ready=0;
            TRY(staged_copies_ready(p,2,&prompt_ready,e));
            if(!prompt_ready)return LIE_OK;
            lie_qcol_batch *b=p->batch+1;
            for(uint32_t i=0;i<b->count;++i) {
                lie_qcol_segment s=b->segments[i];
                memcpy((int32_t *)b->b.tensors[LIE_QWB_IDS_HOST].data+s.at,
                    p->source_prompts[s.slot]+p->positions[s.slot],(size_t)s.rows*4);
            }
            lie_status read=gather(p,b,e);
            if(read!=LIE_OK)return prompt_fail(p,read,e);
            p->mixed_deferred=p->mixed_ahead_done=p->mixed_prefetch=0;
        }
        lie_status prompt_read=stage(p,p->batch+1,ready+1,e);
        if(prompt_read!=LIE_OK)
            return p->phase==LIE_QCOL_FAILED?prompt_read:prompt_fail(p,prompt_read,e);
        if(ready[0] && ready[1]) {
            /* Upstream stages decode and prompt rows before constructing
             * gdn_multi.Tables and attn_multi.Step for their shared forward. */
            TRY(lie_qcol_tables(p,e));p->phase=LIE_QCOL_RUNNABLE;
        }
        return LIE_OK;
    }
    if(p->phase==LIE_QCOL_RUNNABLE) {
        if(!p->embedded) {TRY(lie_qcol_embed(p,e));p->embedded=1;return LIE_OK;}
        if(p->layer<p->c->layers)return lie_qcol_layer(p,e);
        if(!p->finished) {TRY(lie_qcol_finish(p,e));p->finished=1;}
        if(!p->absorb_enabled)TRY(lie_qcol_checkpoints_prepare(p,e));
        uint32_t absorbed;TRY(lie_qcol_absorb_finish(p,&absorbed,e));if(!absorbed)return LIE_OK;
        /* MultiDecoder._absorb commits every prompt piece before _joined
         * samples its ending row, including the no-drafting text path. */
        if(p->batch[1].count && !p->prompt_committed) {
            TRY(lie_qcol_commit_prompt(p,e));
            /* Patched forward.commit advances HOST metadata at enqueue.
             * Sampling still waits for the checked DEVICE frontier below. */
            publish_role(p,1);p->prompt_published=1;
        }
        if(p->cycle_active)TRY(lie_cuda_gdn_cycle_seal(p->active_gdn_cycle,p->ticket,final_status(p),LIE_PENDING_EXECUTED,e));
        TRY(arm(p,0,e));p->phase=LIE_QCOL_DEVICE;return LIE_OK;
    }
    if(p->phase==LIE_QCOL_DEVICE || p->phase==LIE_QCOL_COMMIT) {
        uint32_t accept=p->phase==LIE_QCOL_COMMIT && p->cycle_active;
        lie_cuda_completion *bridge=accept?p->gdn_completion:p->completion;
        lie_cuda_completion_ticket *ticket=accept?&p->gdn_completion_ticket:&p->completion_ticket;
        uint32_t done=0;TRY(lie_cuda_completion_observe(bridge,*ticket,&done,e));if(!done)return LIE_OK;
        if(p->cycle_active) {done=0;TRY(p->phase==LIE_QCOL_COMMIT?lie_cuda_gdn_cycle_accept_poll(p->active_gdn_cycle,p->ticket,&done,e):lie_cuda_gdn_cycle_poll(p->active_gdn_cycle,p->ticket,&done,e));if(!done)return LIE_OK;}
        TRY(lie_cuda_completion_retire(bridge,*ticket,e));*ticket=(lie_cuda_completion_ticket){0};
        if(!p->cycle_active && *(uint32_t *)p->pinned.data)
            return fail(e,LIE_BACKEND_FAILED,"Collective numerical validation failed");
        if(p->phase==LIE_QCOL_COMMIT)return finish_commit(p,e);
        p->phase=LIE_QCOL_READY;return LIE_OK;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_step(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    lie_cuda_qwen_collective_phase before=p->phase;
    uint32_t prompt_only=!p->absorb_enabled && !p->batch[0].rows && p->batch[1].count;
    lie_status r=step(p,e);
    if(r!=LIE_OK) {
        /* The original _pass catches compute/_absorb exceptions for a
         * prompt-only cohort. Mixed forward errors remain owner-fatal. */
        if(prompt_only && p->phase!=LIE_QCOL_FAILED &&
           (before==LIE_QCOL_RUNNABLE || before==LIE_QCOL_DEVICE)) {
            lie_status recovered=prompt_fail(p,r,e);
            if(recovered==LIE_OK)return LIE_OK;
        }
        /* A failure after publishing a queued acceptance must not leave its
         * verification witness marked readable in the failed owner. */
        p->verify_valid=p->verify_pending=0;
        p->phase=LIE_QCOL_FAILED;
    }
    return r;
}
lie_status lie_qcol_accept_prefix(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->queued_gdn_active)return fail(e,LIE_RESOURCE_LIMIT,"Earlier GDN acceptance has not retired");
    p->phase=LIE_QCOL_FAILED;
    /* Prompt-only commit was queued before the first checked DEVICE frontier.
     * No GDN decode cycle or new numerical submission remains at acceptance. */
    if(!p->batch[0].count && p->prompt_committed && !p->cycle_active)
        return finish_commit(p,e);
    if(p->cycle_active) {int32_t counts[LIE_QCOL_SLOTS];for(uint32_t i=0;i<p->batch[0].count;++i)counts[i]=p->kept[p->batch[0].segments[i].slot];
        lie_cuda_gdn_cycle_commit commit;TRY(lie_cuda_gdn_cycle_accept_begin(p->active_gdn_cycle,p->ticket,counts,p->batch[0].count,&commit,e));TRY(lie_cuda_gdn_cycle_accept_convolution(p->active_gdn_cycle,p->ticket,e));}
    TRY(lie_qcol_commit(p,e));
    /* The pinned round advances HOST State in forward.commit immediately
     * after queueing the ordered DEVICE work, before its next draft/pass. */
    publish_role(p,0);p->decode_published=1;
    if(p->cycle_active)TRY(lie_cuda_gdn_cycle_accept_seal(p->active_gdn_cycle,p->ticket,final_status(p),e));
    TRY(arm(p,1,e));
    if(p->cycle_active) {
        /* Same-queue commit and event are submitted. The original can build
         * the next cohort from published HOST State and replay metadata; this
         * owner retains the old ticket, tables and fault result separately. */
        p->queued_gdn_cycle=p->active_gdn_cycle;p->queued_gdn_ticket=p->ticket;p->queued_gdn_settled=0;p->queued_gdn_active=1;
        return finish_commit(p,e);
    }
    p->phase=LIE_QCOL_COMMIT;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_accept(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(lie_qcol_request_active(p) || (p->phase!=LIE_QCOL_READY && p->phase!=LIE_QCOL_SAMPLED))return fail(e,LIE_INVALID,"Collective candidate is not ready or requests retain it");
    for(uint32_t i=0;i<p->batch[0].count;++i)if(p->grammars[p->batch[0].segments[i].slot])
        return fail(e,LIE_INVALID,"Bound original decode grammar requires sampled request acceptance");
    p->verify_valid=p->verify_pending=0;
    return lie_qcol_accept_prefix(p,e);
}
lie_status lie_cuda_qwen_collective_snapshot(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_status *s,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));if(!s)return LIE_INVALID;*s=(lie_cuda_qwen_collective_status){.phase=p->phase,.layer=p->layer,.decode_rows=p->batch[0].rows,.prefill_rows=p->batch[1].rows,.rounds=p->rounds,.mixed_layers=p->mixed_layers,.moe_launches=p->moe_launches};
    for(unsigned i=0;i<2;++i)if(p->phase==LIE_QCOL_READY) {s->logits_rows[i]=p->head_rows[i];s->logits[i]=lie_qcol_slice(p->batch[i].b.tensors[LIE_QWB_LOGITS],0,(uint64_t)p->head_rows[i]*p->c->vocab*2);}
    memcpy(s->positions,p->positions,sizeof(s->positions));return LIE_OK;
}
lie_status lie_cuda_qwen_collective_prompt_failure_snapshot(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_prompt_failure *s,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));if(!s)return LIE_INVALID;
    *s=(lie_cuda_qwen_collective_prompt_failure){p->failed_prompt_mask,p->prompt_failure_status,p->prompt_failure_error};
    return LIE_OK;
}
int lie_cuda_qwen_collective_fd(const lie_cuda_qwen_collective *p) {return p?p->completion_mux_fd:-1;}
lie_status lie_cuda_qwen_collective_sizes_get(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_sizes *out,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));uintptr_t at=(uintptr_t)out,base=(uintptr_t)p;
    if(!out || at%_Alignof(lie_cuda_qwen_collective_sizes) || sizeof(*out)>UINTPTR_MAX-at ||
       (at<=base?base-at<sizeof(*out):at-base<sizeof(*p)))return fail(e,LIE_INVALID,"Invalid collective private reservation destination");
    *out=p->sizes;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_logit_position(lie_cuda_qwen_collective *p,uint32_t role,uint32_t row,uint64_t *out,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_READY || !out || role>1 || row>=p->head_rows[role])return fail(e,LIE_INVALID,"Invalid collective logit position");
    lie_qcol_batch *b=p->batch+role;uint32_t ending=0;
    for(uint32_t i=0;i<b->count;++i) {
        lie_qcol_segment s=b->segments[i];
        if(!role && row>=s.at && row-s.at<s.rows) {*out=(uint64_t)p->positions[s.slot]+row-s.at+1;return LIE_OK;}
        if(role && s.logits && ending++==row) {*out=(uint64_t)p->positions[s.slot]+(p->prompt_published?0:s.rows);return LIE_OK;}
    }
    return fail(e,LIE_BACKEND_FAILED,"Collective logit row has no State position");
}
lie_status lie_qcol_state_reset(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    TRY(lie_qcol_prefix_check(p,e));
    TRY(lie_qcol_replay_drop(p,slot,e));
    TRY(lie_pending_rows_remove(p->view.gdn.core,slot+1,1,e));TRY(lie_pending_rows_add(p->view.gdn.core,slot+1,e));
    lie_cuda_qwen_slot_view *v=p->slots->views+slot;
    if(v->conv.bytes)TRY(result(cudaMemsetAsync(v->conv.data,0,(size_t)v->conv.bytes,p->stream),e));
    if(v->rec.bytes)TRY(result(cudaMemsetAsync(v->rec.data,0,(size_t)v->rec.bytes,p->stream),e));
    memset(p->slots->states[slot].cur,0,sizeof(p->slots->states[slot].cur));
    if(v->ple_tail.bytes)TRY(result(cudaMemsetAsync(v->ple_tail.data,0,(size_t)v->ple_tail.bytes,p->stream),e));
    for(uint32_t j=0;j<p->view.layout->state.history_rows;++j)p->slots->states[slot].history[j]=p->c->ple_eos;
    TRY(lie_qcol_fill(v->pos,0,4,p->stream,e));TRY(lie_qcol_fill(v->rope_delta,0,4,p->stream,e));
    TRY(lie_qcol_fill(v->mtp_pos,0,4,p->stream,e));
    TRY(lie_qcol_retire(p,p->prompt_lasts+slot,e));
    p->positions[slot]=p->pending_kept[slot]=p->mtp_positions[slot]=p->mtp_drafted[slot]=0;p->draft_valid=p->verify_valid=p->sample_valid=0;
    p->initial_mask&=~(1u<<slot);
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_reset(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || slot>=p->options.slots)return fail(e,LIE_INVALID,"Collective State is not idle");p->phase=LIE_QCOL_FAILED;
    TRY(lie_qcol_logprob_unbind(p,slot,e));
    TRY(lie_qcol_grammar_unbind(p,slot,e));
    TRY(lie_qwen_request_policy_finish(p->policy,slot,e));
    TRY(lie_qcol_prefix_check(p,e));TRY(lie_qcol_prefix_release_request(p,slot,e));
    /* Original _round drops held rows of finished streams even when their
     * earlier prompt checkpoint keeps the physical cache State alive. */
    if(p->pending_kept[slot]) {
        TRY(lie_qcol_replay_drop(p,slot,e));
        TRY(lie_pending_rows_remove(p->view.gdn.core,slot+1,1,e));TRY(lie_pending_rows_add(p->view.gdn.core,slot+1,e));p->pending_kept[slot]=0;
    }
    p->prompt_rows[slot]=p->output_limits[slot]=0;p->ended_mask&=~(1u<<slot);
    p->failed_prompt_mask&=~(1u<<slot);
    if(!p->failed_prompt_mask){p->prompt_failure_status=LIE_OK;p->prompt_failure_error=(lie_error){0};}
    p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_forget(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || slot>=p->options.slots)return fail(e,LIE_INVALID,"Original State cannot be forgotten while active");
    p->phase=LIE_QCOL_FAILED;TRY(lie_qcol_logprob_unbind(p,slot,e));TRY(lie_qcol_grammar_unbind(p,slot,e));TRY(lie_qcol_prefix_forget(p,slot,e));
    /* warm/drop always shrink, even if this State was already returned free. */
    lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,slot,&s,e));s.phase=LIE_QWEN_REQUEST_SLOT_RETIRED;
    TRY(lie_qwen_request_policy_set_slot(p->policy,slot,&s,e));TRY(lie_qwen_request_policy_finish(p->policy,slot,e));
    TRY(lie_qcol_prefix_check(p,e));TRY(lie_qcol_prefix_release_request(p,slot,e));
    p->prompt_rows[slot]=p->output_limits[slot]=0;p->ended_mask&=~(1u<<slot);
    p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_close(lie_cuda_qwen_collective **out,lie_error *e) {
    if(!out)return LIE_INVALID;
    lie_cuda_qwen_collective *p=*out;if(!p)return LIE_OK;TRY(lie_qcol_owner(p,1,e));
    if(p->phase!=LIE_QCOL_IDLE && p->phase!=LIE_QCOL_FAILED)return fail(e,LIE_INVALID,"Collective still has an active round");
    /* Checked close may fail after draining or partially retiring owners.
     * Keep the handle retryable for close, but never admit another inference
     * round from that partial state or after discovering a queued GPU fault. */
    p->phase=LIE_QCOL_FAILED;
    if(p->stream && !p->drained) {TRY(result(cudaStreamSynchronize(p->stream),e));p->drained=1;}
    if(p->queued_gdn_active) {
        lie_status prior=retire_queued_gdn(p,e);
        if(p->queued_gdn_active) {
            if(prior==LIE_OK)return fail(e,LIE_INVALID,"Queued GDN completion has not retired after drain");
            /* A failed table retirement can poison the cycle before its
             * acceptance poll sets done. The drained queue lets close abort
             * only an unsettled generation. A settled GDN result retains
             * only its separate completion bridge. */
            if(!p->queued_gdn_settled)TRY(lie_cuda_gdn_cycle_abort(p->queued_gdn_cycle,p->queued_gdn_ticket,e));
            p->queued_gdn_cycle=NULL;p->queued_gdn_ticket=(lie_pending_rows_ticket){0};
            p->queued_gdn_active=p->queued_gdn_settled=0;
        }
        if(prior!=LIE_OK && prior!=LIE_BACKEND_FAILED && prior!=LIE_INVALID)return prior;
    }
    TRY(lie_qcol_prefix_close(p,e));
    TRY(lie_qcol_requests_release(p,e));
    TRY(lie_qcol_warm_close(p,e));
    for(unsigned r=0;r<2;++r) {lie_qcol_batch *b=p->batch+r;if(b->io_active) {TRY(lie_qwen_ple_pipeline_cancel(p->pipeline,b->io,e));lie_qwen_ple_pipeline_result v;TRY(lie_qwen_ple_pipeline_observe(p->pipeline,b->io,&v,e));
        if(!v.ready)return fail(e,LIE_INVALID,"Collective is waiting for PLE retirement");
        TRY(lie_qwen_ple_pipeline_release(p->pipeline,b->io,e));b->io_active=0;}}
    if(p->completion_ticket.owner) {
        lie_cuda_completion_state s;TRY(lie_cuda_completion_snapshot(p->completion,&s,e));
        if(s.phase!=LIE_CUDA_COMPLETION_FAILED) {uint32_t done=0;TRY(lie_cuda_completion_observe(p->completion,p->completion_ticket,&done,e));if(done)TRY(lie_cuda_completion_retire(p->completion,p->completion_ticket,e));}
        p->completion_ticket=(lie_cuda_completion_ticket){0};
    }
    if(p->gdn_completion_ticket.owner) {
        lie_cuda_completion_state s;TRY(lie_cuda_completion_snapshot(p->gdn_completion,&s,e));
        if(s.phase!=LIE_CUDA_COMPLETION_FAILED) {uint32_t done=0;TRY(lie_cuda_completion_observe(p->gdn_completion,p->gdn_completion_ticket,&done,e));if(done)TRY(lie_cuda_completion_retire(p->gdn_completion,p->gdn_completion_ticket,e));}
        p->gdn_completion_ticket=(lie_cuda_completion_ticket){0};
    }
    if(p->sampler){TRY(lie_cuda_sampling_streams_abort(p->sampler,e));TRY(lie_cuda_sampling_streams_close(&p->sampler,e));}
    if(p->initial_sample){TRY(lie_cuda_mapped_sample_abort(p->initial_sample,e));TRY(lie_cuda_mapped_sample_close(&p->initial_sample,e));}
    TRY(lie_qcol_logprobs_close(p,e));
    TRY(lie_qcol_grammars_close(p,e));
    if(p->completion_mux_fd>=0) {int fd=p->completion_mux_fd;p->completion_mux_fd=-1;
        if(close(fd))return fail(e,LIE_BACKEND_FAILED,"Cannot close collective completion multiplexer");}
    TRY(lie_cuda_completion_close(&p->gdn_completion,e));
    TRY(lie_cuda_completion_close(&p->completion,e));TRY(lie_qwen_request_policy_close(&p->policy,e));
    /* Failed numerical work cannot reuse a pending context. The cycle's
     * failure/retirement machinery must drain it before States are freed. */
    if(p->cycle_active) {
        /* accept_seal publishes the HOST frontier before the completion
         * bridge is armed. If that arm fails, the core has already returned
         * to IDLE while the cycle still owns an unsettled queued generation.
         * The stream was drained above, so retire that cycle directly. */
        if(p->active_gdn_cycle && p->active_gdn_cycle->round.phase==LIE_GDN_CYCLE_ACCEPT_SEALED) {
            uint32_t done=0;lie_status accepted=lie_cuda_gdn_cycle_accept_poll(p->active_gdn_cycle,p->ticket,&done,e);
            if(!done)return accepted==LIE_OK?fail(e,LIE_INVALID,"Queued GDN acceptance has not retired after drain"):accepted;
            p->cycle_active=0;p->active_gdn_cycle=NULL;p->ticket=(lie_pending_rows_ticket){0};
            if(accepted!=LIE_OK && accepted!=LIE_BACKEND_FAILED)return accepted;
        } else {
            lie_pending_rows_status s;TRY(lie_pending_rows_snapshot(p->view.gdn.core,&s,e));
            if(s.phase==LIE_PENDING_READY)TRY(lie_cuda_gdn_cycle_discard(p->active_gdn_cycle,p->ticket,e));
            else if(s.phase!=LIE_PENDING_IDLE)TRY(lie_cuda_gdn_cycle_abort(p->active_gdn_cycle,p->ticket,e));
            p->cycle_active=0;p->active_gdn_cycle=NULL;
        }
    }
    TRY(lie_qcol_replay_close(p,e));
    for(unsigned j=0;j<6;++j)TRY(lie_qcol_retire(p,p->temporary+j,e));
    for(uint32_t j=0;j<p->options.slots;++j)TRY(lie_qcol_retire(p,p->prompt_lasts+j,e));
    TRY(lie_qcol_retire(p,&p->attn_ints,e));TRY(lie_qcol_retire(p,&p->attn_ptrs,e));TRY(lie_qcol_retire(p,&p->attn_caps,e));TRY(lie_qcol_retire(p,&p->controls,e));
    TRY(lie_qcol_retire(p,&p->mtp_ints,e));TRY(lie_qcol_retire(p,&p->mtp_ptrs,e));TRY(lie_qcol_retire(p,&p->mtp_caps,e));
    TRY(lie_cuda_draft_packet_close_retired(&p->draft_packet,e));
    TRY(lie_cuda_draft_packet_close_retired(&p->initial_packet,e));
    if(p->pinned.data) {TRY(result(cudaFreeHost(p->pinned.data),e));p->pinned=(lie_cuda_span){0};}
    if(p->slots_held) {TRY(lie_cuda_qwen_slots_release(p->slots,e));p->slots_held=0;}TRY(lie_cuda_qwen_slots_close(&p->slots,e));
    if(p->pipeline_pinned) {TRY(lie_qwen_ple_pipeline_unpin(p->pipeline,e));p->pipeline_pinned=0;}
    if(p->weights_pinned) {TRY(lie_cuda_qwen_weights_unpin(p->weights,e));p->weights_pinned=0;}
    if(p->memory_pinned) {TRY(lie_cuda_memory_unpin(p->memory,e));p->memory_pinned=0;}
    lie_draft_chain_close(&p->draft_chain);free(p->draft_keep);free(p->draft_map);
    free(p->verify_workspace);free(p->verify_parents);free(p->verify_path);free(p->verify_tokens);
    free(p->verify_rows);free(p->verify_positions);
    free(p->sampling_positions);free(p->sampling_tokens);free(p->samples);
    free(p->ngram_ids);free(p->absorb_tokens);free(p);*out=NULL;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_cancel(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));p->phase=LIE_QCOL_FAILED;return LIE_OK;
}
