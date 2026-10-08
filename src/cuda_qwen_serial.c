/* SPDX-License-Identifier: MIT */
/* C17 owner of original TensorFold Engine staging/compute/commit resources.
 * Numerical ports retain their own original provenance and licenses. */
#include "cuda_qwen_serial_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status cuda_result(cudaError_t ce,lie_error *e) {return ce==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));}
static lie_status warm_abort(lie_cuda_qwen_serial *,lie_error *);
static void mtp_clear(lie_cuda_qwen_serial *);
static lie_cuda_qwen_serial *primary(lie_cuda_qwen_serial *p) {return p->parent?p->parent:p;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {
    if(!a || !b || !n || !m)return 0;
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x<=y?y-x<n:x-y<m;
}
static int destination(lie_cuda_qwen_serial *p,const void *out,size_t n,size_t alignment) {
    uintptr_t at=(uintptr_t)out;if(!at || at%alignment || n>UINTPTR_MAX-at)return 0;
    lie_cuda_qwen_serial *base=primary(p);
    for(lie_cuda_qwen_serial *q=base;q;q=q==base?base->children:q->next) {
        if(overlap(out,n,q,sizeof(*q)) || overlap(out,n,q->tokens,(uint64_t)q->sizes.max_rows*4) ||
           overlap(out,n,q->mtp_tokens,(uint64_t)q->sizes.max_rows*4) ||
           overlap(out,n,q->compute.ngram_ids,q->compute.c && q->compute.c->ple_count?(uint64_t)q->sizes.max_rows*(q->compute.c->ngram_size-1)*q->compute.c->ngram_heads*16:0))return 0;
        if(q->graphs && (overlap(out,n,q->graphs,sizeof(*q->graphs)) ||
           overlap(out,n,q->graphs->entries,(uint64_t)q->graphs->layout.entries*sizeof(*q->graphs->entries))))return 0;
        if(q->cache) {
            lie_cuda_qwen_serial_cache *c=q->cache;
            if(overlap(out,n,c,sizeof(*c)) || overlap(out,n,c->keys,(uint64_t)q->options.resources.capacity*(LIE_QSER_KEEP_SERIAL+1)*4) ||
               overlap(out,n,c->openers,(uint64_t)c->opener_capacity*4) || overlap(out,n,c->assistant,(uint64_t)c->assistant_count*4) ||
               overlap(out,n,c->match,q->options.resources.capacity))return 0;
        }
        if(q->prefill) {
            lie_cuda_qwen_serial_prefill *f=q->prefill;
            if(overlap(out,n,f,sizeof(*f)))return 0;
            /* Only the owning bounded prefill transition may pass its immutable
             * prompt as primitive input. Public destinations remain protected. */
            if(!q->prefill_enter && (overlap(out,n,f->tokens,(uint64_t)f->options.rows*4) ||
               overlap(out,n,f->stops,(uint64_t)f->options.stop_count*4) ||
               overlap(out,n,f->logits.data,f->logits.bytes) || overlap(out,n,f->last_streams.data,f->last_streams.bytes) ||
               overlap(out,n,f->next_last.data,f->next_last.bytes)))return 0;
        }
        if(q->sample) {
            lie_cuda_qwen_serial_sample *s=q->sample;
            if(overlap(out,n,s,sizeof(*s)))return 0;
            /* Only this concrete consumer's bounded transition may supply
             * its copied draft chain as the main primitive's input. */
            if(!q->sample_enter && (overlap(out,n,s->input,(uint64_t)s->maximum_rows*4) ||
               overlap(out,n,s->parents,(uint64_t)s->maximum_rows*4) || overlap(out,n,s->picks,(uint64_t)s->maximum_rows*4) ||
               overlap(out,n,s->positions,(uint64_t)s->maximum_rows*8)))return 0;
        }
        if(q->draft && (overlap(out,n,q->draft,sizeof(*q->draft)) ||
           overlap(out,n,q->draft->host_ids.data,q->draft->host_ids.bytes)))return 0;
        if(q->decode && (overlap(out,n,q->decode,sizeof(*q->decode)) ||
           overlap(out,n,q->decode->tokens,(uint64_t)q->decode->token_capacity*4) ||
           overlap(out,n,q->decode->keeps,(uint64_t)(q->decode->options.maximum_tokens-1)*4) ||
           overlap(out,n,q->decode->widths,(uint64_t)(q->decode->options.maximum_tokens-1)*4)))return 0;
        if(q->prompt_warm && (overlap(out,n,q->prompt_warm,sizeof(*q->prompt_warm)) ||
           (!q->prompt_warm_enter && overlap(out,n,q->prompt_warm->tokens,(uint64_t)q->prompt_warm->rows*4))))return 0;
        if(q->fallback && (overlap(out,n,q->fallback,sizeof(*q->fallback)) ||
           (!q->fallback->enter && overlap(out,n,q->fallback->tokens,(uint64_t)q->options.resources.capacity*4))))return 0;
        if(q->request && (overlap(out,n,q->request,sizeof(*q->request)) ||
           (!q->request->enter && (overlap(out,n,q->request->tokens,(uint64_t)q->options.resources.capacity*4) ||
            overlap(out,n,q->request->points,(uint64_t)q->request->options.maximum_points*8)))))return 0;
        if(q->engine && (overlap(out,n,q->engine,sizeof(*q->engine)) ||
           (!q->engine->enter && overlap(out,n,q->engine->marker_ids,q->engine->metadata_bytes-sizeof(*q->engine)))))return 0;
        for(lie_cuda_qwen_serial_kept *s=q->kept;s;s=s->next) {
            if(overlap(out,n,s,sizeof(*s)))return 0;
            lie_cuda_span held[]={s->value.rec,s->value.conv,s->value.ple_tail,s->value.tail};
            for(unsigned j=0;j<4;++j)if(overlap(out,n,held[j].data,held[j].bytes))return 0;
        }
        lie_cuda_span spans[]={q->compute.controls,q->compute.pinned};
        for(unsigned i=0;i<2;++i)if(overlap(out,n,spans[i].data,spans[i].bytes))return 0;
        for(unsigned i=0;i<6;++i)if(overlap(out,n,q->compute.temporary[i].data,q->compute.temporary[i].bytes))return 0;
        if(q->resources && !lie_qwen_serial_resource_destination(q->resources,out,n,alignment))return 0;
    }
    return 1;
}
static lie_status owner(lie_cuda_qwen_serial *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original serial controller");
    TRY(lie_qcol_owner(&p->compute,1,e));
    lie_cuda_qwen_serial *base=primary(p);
    for(lie_cuda_qwen_serial *q=base;q;q=q==base?base->children:q->next)
        if(q->decode && q->decode->callback_active)return fail(e,LIE_INVALID,"Original serial family refuses callback reentry");
    for(lie_cuda_qwen_serial *q=base;q;q=q==base?base->children:q->next)
        if(q->fallback && q->fallback->callback_active)return fail(e,LIE_INVALID,"Original serial family refuses first-token callback reentry");
    if(base->request && base->request->callback_active)return fail(e,LIE_INVALID,"Original serial request refuses callback reentry");
    if(!failed && (p->phase==LIE_QSER_FAILED || p->closing || base->phase==LIE_QSER_FAILED || base->closing))
        return fail(e,LIE_BACKEND_FAILED,"Original serial controller family is poisoned or closing");
    if(!failed)for(lie_cuda_qwen_serial *q=base->children;q;q=q->next)
        if(q->phase==LIE_QSER_FAILED || q->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains an unfinished controller twin");
    if(!failed)for(lie_cuda_qwen_serial *q=base;q;q=q==base?base->children:q->next)
        for(lie_cuda_qwen_serial_kept *s=q->kept;s;s=s->next)if(s->closing)
            return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished kept-State cleanup");
    if(!failed)for(lie_cuda_qwen_serial *q=base;q;q=q==base?base->children:q->next) {
        if(q->engine && q->engine->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished engine cleanup");
        if(q->engine && q->engine->active && !q->engine->enter)return fail(e,LIE_INVALID,"Original serial engine owns this family's startup");
        if(q->request && q->request->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished request cleanup");
        if(q->request && q->request->active && !q->request->enter)return fail(e,LIE_INVALID,"Original serial request owns this family's numerical advancement");
        if(q->fallback && q->fallback->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished fallback cleanup");
        if(q->fallback && q->fallback->active && !q->fallback->enter)return fail(e,LIE_INVALID,"Original serial fallback owns this family's numerical advancement");
        if(q->prompt_warm && q->prompt_warm->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished prompt warm cleanup");
        if(q->prompt_warm_active && !(q==p && q->prompt_warm_enter))return fail(e,LIE_INVALID,"Original prompt warm owns this family's numerical advancement");
        if(q->decode && q->decode->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished decode cleanup");
        if(q->decode_active && !(q==p && q->decode_enter))return fail(e,LIE_INVALID,"Original serial decode owns this family's numerical advancement");
        if(q->draft && q->draft->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished draft cleanup");
        if(q->draft_active && !(q==p && q->draft_enter))return fail(e,LIE_INVALID,"Original serial draft owns this family's numerical advancement");
        if(q->sample && q->sample->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished sampling cleanup");
        if(q->sample_active && !(q==p && q->sample_enter))return fail(e,LIE_INVALID,"Original serial sampling owns this family's numerical advancement");
        if(q->cache && q->cache->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished cache cleanup");
        if(q->cache_active && !(q==p && q->cache_enter))return fail(e,LIE_INVALID,"Original serial cache owns this family's prompt advancement");
        if(q->prefill && q->prefill->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains unfinished prefill cleanup");
        if(q->prefill_active && !(q==p && q->prefill_enter))return fail(e,LIE_INVALID,"Original serial prefill owns this family's numerical advancement");
    }
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial *p,lie_status r) {
    p->phase=LIE_QSER_FAILED;p->compute.phase=LIE_QCOL_FAILED;if(p->resources)p->resources->failed=1;
    if(p->graphs)p->graphs->phase=LIE_QGRAPH_FAILED;
    if(p->warm_active)p->warm_phase=LIE_QSWARM_FAILED;
    return r;
}
lie_status lie_qser_owner(lie_cuda_qwen_serial *p,uint32_t failed,lie_error *e) {return owner(p,failed,e);}
int lie_qser_destination(lie_cuda_qwen_serial *p,const void *v,size_t n,size_t a) {return destination(p,v,n,a);}
lie_status lie_qser_poison(lie_cuda_qwen_serial *p,lie_status r) {return poison(p,r);}
static lie_qcol_batch *batch(lie_cuda_qwen_serial *p) {return p->compute.batch+p->role;}
static lie_cuda_span guard(lie_cuda_qwen_serial *p) {return lie_qcol_slice(p->compute.batch[0].flags[0],0,4);}
static lie_status ticket(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_ticket t,lie_error *e) {
    if(t.owner!=p || !t.generation || t.generation!=p->generation)return fail(e,LIE_INVALID,"Original serial window ticket is stale");
    return LIE_OK;
}
static uint64_t flag_bytes(const lie_cuda_qwen_buffers_layout *b) {return ((uint64_t)(b->options.rows+16)*5*4+15)&~UINT64_C(15);}
static lie_status completion_state(lie_cuda_qwen_serial *p,lie_cuda_completion_state *s,lie_error *e) {
    return lie_cuda_completion_snapshot(p->compute.completion,s,e);
}
static lie_status charge(lie_cuda_qwen_serial *p,lie_error *e) {
    if(p->extra_charged)return LIE_OK;
    lie_cuda_qwen_serial_resources *base=p->parent?p->parent->resources:p->resources;
    uint64_t d=p->sizes.device_bytes-p->sizes.resources.device_bytes,h=p->sizes.pinned_bytes-p->sizes.resources.pinned_bytes,
             m=p->sizes.metadata_bytes-p->sizes.resources.metadata_bytes;
    if(d>base->layout.options.device_budget_bytes-base->reserved_device || h>base->layout.options.pinned_budget_bytes-base->reserved_pinned ||
       m>base->layout.options.metadata_budget_bytes-base->reserved_metadata)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial controller exceeds the family's remaining reservations");
    base->reserved_device+=d;base->reserved_pinned+=h;base->reserved_metadata+=m;p->extra_charged=1;
    lie_cuda_qwen_serial *q=primary(p);q->family_device_bytes=base->reserved_device;q->family_pinned_bytes=base->reserved_pinned;q->family_metadata_bytes=base->reserved_metadata;
    return LIE_OK;
}
static lie_status construct(lie_cuda_qwen_serial *p,uint32_t twin,lie_error *e) {
    lie_cuda_qwen_collective *c=&p->compute;TRY(charge(p,e));
    c->options=(lie_cuda_qwen_collective_options){.abi_version=LIE_CUDA_QWEN_COLLECTIVE_ABI,.struct_bytes=sizeof(c->options),
        .slots=1,.depth=p->options.resources.depth,.prefill_rows=p->options.resources.prefill_rows,
        .capacity=p->options.resources.capacity,.kv_bits=p->options.resources.kv_bits};
    TRY(lie_qwen_ple_pipeline_pin(c->pipeline,c->host,c->io,p->sizes.max_rows,e));p->pipeline_pinned=1;
    p->tokens=calloc(p->sizes.max_rows,sizeof(*p->tokens));if(!p->tokens)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate immutable original serial token storage");
    if(!twin && p->resources->buffer_views[LIE_QWB_DRAFT].layout) {
        p->mtp_tokens=calloc(p->sizes.max_rows,sizeof(*p->mtp_tokens));
        if(!p->mtp_tokens)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate immutable original serial MTP token storage");
    }
    if(c->c->ple_count) {
        /* Keep separate current/forecast regions, each spanning all n-gram
         * orders. Config ngram_heads is heads per order, not the total. */
        c->ngram_ids=calloc((size_t)p->sizes.max_rows*(c->c->ngram_size-1)*c->c->ngram_heads*2,sizeof(*c->ngram_ids));
        if(!c->ngram_ids)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial n-gram index storage");
    }
    TRY(lie_qcol_allocate(c,p->sizes.controls_bytes,&c->controls,e));
    uint64_t at=0;
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role) {
        const lie_cuda_qwen_buffers_view *v=p->resources->buffer_views+role;if(!v->layout)continue;
        lie_qcol_batch *b=role==LIE_QWB_DRAFT?&c->mtp:c->batch+(role==LIE_QWB_PREFILL);
        b->b=*v;b->serial=1;b->mtp=role==LIE_QWB_DRAFT;
        for(unsigned f=0;f<LIE_QCOL_FLAGS;++f) {uint64_t n=flag_bytes(v->layout);b->flags[f]=lie_qcol_slice(c->controls,at,n);at+=n;}
    }
    if(at!=p->sizes.controls_bytes)return fail(e,LIE_BACKEND_FAILED,"Original serial control reservation differs from its resource geometry");
    /* One persistent session guard survives no-logits prompt pieces without
     * a new sampling HOST frontier. Per-operator diagnostic planes stay private. */
    c->batch[1].flags[0]=c->batch[0].flags[0];if(c->mtp.b.layout)c->mtp.flags[0]=c->batch[0].flags[0];
    void *v=NULL;cudaError_t ce=cudaMallocHost(&v,4);c->pinned=(lie_cuda_span){v,v?4:0};TRY(cuda_result(ce,e));
    if(twin) {
        c->gdn_launch=p->parent->compute.gdn_launch;c->gdn_io_launch=p->parent->compute.gdn_io_launch;
        c->experts=p->parent->compute.experts;c->shift=p->parent->compute.shift;
        c->upmix=p->parent->compute.upmix;c->write_norm=p->parent->compute.write_norm;
    } else TRY(lie_qcol_prepare(c,e));
    TRY(lie_qcol_fill(guard(p),0,4,c->stream,e));c->serial_guard_initialized=1;c->phase=LIE_QCOL_IDLE;p->phase=LIE_QSER_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_create(lie_cuda_qwen_weights *weights,lie_cuda_memory *memory,lie_io *io,
    lie_qwen_ple_pipeline *pipeline,lie_cuda_completion *completion,const lie_cuda_qwen_serial_options *o,
    lie_cuda_qwen_serial **out,lie_error *e) {
    uintptr_t at=(uintptr_t)out;
    if(!out || at%_Alignof(lie_cuda_qwen_serial *) || sizeof(*out)>UINTPTR_MAX-at || *out || !weights || !memory || !io || !pipeline || !completion ||
       overlap(out,sizeof(*out),o,sizeof(*o)))return fail(e,LIE_INVALID,"Invalid original serial controller construction loans");
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(weights);lie_cuda_qwen_serial_sizes sizes;
    TRY(lie_cuda_qwen_serial_plan(host,o,0,&sizes,e));
    lie_cuda_qwen_weight_state ws;TRY(lie_cuda_qwen_weights_snapshot(weights,&ws,e));
    if(!ws.ready || ws.failed)return fail(e,LIE_INVALID,"Original serial controller requires resident main-model weights");
    void *queue=NULL;TRY(lie_cuda_completion_stream(completion,&queue,e));
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial constructor requires the idle original completion");
    int device;TRY(cuda_result(cudaGetDevice(&device),e));
    lie_cuda_qwen_serial *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial controller metadata");
    *out=p;p->options=*o;p->sizes=sizes;p->phase=LIE_QSER_FAILED;p->drained=1;
    p->family_device_bytes=sizes.device_bytes;p->family_pinned_bytes=sizes.pinned_bytes;p->family_metadata_bytes=sizes.metadata_bytes;
    lie_cuda_qwen_collective *c=&p->compute;c->owner=pthread_self();c->device=device;c->phase=LIE_QCOL_FAILED;
    c->weights=weights;c->host=host;c->c=lie_qwen_model_weights_config(host);c->memory=memory;c->io=io;c->pipeline=pipeline;c->completion=completion;
    TRY(lie_cuda_qwen_weights_pin(weights,e));p->weights_pinned=1;
    TRY(lie_cuda_memory_pin(memory,&c->stream,e));p->memory_pinned=1;
    TRY(lie_cuda_memory_kernel_setup(memory,&c->kernel_setup,e));
    if(queue!=c->stream)return fail(e,LIE_INVALID,"Original serial completion belongs to another model queue");
    p->drained=0;lie_status r=lie_cuda_qwen_serial_resources_create(weights,memory,&o->resources,&p->resources,e);
    /* Charge the whole controller reservation even when the retained resource
     * constructor failed partway. That failed owner/metadata still exists. */
    if(p->resources) {lie_error reserve_error;lie_status reserved=charge(p,&reserve_error);
        if(r==LIE_OK && reserved!=LIE_OK) {if(e)*e=reserve_error;return reserved;}}
    if(r!=LIE_OK)return r;
    return construct(p,0,e);
}
lie_status lie_cuda_qwen_serial_twin(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial **out,lie_error *e) {
    TRY(owner(p,0,e));
    if(p->parent || p->resource_borrowed || p->output_borrowed || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->phase!=LIE_QSER_IDLE ||
       !destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial *)) || *out || p->children_count==UINT32_MAX)
        return fail(e,LIE_INVALID,"Original serial twin requires an idle primary and an empty external destination");
    lie_cuda_qwen_serial_sizes sizes;TRY(lie_cuda_qwen_serial_plan(p->compute.host,&p->options,1,&sizes,e));
    lie_cuda_qwen_serial_resources *base=p->resources;
    if(base->active)return fail(e,LIE_INVALID,"Original serial twin cannot borrow another controller's scratch");
    if(sizes.device_bytes>base->layout.options.device_budget_bytes-base->reserved_device ||
       sizes.pinned_bytes>base->layout.options.pinned_budget_bytes-base->reserved_pinned ||
       sizes.metadata_bytes>base->layout.options.metadata_budget_bytes-base->reserved_metadata)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial twin exceeds the complete family envelope before allocation");
    lie_cuda_qwen_serial *q=calloc(1,sizeof(*q));if(!q)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial twin controller");
    q->options=p->options;q->sizes=sizes;q->phase=LIE_QSER_FAILED;q->parent=p;q->next=p->children;q->attached=1;q->drained=1;
    p->children=q;++p->children_count;*out=q;
    lie_cuda_qwen_collective *c=&q->compute;c->owner=p->compute.owner;c->device=p->compute.device;c->phase=LIE_QCOL_FAILED;
    c->weights=p->compute.weights;c->host=p->compute.host;c->c=p->compute.c;c->memory=p->compute.memory;
    c->io=p->compute.io;c->pipeline=p->compute.pipeline;c->completion=p->compute.completion;
    /* Reserve controller metadata/controls/temporary peak before ANY child
     * State request. State-only constructor then charges its own exact share. */
    TRY(charge(q,e));TRY(lie_cuda_qwen_weights_pin(c->weights,e));q->weights_pinned=1;
    TRY(lie_cuda_memory_pin(c->memory,&c->stream,e));q->memory_pinned=1;
    TRY(lie_cuda_memory_kernel_setup(c->memory,&c->kernel_setup,e));
    if(c->stream!=p->compute.stream)return fail(e,LIE_INVALID,"Original serial twin allocator belongs to another model queue");
    q->drained=0;TRY(lie_cuda_qwen_serial_resources_twin(p->resources,&q->resources,e));return construct(q,1,e);
}
static lie_status borrow(lie_cuda_qwen_serial *p,lie_error *e) {
    if(p->resource_borrowed)return LIE_OK;
    lie_cuda_qwen_serial_resource_view view;TRY(lie_cuda_qwen_serial_resources_borrow(p->resources,&view,&p->resource_ticket,e));
    p->resource_borrowed=1;return lie_qcol_serial_bind(&p->compute,p->resources,p->resource_ticket,e);
}
lie_status lie_cuda_qwen_serial_graphs_enable(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));
    if(p->parent || p->graphs || p->phase!=LIE_QSER_IDLE || p->resource_borrowed || p->output_borrowed || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE ||
       p->finish_queued || !p->resources || p->resources->active)
        return fail(e,LIE_INVALID,"Original serial graph attachment requires an idle unborrowed primary");
    lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial graph attachment requires an idle original completion");
    lie_cuda_qwen_serial_graph_layout layout;
    TRY(lie_cuda_qwen_serial_graph_plan(p->options.resources.capacity,p->sizes.resources.max_rows,
        p->resources->buffer_views[LIE_QWB_DRAFT].layout!=NULL,&layout,e));
    lie_cuda_qwen_serial_resources *base=p->resources;
    if(layout.metadata_bytes>base->layout.options.metadata_budget_bytes-base->reserved_metadata ||
       layout.metadata_bytes>UINT64_MAX-p->sizes.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial graph key table exceeds the family's remaining HOST reservation");
    /* Retain the full admission even if either HOST allocation fails. Source
     * metadata accounting deliberately excludes opaque CUDA SDK resources. */
    base->reserved_metadata+=layout.metadata_bytes;p->sizes.metadata_bytes+=layout.metadata_bytes;
    p->family_metadata_bytes=base->reserved_metadata;
    p->graphs=calloc(1,sizeof(*p->graphs));
    if(!p->graphs)return poison(p,fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial graph-cache metadata"));
    p->graphs->layout=layout;p->graphs->phase=LIE_QGRAPH_FAILED;
    p->graphs->entries=calloc(layout.entries,sizeof(*p->graphs->entries));
    if(!p->graphs->entries)return poison(p,fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate the original serial graph key table"));
    lie_status graph_status=lie_cuda_graph_context_create(p->compute.memory,lie_cuda_graph_context_storage(),&p->graphs->runtime,e);
    if(graph_status!=LIE_OK)return poison(p,graph_status);
    p->graphs->phase=LIE_QGRAPH_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_graphs_snapshot(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_graph_status *out,lie_error *e) {
    TRY(owner(p,1,e));if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_graph_status)))
        return fail(e,LIE_INVALID,"Invalid original serial graph status destination");
    lie_qser_graphs *g=p->graphs;
    lie_cuda_qwen_serial_graph_status state={.phase=g?g->phase:LIE_QGRAPH_DISABLED};
    if(g) {
        state.max_rows=g->layout.max_rows;state.buckets=g->layout.buckets;state.entries=g->layout.entries;
        state.metadata_bytes=g->layout.metadata_bytes;state.captures=g->captures;state.replays=g->replays;state.eager_warmups=g->eager_warmups;
        if(g->runtime)TRY(lie_cuda_graph_context_snapshot(g->runtime,&state.runtime,e));
        if(g->active) {state.active_rows=g->active->rows;state.active_context=g->active->context;state.active_mtp=g->active->mtp;}
    }
    *out=state;return LIE_OK;
}
static lie_status ngram(lie_cuda_qwen_serial *p,lie_qwen_ngram_info *ni,const lie_qwen_ngram **out,lie_error *e) {
    const lie_qwen_ple_weights *w=lie_qwen_model_weights_ple(p->compute.host,0);*out=lie_qwen_ple_weights_ngram(w);
    TRY(lie_qwen_ngram_get_info(*out,ni,e));
    if(ni->heads!=(p->compute.c->ngram_size-1)*p->compute.c->ngram_heads || ni->n!=p->resources->layout.state.state.history_rows+1)
        return fail(e,LIE_BACKEND_FAILED,"Original serial n-gram geometry changed");
    return LIE_OK;
}
static lie_status forecast(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_window *w,lie_error *e) {
    if(!w->next_rows || !p->options.prefetch || !p->compute.c->ple_count ||
       lie_qwen_ple_pipeline_table_storage(p->compute.pipeline,0)!=LIE_QWEN_PLE_SSD)return LIE_OK;
    const lie_qwen_ngram *ng;lie_qwen_ngram_info ni;TRY(ngram(p,&ni,&ng,e));
    int32_t history[32];for(uint32_t j=0;j<ni.n-1;++j)history[j]=(int32_t)p->compute.view.states[0].history[j];
    TRY(lie_qwen_ngram_history(ng,history,p->tokens,w->rows,history,e));
    uint64_t *keys=p->compute.ngram_ids+(uint64_t)p->sizes.max_rows*ni.heads;
    TRY(lie_qwen_ngram_ids(ng,history,w->next_tokens,w->next_rows,keys,(size_t)w->next_rows*ni.heads,e));
    uint32_t accepted=0;TRY(lie_qwen_ple_pipeline_prefetch(p->compute.pipeline,0,keys,w->next_rows*ni.heads,&accepted,e));
    if(!accepted)return fail(e,LIE_RESOURCE_LIMIT,"Original serial read-ahead lost its admitted future slot");
    ++p->prefetches;
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_begin(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_window *w,
    lie_cuda_qwen_serial_ticket *out,uint32_t *accepted,lie_error *e) {
    TRY(owner(p,0,e));
    if(!destination(p,w,sizeof(*w),_Alignof(lie_cuda_qwen_serial_window)) ||
       !destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_ticket)) || !destination(p,accepted,sizeof(*accepted),_Alignof(uint32_t)) ||
       overlap(w,sizeof(*w),out,sizeof(*out)) || overlap(w,sizeof(*w),accepted,sizeof(*accepted)) || overlap(out,sizeof(*out),accepted,sizeof(*accepted)))
        return fail(e,LIE_INVALID,"Invalid original serial window metadata or output destination");
    if((p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) || p->output_borrowed || p->finish_queued || p->warm_active || p->active_kept || p->mtp_phase!=LIE_QSER_MTP_IDLE ||
       w->abi_version!=1 || w->struct_bytes!=sizeof(*w) || w->prefill>1 || w->logits>1 || !w->rows ||
       w->rows>(w->prefill?p->options.resources.prefill_rows:p->sizes.resources.max_rows) ||
       p->compute.positions[0]>p->options.resources.capacity || w->rows>p->options.resources.capacity-p->compute.positions[0] ||
       w->next_rows>p->options.resources.prefill_rows || (w->next_rows && !w->prefill) ||
       !destination(p,w->tokens,(size_t)w->rows*4,_Alignof(int32_t)) ||
       (w->next_rows && !destination(p,w->next_tokens,(size_t)w->next_rows*4,_Alignof(int32_t))) ||
       overlap(w->tokens,(uint64_t)w->rows*4,out,sizeof(*out)) || overlap(w->tokens,(uint64_t)w->rows*4,accepted,sizeof(*accepted)) ||
       overlap(w->next_tokens,(uint64_t)w->next_rows*4,out,sizeof(*out)) || overlap(w->next_tokens,(uint64_t)w->next_rows*4,accepted,sizeof(*accepted)))
        return fail(e,LIE_INVALID,"Original serial window exceeds its state/buffer admission");
    for(uint32_t i=0;i<w->rows;++i)if(w->tokens[i]<0 || (uint32_t)w->tokens[i]>=p->compute.c->vocab)return fail(e,LIE_INVALID,"Original serial token is outside the model vocabulary");
    for(uint32_t i=0;i<w->next_rows;++i)if(w->next_tokens[i]<0 || (uint32_t)w->next_tokens[i]>=p->compute.c->vocab)return fail(e,LIE_INVALID,"Original serial forecast token is outside the model vocabulary");
    if(p->generation==UINT64_MAX || p->windows==UINT64_MAX || p->ple_reads==UINT64_MAX || p->prefetches==UINT64_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial controller ticket or counter space is exhausted");
    *accepted=0;lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return LIE_OK;
    lie_cuda_qwen_serial_resources *base=p->resources->parent?p->resources->parent:p->resources;
    if(base->active && base->active!=p->resources)return LIE_OK;
    uint32_t room=0;TRY(lie_qwen_ple_pipeline_admit(p->compute.pipeline,p->options.prefetch && w->next_rows && p->compute.c->ple_count,&room,e));
    if(!room)return LIE_OK;
    lie_status r=borrow(p,e);if(r!=LIE_OK)return poison(p,r);
    memcpy(p->tokens,w->tokens,(size_t)w->rows*4);
    r=lie_qcol_serial_begin(&p->compute,w->prefill,p->tokens,w->rows,w->logits,e);if(r!=LIE_OK)return poison(p,r);
    p->role=w->prefill;p->rows=w->rows;p->logits=w->logits;p->ids_staged=p->diagnostic_queued=0;p->drained=0;
    r=forecast(p,w,e);if(r!=LIE_OK)return poison(p,r);
    ++p->generation;++p->windows;p->phase=LIE_QSER_STAGE;
    *out=(lie_cuda_qwen_serial_ticket){p,p->generation};*accepted=1;return LIE_OK;
}
static lie_status stage_ids(lie_cuda_qwen_serial *p,uint32_t *ready,lie_error *e) {
    lie_qcol_batch *b=batch(p);*ready=0;
    if(p->stage_queries==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial stage query counter exhausted");
    ++p->stage_queries;
    cudaError_t ce=cudaEventQuery(b->b.staged_event);if(ce==cudaErrorNotReady)return LIE_OK;TRY(cuda_result(ce,e));
    /* Original stage copies token IDs before the possibly waiting PLE gather.
     * Immutable owner IDs also preserve ple_last across MTP pbuf reuse. */
    memcpy(b->b.tensors[LIE_QWB_IDS_HOST].data,p->tokens,(size_t)p->rows*4);
    TRY(cuda_result(cudaMemcpyAsync(b->b.tensors[LIE_QWB_IDS].data,b->b.tensors[LIE_QWB_IDS_HOST].data,(size_t)p->rows*4,cudaMemcpyHostToDevice,p->compute.stream),e));
    p->ids_staged=1;
    if(p->compute.c->ple_count) {
        const lie_qwen_ngram *ng;lie_qwen_ngram_info ni;TRY(ngram(p,&ni,&ng,e));
        int32_t history[32];for(uint32_t j=0;j<ni.n-1;++j)history[j]=(int32_t)p->compute.view.states[0].history[j];
        TRY(lie_qwen_ngram_ids(ng,history,p->tokens,p->rows,p->compute.ngram_ids,(size_t)p->rows*ni.heads,e));
        uint32_t accepted=0;TRY(lie_qwen_ple_pipeline_gather(p->compute.pipeline,0,p->compute.ngram_ids,p->rows*ni.heads,&b->io,&accepted,e));
        if(!accepted)return fail(e,LIE_RESOURCE_LIMIT,"Original serial gather lost its admitted current slot");
        b->io_active=1;++p->ple_reads;p->phase=LIE_QSER_PLE;
    }
    *ready=1;return LIE_OK;
}
static lie_status stage_ple(lie_cuda_qwen_serial *p,uint32_t *ready,lie_error *e) {
    lie_qcol_batch *b=batch(p);*ready=0;
    if(b->io_active) {
        lie_qwen_ple_pipeline_result io;TRY(lie_qwen_ple_pipeline_observe(p->compute.pipeline,b->io,&io,e));if(!io.ready)return LIE_OK;
        if(io.cancelled || io.status!=LIE_OK)return fail(e,io.cancelled?LIE_CANCELLED:io.status,"Original serial PLE table gather failed");
        const lie_qwen_ple_weights *w=lie_qwen_model_weights_ple(p->compute.host,0);const lie_qwen_ngram *ng;lie_qwen_ngram_info ni;
        TRY(ngram(p,&ni,&ng,e));lie_affine4_layout layout;size_t scratch;
        TRY(lie_qwen_ple_weights_gather_layout(w,p->rows*ni.heads,&layout,&scratch,e));
        if(io.bytes!=layout.bytes)return fail(e,LIE_BACKEND_FAILED,"Original serial PLE raw layout changed");
        uint32_t bf16=lie_qwen_ple_weights_table_bits(w)==16,planes=bf16?1:3;
        uint64_t sizes[]={layout.words_bytes,layout.biases_offset-layout.scales_offset,layout.bytes-layout.biases_offset};
        uint64_t offsets[]={0,layout.scales_offset,layout.biases_offset};unsigned hosts[]={LIE_QWB_PLE_HW,LIE_QWB_PLE_HS,LIE_QWB_PLE_HB},devices[]={LIE_QWB_PLE_W,LIE_QWB_PLE_S,LIE_QWB_PLE_B};
        if(bf16) {hosts[0]=LIE_QWB_PLE_HV;devices[0]=LIE_QWB_PLE_V;}
        for(unsigned i=0;i<planes;++i)if(sizes[i]>b->b.tensors[hosts[i]].bytes || sizes[i]>b->b.tensors[devices[i]].bytes ||
            offsets[i]>io.bytes || sizes[i]>io.bytes-offsets[i])return fail(e,LIE_BACKEND_FAILED,"Original serial PLE loan differs from its admitted storage");
        for(unsigned i=0;i<planes;++i)memcpy(b->b.tensors[hosts[i]].data,(const char *)io.data+offsets[i],(size_t)sizes[i]);
        for(unsigned i=0;i<planes;++i) {
            TRY(cuda_result(cudaMemcpyAsync(b->b.tensors[devices[i]].data,b->b.tensors[hosts[i]].data,(size_t)sizes[i],cudaMemcpyHostToDevice,p->compute.stream),e));
        }
        TRY(lie_qwen_ple_pipeline_release(p->compute.pipeline,b->io,e));b->io_active=0;
    }
    TRY(cuda_result(cudaEventRecord(b->b.staged_event,p->compute.stream),e));b->staged=1;*ready=1;p->phase=LIE_QSER_RUNNABLE;return LIE_OK;
}
static lie_status diagnostic(lie_cuda_qwen_serial *p,lie_error *e) {
    lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial diagnostic requires the sampler's idle completion frontier");
    p->frontier_generation=cs.generation;p->frontier_completed=cs.completed;
    TRY(cuda_result(cudaMemcpyAsync(p->compute.pinned.data,guard(p).data,4,cudaMemcpyDeviceToHost,p->compute.stream),e));
    p->diagnostic_queued=1;return LIE_OK;
}
static lie_status step(lie_cuda_qwen_serial *p,lie_error *e) {
    if(p->phase==LIE_QSER_STAGE) {uint32_t ready=0;TRY(stage_ids(p,&ready,e));if(!ready || p->phase==LIE_QSER_PLE)return LIE_OK;return stage_ple(p,&ready,e);}
    if(p->phase==LIE_QSER_PLE) {uint32_t ready=0;return stage_ple(p,&ready,e);}
    if(p->phase!=LIE_QSER_RUNNABLE)return LIE_OK;
    lie_cuda_qwen_collective *c=&p->compute;
    if(p->graphs && !p->role && p->logits && p->rows<=p->graphs->layout.max_rows) {
        uint32_t ready=0;TRY(lie_qser_graph_step(p,0,&ready,e));if(!ready)return LIE_OK;
        TRY(diagnostic(p,e));p->phase=LIE_QSER_OUTPUT;return LIE_OK;
    }
    if(!c->embedded) {TRY(lie_qcol_embed(c,e));c->embedded=1;return LIE_OK;}
    if(c->layer<c->c->layers)return lie_qcol_layer(c,e);
    TRY(lie_qcol_finish(c,e));
    /* Full prefill clones before MTP/commit, then queues its one final guard
     * readback before the original first sampler. Primitive clients keep their
     * existing immediate output diagnostic. Neither adds a separate event. */
    if(p->logits && !p->prefill_active)TRY(diagnostic(p,e));
    p->phase=LIE_QSER_OUTPUT;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_step(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));if(p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE)return fail(e,LIE_INVALID,"Another serial warmup or MTP window owns progress");
    lie_status r=step(p,e);return r==LIE_OK?r:poison(p,r);
}
lie_status lie_cuda_qwen_serial_output_get(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_ticket t,lie_cuda_qwen_serial_output *out,lie_error *e) {
    TRY(owner(p,0,e));TRY(ticket(p,t,e));
    if(p->phase!=LIE_QSER_OUTPUT || p->output_borrowed || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || !destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_output)))
        return fail(e,LIE_INVALID,"Original serial queued output is absent, borrowed or aliases its owner");
    lie_qcol_batch *b=batch(p);uint32_t rows=p->compute.head_rows[p->role];
    *out=(lie_cuda_qwen_serial_output){.rows=p->rows,.logit_rows=rows,.vocabulary=p->compute.c->vocab,
        .position=p->compute.positions[0],.prefill=p->role,.stream=p->compute.stream,
        .logits=rows?lie_qcol_slice(b->b.tensors[LIE_QWB_LOGITS],0,(uint64_t)rows*p->compute.c->vocab*2):(lie_cuda_span){0},
        .streams=lie_qcol_slice(b->b.tensors[LIE_QWB_STREAMS],0,(uint64_t)p->rows*p->compute.c->hidden*p->compute.c->hc_streams*2),.guard=guard(p)};
    p->output_borrowed=1;return LIE_OK;
}
static lie_status completed(lie_cuda_qwen_serial *p,lie_cuda_completion_ticket point,uint64_t generation,uint64_t count,uint32_t *ready,lie_error *e) {
    *ready=0;lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase==LIE_CUDA_COMPLETION_FAILED)return fail(e,LIE_BACKEND_FAILED,"Original serial completion frontier is poisoned");
    if(point.owner!=p->compute.completion || point.generation!=cs.generation || point.generation<=generation)
        return fail(e,LIE_INVALID,"Original serial consumer requires the latest later original completion generation");
    if(cs.phase==LIE_CUDA_COMPLETION_ARMED || cs.phase==LIE_CUDA_COMPLETION_READY) {
        uint32_t done=0;TRY(lie_cuda_completion_observe(p->compute.completion,point,&done,e));if(!done)return LIE_OK;
        TRY(completion_state(p,&cs,e));
    }
    if((cs.phase!=LIE_CUDA_COMPLETION_IDLE && cs.phase!=LIE_CUDA_COMPLETION_READY) || cs.completed<=count)return LIE_OK;
    *ready=1;return LIE_OK;
}
lie_status lie_qser_completed(lie_cuda_qwen_serial *p,lie_cuda_completion_ticket t,uint64_t g,uint64_t c,uint32_t *ready,lie_error *e) {
    return completed(p,t,g,c,ready,e);
}
lie_status lie_cuda_qwen_serial_output_retire(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_ticket t,
    lie_cuda_completion_ticket point,uint32_t *ready,lie_error *e) {
    TRY(owner(p,0,e));TRY(ticket(p,t,e));
    if(p->phase!=LIE_QSER_OUTPUT || !p->output_borrowed || !destination(p,ready,sizeof(*ready),_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Original serial output has no retained consumer loan");
    *ready=0;
    if(!p->diagnostic_queued) {lie_status r=diagnostic(p,e);return r==LIE_OK || r==LIE_INVALID?r:poison(p,r);}
    uint32_t done=0;lie_status r=completed(p,point,p->frontier_generation,p->frontier_completed,&done,e);
    if(r!=LIE_OK)return r==LIE_INVALID?r:poison(p,r);
    if(!done)return LIE_OK;
    uint32_t status;memcpy(&status,p->compute.pinned.data,4);
    if(status)return poison(p,fail(e,LIE_BACKEND_FAILED,"Original serial numerical guard rejected the queued forward"));
    p->output_borrowed=0;p->phase=LIE_QSER_ACCEPTABLE;*ready=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_output_retire_ordered(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_ticket t,lie_error *e) {
    TRY(owner(p,0,e));TRY(ticket(p,t,e));
    if(p->phase!=LIE_QSER_OUTPUT || !p->output_borrowed || p->logits || p->diagnostic_queued)
        return fail(e,LIE_INVALID,"Only an intermediate no-logits serial output can retire by same-queue ordering");
    p->output_borrowed=0;p->phase=LIE_QSER_ACCEPTABLE;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_commit(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_ticket t,uint32_t keep,lie_error *e) {
    TRY(owner(p,0,e));TRY(ticket(p,t,e));
    if(p->phase!=LIE_QSER_ACCEPTABLE || p->output_borrowed || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->commits==UINT64_MAX ||
       (p->active_kept && (p->active_kept->phase!=LIE_QKEPT_PREPARED || keep!=p->rows)))
        return fail(e,LIE_INVALID,"Original serial commit requires retired output consumers");
    lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial commit requires retired original sampling/capture frontiers");
    p->commit_generation=cs.generation;p->commit_completed=cs.completed;
    lie_status r=lie_qcol_serial_commit(&p->compute,keep,e);if(r!=LIE_OK)return p->compute.phase==LIE_QCOL_FAILED?poison(p,r):r;
    p->phase=LIE_QSER_COMMITTED;p->drained=p->finish_queued=0;++p->commits;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_reset(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));
    if(p->cache && p->cache->count && !p->cache_enter)return fail(e,LIE_INVALID,"Original serial cache must invalidate branches before State reset");
    if((p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) || p->output_borrowed || p->finish_queued || p->warm_active || p->active_kept || p->mtp_phase!=LIE_QSER_MTP_IDLE)
        return fail(e,LIE_INVALID,"Original serial reset retains active output or numerical work");
    lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial reset requires retired external frontiers");
    lie_cuda_qwen_serial_resources *base=p->resources->parent?p->resources->parent:p->resources;
    if(base->active && base->active!=p->resources)return fail(e,LIE_INVALID,"Original serial reset refuses another twin's active scratch loan");
    lie_status r=borrow(p,e);if(r!=LIE_OK)return poison(p,r);
    lie_cuda_qwen_slot_view *st=p->resources->state->views;
    lie_cuda_span zero[]={st->conv,st->rec,st->ple_tail};
    for(unsigned i=0;i<3;++i)if(zero[i].bytes) {r=cuda_result(cudaMemsetAsync(zero[i].data,0,(size_t)zero[i].bytes,p->compute.stream),e);if(r!=LIE_OK)return poison(p,r);}
    memset(p->resources->state->states[0].cur,0,sizeof(p->resources->state->states[0].cur));
    for(uint32_t j=0;j<p->resources->layout.state.state.history_rows;++j)p->resources->state->states[0].history[j]=p->compute.c->ple_eos;
    /* Neural State reset must not erase a preceding queued unused absorb's
     * numerical fault. The LIE diagnostic guard is initialized once and stays
     * sticky for this owner, including fresh prompts on the same queue. */
    lie_cuda_span positions[]={st->pos,st->rope_delta,st->mtp_pos};
    for(unsigned i=0;i<3;++i) {r=lie_qcol_fill(positions[i],0,4,p->compute.stream,e);if(r!=LIE_OK)return poison(p,r);}
    p->compute.positions[0]=p->compute.mtp_positions[0]=p->compute.mtp_drafted[0]=0;
    for(unsigned i=0;i<2;++i) {p->compute.batch[i].rows=p->compute.batch[i].count=p->compute.batch[i].ends_count=0;p->compute.batch[i].pending_active=0;}
    memset(p->resources->chain_rows,0,sizeof(p->resources->chain_rows));
    p->compute.serial_tokens=NULL;p->compute.serial_finished=p->compute.serial_committed=0;p->compute.serial_guard_initialized=1;
    p->phase=LIE_QSER_IDLE;p->rows=p->output_borrowed=p->diagnostic_queued=p->drained=0;return LIE_OK;
}
static lie_status resource_retire(lie_cuda_qwen_serial *p,lie_error *e) {
    if(p->resource_borrowed) {TRY(lie_cuda_qwen_serial_resources_retire(p->resources,p->resource_ticket,e));p->resource_borrowed=0;}
    p->compute.serial_resources=NULL;p->compute.serial_ticket=(lie_cuda_qwen_serial_resource_ticket){0};
    for(unsigned i=0;i<2;++i) {p->compute.batch[i].rows=p->compute.batch[i].count=p->compute.batch[i].ends_count=0;}
    p->compute.serial_tokens=NULL;p->compute.serial_finished=p->compute.serial_committed=0;return LIE_OK;
}
lie_status lie_qser_first_finish(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));lie_cuda_qwen_serial_sample *s=p->sample;
    if(!s || s->phase!=LIE_QSS_DONE || !s->first || s->kept!=1 || s->borrowed || p->sample_active ||
       p->prefill_active || p->cache_active || p->warm_active || p->prompt_warm_active || p->decode_active || p->draft_active ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || p->output_borrowed || p->finish_queued ||
       (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) || p->compute.batch[0].io_active || p->compute.batch[1].io_active)
        return fail(e,LIE_INVALID,"Original early stop requires this State's completed first-token consumer");
    uint32_t ready=0;TRY(completed(p,s->point,p->commit_generation,p->commit_completed,&ready,e));
    if(!ready)return fail(e,LIE_INVALID,"Original early first-token stop retains prompt commit");
    TRY(resource_retire(p,e));p->phase=LIE_QSER_IDLE;p->drained=1;return LIE_OK;
}
lie_status lie_qser_tail_observe(lie_cuda_qwen_serial *p,lie_cuda_completion_ticket point,lie_error *e) {
    lie_cuda_qwen_serial *base=primary(p);if(!base->tail_pending)return LIE_OK;
    uint32_t ready=0;TRY(completed(base,point,base->tail_generation,base->tail_completed,&ready,e));
    if(!ready)return fail(e,LIE_INVALID,"Original previous unused absorb has no later completed consumer");
    uint32_t status;memcpy(&status,base->compute.pinned.data,4);
    if(status)return poison(base,fail(e,LIE_BACKEND_FAILED,"Original previous unused absorb numerical guard rejected queued work"));
    base->tail_pending=0;return LIE_OK;
}
lie_status lie_qser_prompt_warm_reset_ordered(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));lie_cuda_qwen_serial_prompt_warm *w=p->prompt_warm;
    if(!w || !p->prompt_warm_enter || !p->prompt_warm_active || w->phase!=LIE_QPW_RESET || !w->reset_queued ||
       p->sample || p->prefill || p->cache || p->draft || p->decode || p->kept_count || p->warm_active ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || p->output_borrowed || p->finish_queued || p->phase!=LIE_QSER_IDLE ||
       p->compute.positions[0] || p->compute.mtp_positions[0] || p->compute.mtp_drafted[0] ||
       p->compute.batch[0].io_active || p->compute.batch[1].io_active || !p->resource_borrowed || p->compute.stream!=p->resources->stream)
        return fail(e,LIE_INVALID,"Only the original queued synthetic warm reset can release ordered scratch eligibility");
    /* Actual State zeros remain on the existing queue. Their allocation owner
     * survives; the next request's same-queue reset/forward is ordered after. */
    TRY(resource_retire(p,e));p->drained=0;return LIE_OK;
}
lie_status lie_qser_decode_final_ordered(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));lie_cuda_qwen_serial_decode *d=p->decode;
    if(!d || !p->decode_enter || !p->decode_active || d->phase!=LIE_QDEC_FINAL || !d->end_ns ||
       !p->draft || d->draft!=p->draft || p->draft->phase!=LIE_QSD_IDLE || p->draft->limit || !p->draft->source_pending ||
       p->draft->prefill || p->draft_active || p->sample_active || p->prefill_active || p->cache_active || p->warm_active ||
       p->output_borrowed || p->mtp_output_borrowed || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->finish_queued ||
       (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) || p->compute.batch[0].io_active || p->compute.batch[1].io_active ||
       !p->resource_borrowed || p->compute.stream!=p->resources->stream)
        return fail(e,LIE_INVALID,"Only the original fully submitted post-timer absorb can release ordered scratch eligibility");
    /* No allocation or source is released. The next original same-queue
     * reader/writer runs after this already submitted head; State is distinct
     * in a twin. HOST eligibility is not a GPU-completion claim. */
    TRY(resource_retire(p,e));p->phase=LIE_QSER_IDLE;p->drained=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_finish(lie_cuda_qwen_serial *p,lie_cuda_completion_ticket point,uint32_t *ready,lie_error *e) {
    TRY(owner(p,0,e));
    if(!destination(p,ready,sizeof(*ready),_Alignof(uint32_t)) || (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) || p->output_borrowed || p->warm_active || p->active_kept || p->mtp_phase!=LIE_QSER_MTP_IDLE ||
       p->compute.batch[0].io_active || p->compute.batch[1].io_active)return fail(e,LIE_INVALID,"Original serial session retains output or I/O consumers");
    *ready=0;if(!p->resource_borrowed) {*ready=1;return LIE_OK;}
    if(!p->finish_queued) {
        lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial finish requires an idle final frontier");
        p->commit_generation=cs.generation;p->commit_completed=cs.completed;
        lie_status r=cuda_result(cudaMemcpyAsync(p->compute.pinned.data,guard(p).data,4,cudaMemcpyDeviceToHost,p->compute.stream),e);
        if(r!=LIE_OK)return poison(p,r);
        p->finish_queued=1;
        return LIE_OK;
    }
    uint32_t done=0;lie_status r=completed(p,point,p->commit_generation,p->commit_completed,&done,e);
    if(r!=LIE_OK)return r==LIE_INVALID?r:poison(p,r);
    if(!done)return LIE_OK;
    uint32_t status;memcpy(&status,p->compute.pinned.data,4);
    if(status)return poison(p,fail(e,LIE_BACKEND_FAILED,"Original serial session numerical guard rejected queued work"));
    r=resource_retire(p,e);if(r!=LIE_OK)return poison(p,r);
    p->phase=LIE_QSER_IDLE;p->finish_queued=0;p->drained=1;*ready=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_snapshot(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_status *out,lie_error *e) {
    TRY(owner(p,1,e));if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_status)))return fail(e,LIE_INVALID,"Invalid original serial status destination");
    lie_cuda_qwen_serial *base=primary(p);uint64_t d=base->family_device_bytes,h=base->family_pinned_bytes,m=base->family_metadata_bytes;
    if(base->resources) {d=base->resources->reserved_device;h=base->resources->reserved_pinned;m=base->resources->reserved_metadata;}
    *out=(lie_cuda_qwen_serial_status){.phase=p->phase,.twin=p->parent!=NULL,.children=p->children_count,.rows=p->rows,.layer=p->compute.layer,
        .position=p->compute.positions[0],.output_borrowed=p->output_borrowed,.resource_borrowed=p->resource_borrowed,
        .io_pending=p->compute.batch[0].io_active+p->compute.batch[1].io_active,.closing=p->closing,.poll_required=p->phase==LIE_QSER_STAGE,
        .kept=p->kept_count,.kept_active=p->active_kept!=NULL,.prefill=p->prefill!=NULL,.prefill_active=p->prefill_active,
        .cache=p->cache!=NULL,.cache_active=p->cache_active,.cached_prefixes=p->cache?p->cache->count:0,
        .sample=p->sample!=NULL,.sample_active=p->sample_active,
        .draft=p->draft!=NULL,.draft_active=p->draft_active,.draft_source_pending=p->draft?p->draft->source_pending:0,
        .decode=p->decode!=NULL,.decode_active=p->decode_active,
        .prompt_warm=p->prompt_warm!=NULL,.prompt_warm_active=p->prompt_warm_active,
        .fallback=p->fallback!=NULL,.fallback_active=p->fallback?p->fallback->active:0,.lazy_twin=p->fallback && p->fallback->twin,
        .request=p->request!=NULL,.request_active=p->request?p->request->active:0,.tail_pending=base->tail_pending,
        .generation=p->generation,.windows=p->windows,.commits=p->commits,.ple_reads=p->ple_reads,.prefetches=p->prefetches,.stage_queries=p->stage_queries,
        .device_bytes=p->sizes.device_bytes,.pinned_bytes=p->sizes.pinned_bytes,.metadata_bytes=p->sizes.metadata_bytes,
        .family_device_bytes=d,.family_pinned_bytes=h,.family_metadata_bytes=m};return LIE_OK;
}
int lie_cuda_qwen_serial_fd(const lie_cuda_qwen_serial *p,uint32_t io,uint32_t kind) {
    if(!p || io>1 || kind>1)return -1;
    return io?lie_wake_fd(lie_qwen_ple_pipeline_wake(p->compute.pipeline),kind):lie_cuda_completion_fd(p->compute.completion,kind);
}
static lie_status drain(lie_cuda_qwen_serial *p,lie_error *e) {
    if(p->resources) {
        lie_cuda_qwen_serial_resources *base=p->resources->parent?p->resources->parent:p->resources;
        if(base->active && base->active!=p->resources)return fail(e,LIE_INVALID,"Original serial teardown refuses another twin's live scratch loan");
    }
    TRY(lie_qser_graph_abort(p,e));
    TRY(warm_abort(p,e));
    lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE && cs.phase!=LIE_CUDA_COMPLETION_FAILED)
        return fail(e,LIE_INVALID,"Abort external original sampler/capture borrowers before serial teardown");
    for(unsigned i=0;i<2;++i)if(p->compute.batch[i].io_active) {
        lie_qcol_batch *b=p->compute.batch+i;TRY(lie_qwen_ple_pipeline_cancel(p->compute.pipeline,b->io,e));
        lie_qwen_ple_pipeline_result result;TRY(lie_qwen_ple_pipeline_observe(p->compute.pipeline,b->io,&result,e));
        if(!result.ready)return fail(e,LIE_INVALID,"Original serial teardown retains a live cancelled PLE gather");
        TRY(lie_qwen_ple_pipeline_release(p->compute.pipeline,b->io,e));b->io_active=0;
    }
    if(p->compute.stream && !p->drained) {TRY(cuda_result(cudaStreamSynchronize(p->compute.stream),e));p->drained=1;}
    if(p->warm_active) {
        p->warm_phase=LIE_QSWARM_FAILED;
        if(p->graphs)p->warm_captures=p->graphs->captures-p->warm_before;
    }
    mtp_clear(p);p->output_borrowed=p->warm_active=0;return resource_retire(p,e);
}
lie_status lie_cuda_qwen_serial_abort(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,1,e));
    if(p->engine && p->engine->active && !p->engine->enter)return fail(e,LIE_INVALID,"Abort original engine startup before model teardown");
    if(p->request && p->request->active && !p->request->enter)return fail(e,LIE_INVALID,"Abort original serial request before model teardown");
    if(p->fallback && p->fallback->active && !p->fallback->enter)return fail(e,LIE_INVALID,"Abort original serial fallback before model teardown");
    if(p->prompt_warm_active && !p->prompt_warm_enter)return fail(e,LIE_INVALID,"Abort original prompt warm before model teardown");
    if(p->decode_active && !p->decode_enter)return fail(e,LIE_INVALID,"Abort original serial decode before model teardown");
    if(p->sample && p->sample_active && !p->sample_enter)return fail(e,LIE_INVALID,"Abort original serial sampling consumers before model teardown");
    if(p->draft && (p->draft_active || p->draft->source_pending) && !p->draft_enter)return fail(e,LIE_INVALID,"Abort original serial draft consumers before model teardown");
    TRY(drain(p,e));p->tail_pending=0;return poison(p,LIE_OK);
}
lie_status lie_cuda_qwen_serial_close(lie_cuda_qwen_serial **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original serial controller handle");
    lie_cuda_qwen_serial *p=*out;
    if(!p)return LIE_OK;
    TRY(owner(p,1,e));
    if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial *)) || p->children_count || p->kept_count || p->prefill || p->cache || p->sample || p->draft || p->decode || p->prompt_warm || p->fallback || p->request || p->engine ||
       ((p->output_borrowed || p->mtp_output_borrowed) && p->phase!=LIE_QSER_FAILED))return fail(e,LIE_INVALID,"Original serial close retains twins or external output consumers");
    TRY(drain(p,e));p->closing=1;
    /* Captured pointers outlive every replay. Destroy every exec/graph before
     * releasing controls, State, buffers, model pins or the retained queue. */
    TRY(lie_qser_graph_close(p,e));
    for(unsigned i=0;i<6;++i)TRY(lie_qcol_retire(&p->compute,p->compute.temporary+i,e));
    TRY(lie_qcol_retire(&p->compute,&p->compute.controls,e));
    if(p->compute.pinned.data) {TRY(cuda_result(cudaFreeHost(p->compute.pinned.data),e));p->compute.pinned=(lie_cuda_span){0};}
    if(p->pipeline_pinned) {TRY(lie_qwen_ple_pipeline_unpin(p->compute.pipeline,e));p->pipeline_pinned=0;}
    TRY(lie_cuda_qwen_serial_resources_close(&p->resources,e));
    if(p->memory_pinned) {TRY(lie_cuda_memory_unpin(p->compute.memory,e));p->memory_pinned=0;}
    if(p->weights_pinned) {TRY(lie_cuda_qwen_weights_unpin(p->compute.weights,e));p->weights_pinned=0;}
    if(p->attached) {
        lie_cuda_qwen_serial **at=&p->parent->children;while(*at && *at!=p)at=&(*at)->next;
        if(!*at)return fail(e,LIE_BACKEND_FAILED,"Original serial twin controller link is missing");
        if(p->extra_charged) {
            lie_cuda_qwen_serial_resources *base=p->parent->resources;
            base->reserved_device-=p->sizes.device_bytes-p->sizes.resources.device_bytes;
            base->reserved_pinned-=p->sizes.pinned_bytes-p->sizes.resources.pinned_bytes;
            base->reserved_metadata-=p->sizes.metadata_bytes-p->sizes.resources.metadata_bytes;
            p->extra_charged=0;
        }
        *at=p->next;--p->parent->children_count;
    }
    free(p->tokens);free(p->mtp_tokens);free(p->compute.ngram_ids);free(p);*out=NULL;return LIE_OK;
}
static lie_qcol_batch *mtp_batch(lie_cuda_qwen_serial *p) {return p->mtp_window.prefill?&p->compute.absorb:&p->compute.mtp;}
static lie_status mtp_ticket(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_mtp_ticket t,lie_error *e) {
    if(t.owner!=p || !t.generation || t.generation!=p->mtp_generation)return fail(e,LIE_INVALID,"Original serial MTP ticket is stale");
    return LIE_OK;
}
static void mtp_clear(lie_cuda_qwen_serial *p) {
    lie_qcol_batch *b=mtp_batch(p);b->rows=b->count=b->ends_count=b->pending_active=b->staged=0;
    b->pending=(lie_cuda_hc_writeback_args){0};p->mtp_window.tokens=NULL;p->mtp_window.streams=(lie_cuda_span){0};p->mtp_window.rows=0;
    p->mtp_phase=LIE_QSER_MTP_IDLE;p->mtp_output_borrowed=p->mtp_diagnostic_queued=0;
}
static lie_status mtp_start(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_mtp_window *w,lie_error *e) {
    TRY(borrow(p,e));
    if(w->tokens!=p->mtp_tokens)memcpy(p->mtp_tokens,w->tokens,(size_t)w->rows*4);
    p->mtp_window=*w;p->mtp_window.tokens=p->mtp_tokens;p->mtp_diagnostic_queued=p->mtp_output_borrowed=0;
    if(w->prefill) {
        p->compute.absorb=(lie_qcol_batch){.b=p->compute.batch[1].b,.mtp=1};
        memcpy(p->compute.absorb.flags,p->compute.batch[1].flags,sizeof(p->compute.absorb.flags));
    }
    if(w->kind==LIE_QSER_MTP_ABSORB && p->compute.mtp_drafted[0]) {
        uint32_t next=p->compute.mtp_positions[0]-p->compute.mtp_drafted[0];
        TRY(lie_qcol_fill(p->compute.view.states[0].mtp_pos,next,4,p->compute.stream,e));
        p->compute.mtp_positions[0]=next;p->compute.mtp_drafted[0]=0;
    }
    p->mtp_base=p->compute.mtp_positions[0];p->mtp_phase=LIE_QSER_MTP_STAGE;p->drained=0;
    ++p->mtp_generation;++p->mtp_forwards;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_mtp_begin(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_mtp_window *w,
    lie_cuda_qwen_serial_mtp_ticket *out,uint32_t *accepted,lie_error *e) {
    TRY(owner(p,0,e));
    if(p->parent || !p->mtp_tokens || !lie_cuda_qwen_weights_mtp(p->compute.weights))
        return fail(e,LIE_UNSUPPORTED,"Original serial MTP requires the primary's resident MTP weights and buffers");
    if(!destination(p,w,sizeof(*w),_Alignof(lie_cuda_qwen_serial_mtp_window)) ||
       !destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_mtp_ticket)) || !destination(p,accepted,sizeof(*accepted),_Alignof(uint32_t)) ||
       overlap(w,sizeof(*w),out,sizeof(*out)) || overlap(w,sizeof(*w),accepted,sizeof(*accepted)) || overlap(out,sizeof(*out),accepted,sizeof(*accepted)))
        return fail(e,LIE_INVALID,"Invalid original serial MTP metadata or output destination");
    uint64_t wide=(uint64_t)p->compute.c->hidden*p->compute.c->hc_streams*2,at=(uintptr_t)w->streams.data;
    if(p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->output_borrowed || p->finish_queued ||
       (p->active_kept && (p->active_kept->phase!=LIE_QKEPT_PREPARED || !p->active_kept->use_mtp || w->kind!=LIE_QSER_MTP_PREFILL)) ||
       (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_ACCEPTABLE && p->phase!=LIE_QSER_COMMITTED) ||
       w->abi_version!=1 || w->struct_bytes!=sizeof(*w) || w->prefill>1 || w->last_only>1 || w->logits>1 ||
       (unsigned)w->kind>LIE_QSER_MTP_DRAFT || !w->rows || w->rows>(w->prefill?p->options.resources.prefill_rows:p->sizes.resources.max_rows) ||
       !destination(p,w->tokens,(size_t)w->rows*4,_Alignof(int32_t)) || !at || at%2 || wide*w->rows>UINTPTR_MAX-at ||
       w->streams.bytes<wide*w->rows || overlap(w->tokens,(uint64_t)w->rows*4,out,sizeof(*out)) ||
       overlap(w->tokens,(uint64_t)w->rows*4,accepted,sizeof(*accepted)) ||
       overlap(w->streams.data,wide*w->rows,out,sizeof(*out)) || overlap(w->streams.data,wide*w->rows,accepted,sizeof(*accepted)))
        return fail(e,LIE_INVALID,"Original serial MTP window exceeds its buffer or consumer admission");
    if((w->kind==LIE_QSER_MTP_PREFILL && (!w->prefill || !w->last_only || w->logits)) ||
       (w->kind==LIE_QSER_MTP_ABSORB && (w->prefill || !w->last_only || !w->logits)) ||
       (w->kind==LIE_QSER_MTP_DRAFT && (w->prefill || !w->last_only || !w->logits || w->rows!=1)))
        return fail(e,LIE_INVALID,"Original serial MTP mode does not match prefill, absorb or chained draft");
    if(p->compute.mtp_drafted[0]>p->compute.mtp_positions[0])return fail(e,LIE_INVALID,"Original serial drafted rows exceed MTP position");
    uint32_t base=p->compute.mtp_positions[0]-(w->kind==LIE_QSER_MTP_ABSORB?p->compute.mtp_drafted[0]:0);
    if(base>p->options.resources.capacity || w->rows>p->options.resources.capacity-base ||
       (w->kind==LIE_QSER_MTP_DRAFT && p->compute.mtp_drafted[0]==UINT32_MAX) ||
       p->mtp_generation==UINT64_MAX || p->mtp_forwards==UINT64_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial MTP capacity or ticket space is exhausted");
    for(uint32_t i=0;i<w->rows;++i)if(w->tokens[i]<0 || (uint32_t)w->tokens[i]>=p->compute.c->vocab)
        return fail(e,LIE_INVALID,"Original serial MTP token is outside the main vocabulary");
    *accepted=0;lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return LIE_OK;
    lie_cuda_qwen_serial_resources *base_resources=p->resources;
    if(base_resources->active && base_resources->active!=p->resources)return LIE_OK;
    lie_status r=mtp_start(p,w,e);if(r!=LIE_OK)return poison(p,r);
    *out=(lie_cuda_qwen_serial_mtp_ticket){p,p->mtp_generation};*accepted=1;return LIE_OK;
}
static lie_status mtp_progress(lie_cuda_qwen_serial *p,uint32_t emit_diagnostic,uint32_t *ready,lie_error *e) {
    *ready=0;lie_qcol_batch *b=mtp_batch(p);
    if(p->mtp_phase==LIE_QSER_MTP_STAGE) {
        lie_qcol_mtp_window w={0,p->mtp_window.rows,p->mtp_tokens,p->mtp_window.streams};uint32_t staged=0;
        TRY(lie_qcol_mtp_stage(&p->compute,b,&w,1,&staged,e));if(!staged)return LIE_OK;
        p->mtp_phase=LIE_QSER_MTP_RUNNABLE;return LIE_OK;
    }
    if(p->mtp_phase!=LIE_QSER_MTP_RUNNABLE)return LIE_OK;
    if(p->graphs && !p->mtp_window.prefill && p->mtp_window.last_only && p->mtp_window.logits && b->rows<=p->graphs->layout.max_rows) {
        uint32_t done=0;TRY(lie_qser_graph_step(p,1,&done,e));if(!done)return LIE_OK;
    } else TRY(lie_qcol_mtp_compute(&p->compute,b,p->mtp_window.last_only,p->mtp_window.logits,e));
    if(p->mtp_window.kind!=LIE_QSER_MTP_FORWARD) {
        uint32_t next=p->mtp_base+p->mtp_window.rows;
        TRY(lie_qcol_fill(p->compute.view.states[0].mtp_pos,next,4,p->compute.stream,e));p->compute.mtp_positions[0]=next;
        if(p->mtp_window.kind==LIE_QSER_MTP_DRAFT)++p->compute.mtp_drafted[0];
    }
    if(emit_diagnostic && p->mtp_window.logits) {
        lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial MTP output requires the idle draft sampler frontier");
        p->mtp_frontier_generation=cs.generation;p->mtp_frontier_completed=cs.completed;
        TRY(cuda_result(cudaMemcpyAsync(p->compute.pinned.data,guard(p).data,4,cudaMemcpyDeviceToHost,p->compute.stream),e));
        p->mtp_diagnostic_queued=1;
    }
    p->mtp_phase=LIE_QSER_MTP_OUTPUT;*ready=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_mtp_step(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));if(p->warm_active)return fail(e,LIE_INVALID,"Original serial graph warmup owns MTP progress");
    uint32_t ready=0;lie_status r=mtp_progress(p,1,&ready,e);return r==LIE_OK?r:poison(p,r);
}
lie_status lie_qser_mtp_step_unused(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));
    if(p->warm_active || p->mtp_window.kind!=LIE_QSER_MTP_ABSORB || p->mtp_window.prefill || !p->mtp_window.last_only ||
       !p->mtp_window.logits || p->mtp_output_borrowed || p->mtp_diagnostic_queued || p->mtp_phase==LIE_QSER_MTP_IDLE)
        return fail(e,LIE_INVALID,"Only original unused absorb may suppress its sampling diagnostic");
    uint32_t ready=0;lie_status r=mtp_progress(p,0,&ready,e);return r==LIE_OK?r:poison(p,r);
}
lie_status lie_qser_mtp_discard_ordered(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_mtp_ticket t,lie_error *e) {
    TRY(owner(p,0,e));TRY(mtp_ticket(p,t,e));
    if(p->warm_active || p->mtp_phase!=LIE_QSER_MTP_OUTPUT || p->mtp_window.kind!=LIE_QSER_MTP_ABSORB || p->mtp_window.prefill ||
       !p->mtp_window.last_only || !p->mtp_window.logits || p->mtp_output_borrowed || p->mtp_diagnostic_queued)
        return fail(e,LIE_INVALID,"Original unused absorb retains a consumer or sampling diagnostic");
    /* Source and actual allocations remain owned by the concrete draft/model
     * until a later existing frontier or checked cold drain. No HOST fence. */
    mtp_clear(p);return LIE_OK;
}
lie_status lie_cuda_qwen_serial_mtp_output_get(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_mtp_ticket t,lie_cuda_qwen_serial_mtp_output *out,lie_error *e) {
    TRY(owner(p,0,e));TRY(mtp_ticket(p,t,e));
    if(p->warm_active || p->mtp_phase!=LIE_QSER_MTP_OUTPUT || p->mtp_output_borrowed || !destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_mtp_output)))
        return fail(e,LIE_INVALID,"Original serial queued MTP output is absent, borrowed or aliases the owner");
    lie_qcol_batch *b=mtp_batch(p);const lie_cuda_qwen_draft_weights *d=lie_cuda_qwen_weights_draft(p->compute.weights);
    uint32_t columns=p->mtp_window.last_only && d?d->head.layout.rows:p->compute.c->vocab;
    uint32_t rows=p->mtp_window.logits?(p->mtp_window.last_only?1:p->mtp_window.rows):0;
    lie_cuda_span logits=rows?lie_qcol_slice(b->b.tensors[LIE_QWB_LOGITS],0,(uint64_t)rows*columns*2):(lie_cuda_span){0};
    lie_cuda_span streams=lie_qcol_slice(b->b.tensors[LIE_QWB_STREAMS],0,(uint64_t)p->mtp_window.rows*p->compute.c->hidden*p->compute.c->hc_streams*2);
    if((rows && !logits.data) || !streams.data)return poison(p,fail(e,LIE_BACKEND_FAILED,"Original serial MTP output differs from its admitted buffers"));
    *out=(lie_cuda_qwen_serial_mtp_output){.rows=p->mtp_window.rows,.logit_rows=rows,.vocabulary=columns,.position=p->mtp_base,
        .prefill=p->mtp_window.prefill,.last_only=p->mtp_window.last_only,.logits=logits,.streams=streams,.guard=guard(p),.stream=p->compute.stream};
    p->mtp_output_borrowed=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_mtp_output_retire(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_mtp_ticket t,
    lie_cuda_completion_ticket point,uint32_t *ready,lie_error *e) {
    TRY(owner(p,0,e));TRY(mtp_ticket(p,t,e));
    if(p->warm_active || p->mtp_phase!=LIE_QSER_MTP_OUTPUT || !p->mtp_output_borrowed || !p->mtp_diagnostic_queued ||
       !destination(p,ready,sizeof(*ready),_Alignof(uint32_t)))return fail(e,LIE_INVALID,"Original serial MTP output lacks its sampling consumer frontier");
    *ready=0;uint32_t done=0;lie_status r=completed(p,point,p->mtp_frontier_generation,p->mtp_frontier_completed,&done,e);
    if(r!=LIE_OK)return r==LIE_INVALID?r:poison(p,r);
    if(!done)return LIE_OK;
    uint32_t status;memcpy(&status,p->compute.pinned.data,4);
    if(status)return poison(p,fail(e,LIE_BACKEND_FAILED,"Original serial MTP numerical guard rejected the queued forward"));
    mtp_clear(p);*ready=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_mtp_output_retire_ordered(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_mtp_ticket t,lie_error *e) {
    TRY(owner(p,0,e));TRY(mtp_ticket(p,t,e));
    if(p->warm_active || p->mtp_phase!=LIE_QSER_MTP_OUTPUT || !p->mtp_output_borrowed || p->mtp_window.logits || p->mtp_diagnostic_queued)
        return fail(e,LIE_INVALID,"Only an original no-logits MTP output retires by same-queue ordering");
    mtp_clear(p);return LIE_OK;
}
lie_status lie_cuda_qwen_serial_mtp_snapshot(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_mtp_status *out,lie_error *e) {
    TRY(owner(p,1,e));if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_mtp_status)))return fail(e,LIE_INVALID,"Invalid original serial MTP status destination");
    *out=(lie_cuda_qwen_serial_mtp_status){.phase=p->mtp_phase,.position=p->compute.mtp_positions[0],.drafted=p->compute.mtp_drafted[0],
        .rows=p->mtp_window.rows,.output_borrowed=p->mtp_output_borrowed,.poll_required=p->mtp_phase==LIE_QSER_MTP_STAGE,
        .failed=p->phase==LIE_QSER_FAILED,.generation=p->mtp_generation,.forwards=p->mtp_forwards};return LIE_OK;
}
lie_status lie_cuda_qwen_serial_output_retire_cloned(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_ticket t,lie_error *e) {
    TRY(owner(p,0,e));TRY(ticket(p,t,e));
    if(p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->phase!=LIE_QSER_OUTPUT || !p->output_borrowed || !p->role)
        return fail(e,LIE_INVALID,"Only a cloned original prefill output retires before its later sampler frontier");
    p->output_borrowed=0;p->phase=LIE_QSER_ACCEPTABLE;return LIE_OK;
}
static void warm_main_clear(lie_cuda_qwen_serial *p) {
    lie_cuda_qwen_collective *c=&p->compute;
    for(unsigned i=0;i<2;++i) {
        c->batch[i].rows=c->batch[i].count=c->batch[i].ends_count=c->batch[i].pending_active=c->batch[i].staged=0;
        c->batch[i].pending=(lie_cuda_hc_writeback_args){0};
    }
    memset(p->resources->chain_rows,0,sizeof(p->resources->chain_rows));
    c->serial_tokens=NULL;c->serial_finished=c->serial_committed=0;
    p->phase=LIE_QSER_IDLE;p->rows=p->diagnostic_queued=p->output_borrowed=0;
}
static void warm_restore_cur(lie_cuda_qwen_serial *p) {
    for(uint32_t i=0;i<p->resources->layout.state.state.linear_layers;++i)
        p->resources->state->states[0].cur[i]=p->warm_cur[i];
}
lie_status lie_cuda_qwen_serial_graph_warm_begin(lie_cuda_qwen_serial *p,uint32_t rows,lie_error *e) {
    TRY(owner(p,0,e));
    if(p->parent || !p->graphs)return fail(e,LIE_UNSUPPORTED,"Original graph warmup requires the primary's attached graph cache");
    if(!rows)rows=p->graphs->layout.max_rows;
    if(p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->output_borrowed || p->finish_queued || p->active_kept || p->phase!=LIE_QSER_IDLE ||
       p->graphs->phase!=LIE_QGRAPH_IDLE || !rows || rows>p->graphs->layout.max_rows ||
       p->compute.positions[0]>p->options.resources.capacity || rows>p->options.resources.capacity-p->compute.positions[0] ||
       p->compute.mtp_positions[0]>p->options.resources.capacity ||
       (p->graphs->layout.has_mtp && rows>p->options.resources.capacity-p->compute.mtp_positions[0]) ||
       (p->graphs->layout.has_mtp && (rows>UINT64_MAX-p->mtp_generation || rows>UINT64_MAX-p->mtp_forwards)))
        return fail(e,LIE_INVALID,"Original graph warmup retains consumers or exceeds its admitted window/State");
    if(p->graphs->layout.has_mtp && (!p->mtp_tokens || !lie_cuda_qwen_weights_mtp(p->compute.weights)))
        return fail(e,LIE_INVALID,"Original graph warmup requires resident MTP weights before all-window warming");
    lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original graph warmup requires the idle shared completion");
    lie_cuda_qwen_serial_resources *base=p->resources;
    if(base->active && base->active!=p->resources)return fail(e,LIE_INVALID,"Another original twin owns graph-warm scratch");
    lie_status r=borrow(p,e);if(r!=LIE_OK)return poison(p,r);
    p->warm_active=1;p->warm_rows=rows;p->warm_next=1;p->warm_parity=p->warm_issued=p->warm_frontier_owned=0;
    p->warm_phase=LIE_QSWARM_MAIN;p->warm_before=p->graphs->captures;p->warm_captures=0;
    for(uint32_t i=0;i<p->resources->layout.state.state.linear_layers;++i)
        p->warm_cur[i]=p->resources->state->states[0].cur[i];
    return LIE_OK;
}
static lie_status warm_main_start(lie_cuda_qwen_serial *p,uint32_t *ready,lie_error *e) {
    *ready=0;uint32_t room=0;TRY(lie_qwen_ple_pipeline_admit(p->compute.pipeline,0,&room,e));if(!room)return LIE_OK;
    warm_main_clear(p);
    for(uint32_t i=0;i<p->resources->layout.state.state.linear_layers;++i)p->resources->state->states[0].cur[i]=p->warm_parity;
    memset(p->tokens,0,(size_t)p->warm_next*4);
    TRY(lie_qcol_serial_begin(&p->compute,0,p->tokens,p->warm_next,1,e));
    p->role=0;p->rows=p->warm_next;p->logits=1;p->ids_staged=0;p->phase=LIE_QSER_STAGE;p->drained=0;
    p->warm_issued=1;*ready=1;return LIE_OK;
}
static lie_status warm_main_progress(lie_cuda_qwen_serial *p,uint32_t *ready,lie_error *e) {
    *ready=0;
    if(!p->warm_issued) {uint32_t begun=0;return warm_main_start(p,&begun,e);}
    if(p->phase==LIE_QSER_STAGE) {
        uint32_t staged=0;TRY(stage_ids(p,&staged,e));if(!staged || p->phase==LIE_QSER_PLE)return LIE_OK;
        return stage_ple(p,&staged,e);
    }
    if(p->phase==LIE_QSER_PLE) {uint32_t staged=0;return stage_ple(p,&staged,e);}
    if(p->phase!=LIE_QSER_RUNNABLE)return fail(e,LIE_INVALID,"Original graph warmup main window has an invalid phase");
    return lie_qser_graph_step(p,0,ready,e);
}
static lie_status warm_progress(lie_cuda_qwen_serial *p,lie_error *e) {
    if(p->warm_phase==LIE_QSWARM_MAIN) {
        uint32_t ready=0;TRY(warm_main_progress(p,&ready,e));if(!ready)return LIE_OK;
        warm_main_clear(p);p->warm_issued=0;
        if(++p->warm_next<=p->warm_rows)return LIE_OK;
        if(!p->warm_parity) {p->warm_parity=1;p->warm_next=1;return LIE_OK;}
        /* Original Graphs.warm restores cur BEFORE all MTP windows. Numerical
         * State remains dirty; subsequent original prompt warm/reset is required. */
        warm_restore_cur(p);p->warm_next=1;
        p->warm_phase=p->graphs->layout.has_mtp?LIE_QSWARM_MTP:LIE_QSWARM_FINAL;return LIE_OK;
    }
    if(p->warm_phase==LIE_QSWARM_MTP) {
        if(!p->warm_issued) {
            memset(p->mtp_tokens,0,(size_t)p->warm_next*4);
            lie_cuda_qwen_serial_mtp_window w={.abi_version=1,.struct_bytes=sizeof(w),.last_only=1,.logits=1,
                .rows=p->warm_next,.kind=LIE_QSER_MTP_FORWARD,.tokens=p->mtp_tokens,
                .streams=lie_qcol_slice(p->compute.batch[0].b.tensors[LIE_QWB_STREAMS],0,
                    (uint64_t)p->warm_next*p->compute.c->hidden*p->compute.c->hc_streams*2)};
            if(!w.streams.data)return fail(e,LIE_BACKEND_FAILED,"Original MTP graph warmup lacks the main's last full-window streams");
            TRY(mtp_start(p,&w,e));p->warm_issued=1;return LIE_OK;
        }
        uint32_t ready=0;TRY(mtp_progress(p,0,&ready,e));if(!ready)return LIE_OK;
        mtp_clear(p);p->warm_issued=0;if(++p->warm_next>p->warm_rows)p->warm_phase=LIE_QSWARM_FINAL;return LIE_OK;
    }
    if(p->warm_phase==LIE_QSWARM_FINAL) {
        lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original graph warmup final boundary retains another completion owner");
        TRY(cuda_result(cudaMemcpyAsync(p->compute.pinned.data,guard(p).data,4,cudaMemcpyDeviceToHost,p->compute.stream),e));
        p->warm_frontier_owned=1;TRY(lie_cuda_completion_arm(p->compute.completion,&p->warm_frontier,e));
        p->warm_phase=LIE_QSWARM_WAITING;return LIE_OK;
    }
    if(p->warm_phase!=LIE_QSWARM_WAITING)return fail(e,LIE_INVALID,"Original graph warmup progression has an invalid phase");
    uint32_t ready=0;TRY(lie_cuda_completion_observe(p->compute.completion,p->warm_frontier,&ready,e));if(!ready)return LIE_OK;
    TRY(lie_cuda_completion_retire(p->compute.completion,p->warm_frontier,e));p->warm_frontier_owned=0;
    uint32_t status;memcpy(&status,p->compute.pinned.data,4);
    if(status)return fail(e,LIE_BACKEND_FAILED,"Original serial graph warmup numerical guard rejected queued compute");
    TRY(lie_cuda_graph_context_synchronize(p->graphs->runtime,e));
    p->warm_captures=p->graphs->captures-p->warm_before;TRY(resource_retire(p,e));
    p->warm_phase=LIE_QSWARM_DONE;p->warm_active=0;p->phase=LIE_QSER_IDLE;p->drained=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_graph_warm_step(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(owner(p,0,e));
    if(!p->warm_active)return p->warm_phase==LIE_QSWARM_DONE?LIE_OK:fail(e,LIE_INVALID,"Original graph warmup has not begun");
    lie_status r=warm_progress(p,e);return r==LIE_OK?r:poison(p,r);
}
lie_status lie_cuda_qwen_serial_graph_warm_snapshot(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_warm_status *out,lie_error *e) {
    TRY(owner(p,1,e));if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_warm_status)))return fail(e,LIE_INVALID,"Invalid original graph warmup status destination");
    *out=(lie_cuda_qwen_serial_warm_status){.phase=p->warm_phase,.rows=p->warm_rows,.next_rows=p->warm_next,.parity=p->warm_parity,
        .poll_required=p->warm_active && ((p->warm_phase==LIE_QSWARM_MAIN && p->phase==LIE_QSER_STAGE) ||
            (p->warm_phase==LIE_QSWARM_MTP && p->mtp_phase==LIE_QSER_MTP_STAGE)),
        .captures=p->warm_active && p->graphs?p->graphs->captures-p->warm_before:p->warm_captures};return LIE_OK;
}
static lie_status warm_abort(lie_cuda_qwen_serial *p,lie_error *e) {
    if(!p->warm_frontier_owned)return LIE_OK;
    lie_cuda_completion_state cs;TRY(completion_state(p,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_FAILED) {
        if(p->warm_frontier.owner!=p->compute.completion || p->warm_frontier.generation!=cs.generation)
            return fail(e,LIE_INVALID,"Original graph-warm teardown refuses a different completion owner");
        if(cs.phase!=LIE_CUDA_COMPLETION_IDLE) {
            uint32_t ready=0;TRY(lie_cuda_completion_observe(p->compute.completion,p->warm_frontier,&ready,e));
            if(!ready)return fail(e,LIE_INVALID,"Original graph-warm teardown retains a live final completion");
            TRY(lie_cuda_completion_retire(p->compute.completion,p->warm_frontier,e));
        }
    }
    p->warm_frontier_owned=0;return LIE_OK;
}
