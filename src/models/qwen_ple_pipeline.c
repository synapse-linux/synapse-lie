/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ple_pipeline.h"
#include "lie/qwen_ple_host.h"
#include "lie/qwen_modelopt_text_weights.h"
#include "lie/row_read.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { void *raw,*scratch;size_t bytes;lie_affine4_gather_stats stats; } rows;
typedef struct {
    const lie_qwen_ple_weights *weights;lie_qwen_ple_host *host;lie_qwen_ple_ssd *ssd;lie_io *future;lie_read_ahead *ahead;lie_io_pool *gather;uint32_t gather_owned;
    uint32_t heads;lie_qwen_ple_storage storage;size_t raw_bytes,scratch_bytes;rows buffers[256];
    size_t host_bytes;
    struct lie_qwen_ple_pipeline *owner;
    lie_table_pages_io *pages;lie_table_page_range *page_ranges;uint32_t page_count,page_mapped,page_started,page_complete;
    lie_status page_status;lie_error page_error;lie_table_page_locks page_locks;
} table;
struct lie_qwen_ple_pipeline {
    pthread_t owner;const lie_qwen_model_weights *model;
    const lie_qwen_modelopt_text_weights *modelopt;
    lie_io *direct;lie_wake *wake;
    lie_qwen_ple_pipeline_options options;lie_qwen_ple_pipeline_sizes sizes;
    lie_io_pool *ssd_gather;
    /* TensorFold's native singleton serializes whole-table read batches. */
    pthread_mutex_t ssd_gather_mutex;uint32_t ssd_gather_mutex_initialized;
    uint32_t count,borrowers,stopping,deferred;lie_qwen_ple_storage storage;
    atomic_uint_fast64_t source_bytes,staged_bytes;
    lie_qwen_ple_startup_state startup;
    table tables[LIE_QWEN_MLX_PLE_LAYERS];
};
typedef struct {
    lie_qwen_ple_pipeline_sizes sizes;
    size_t raw_bytes[LIE_QWEN_MLX_PLE_LAYERS],scratch_bytes[LIE_QWEN_MLX_PLE_LAYERS];
    size_t raw_offset[LIE_QWEN_MLX_PLE_LAYERS],scratch_offset[LIE_QWEN_MLX_PLE_LAYERS],key_bytes[LIE_QWEN_MLX_PLE_LAYERS];
    uint32_t heads[LIE_QWEN_MLX_PLE_LAYERS],jobs[LIE_QWEN_MLX_PLE_LAYERS];
    size_t pool_bytes[LIE_QWEN_MLX_PLE_LAYERS],host_bytes[LIE_QWEN_MLX_PLE_LAYERS],ssd_pool_bytes;
    uint32_t ssd_jobs,ssd_tables,mapped_gather_tables;
    uint64_t mapped_virtual_bytes;
} pipeline_layout;
static lie_status fail(lie_error *e,lie_status r,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r; }
static lie_status owner(lie_qwen_ple_pipeline *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing PLE pipeline");
    return pthread_equal(p->owner,pthread_self())?LIE_OK:fail(e,LIE_WRONG_OWNER,"PLE pipeline belongs to another thread");
}
static int reserve(uint64_t *total,uint64_t bytes,size_t *offset) {
    if(*total>SIZE_MAX-15)return 0;
    uint64_t at=(*total+15)&~UINT64_C(15);
    if(bytes>SIZE_MAX-at)return 0;
    if(offset)*offset=(size_t)at;
    *total=at+bytes;return 1;
}
static uint64_t saturated(uint64_t a,uint64_t b) { return UINT64_MAX-a<b?UINT64_MAX:a+b; }
static void account(atomic_uint_fast64_t *value,uint64_t bytes) {
    uint_fast64_t old=atomic_load_explicit(value,memory_order_relaxed);
    while(!atomic_compare_exchange_weak_explicit(value,&old,saturated(old,bytes),memory_order_relaxed,memory_order_relaxed)) {}
}
static lie_qwen_ple_storage table_storage(const lie_qwen_ple_weights *w,lie_qwen_ple_storage requested) {
    /* Original open_table applies SSD/read-ahead only to MLX affine rows. */
    return lie_qwen_ple_weights_table_bits(w)==16?LIE_QWEN_PLE_MAPPED:requested;
}
static const lie_qwen_ple_weights *table_at(const lie_qwen_model_weights *model,
    const lie_qwen_ple_weights *const *tables,uint32_t ordinal) {
    return model?lie_qwen_model_weights_ple(model,ordinal):tables[ordinal];
}
static lie_status modelopt_set(const lie_qwen_modelopt_text_weights *model,
    const lie_qwen_ple_weights *const *tables,uint32_t *count,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_modelopt_text_weights_config(model);
    if(!c || !tables || !count || !c->ple_count ||
       c->ple_count>LIE_QWEN_MLX_PLE_LAYERS)
        return fail(e,LIE_INVALID,"Invalid ModelOpt table set");
    for(uint32_t i=0;i<c->ple_count;++i) {
        const lie_qwen_modelopt_ple_view *view=lie_qwen_modelopt_text_weights_ple(model,i);
        lie_qwen_ple_weight_layout shape;
        if(!view || !tables[i] || lie_qwen_ple_weights_ngram(tables[i])!=view->ngram ||
           lie_qwen_ple_weights_table_kind(tables[i])!=(lie_qwen_ple_table_kind)view->kind ||
           lie_qwen_ple_weights_layout(tables[i],&shape,e)!=LIE_OK ||
           shape.table_rows!=view->rows)
            return fail(e,LIE_INVALID,"ModelOpt mapped table differs from catalogue");
    }
    *count=c->ple_count;return LIE_OK;
}
static lie_status layout(const lie_qwen_model_weights *model,
    const lie_qwen_ple_weights *const *tables,uint32_t table_count,
    const lie_qwen_ple_pipeline_options *o,uint32_t deferred,
    lie_qwen_ple_storage storage,pipeline_layout *p,lie_error *e) {
    const lie_qwen_mlx_config *c=model?lie_qwen_model_weights_config(model):NULL;
    uint32_t count=c?c->ple_count:table_count;
    if((model && tables) || (!model && !tables) || (!count && !model) || count>LIE_QWEN_MLX_PLE_LAYERS ||
       !o || !o->max_rows || o->max_rows>65535 || o->slots<4 || o->slots>256 || !o->gather_workers || o->gather_workers>64 ||
       deferred>1 || (storage!=LIE_QWEN_PLE_MAPPED && storage!=LIE_QWEN_PLE_SSD))
        return fail(e,LIE_INVALID,"Invalid PLE pipeline plan");
    *p=(pipeline_layout){0};uint64_t heap=sizeof(lie_qwen_ple_pipeline),keys=0,queues=0;
    lie_io_options io={o->slots,lie_read_ahead_argument_bytes(),SIZE_MAX,1};size_t queue_bytes;
    if(lie_io_storage(&io,&queue_bytes)!=LIE_IO_OK)return fail(e,LIE_INVALID,"Invalid PLE future queue plan");
    lie_io_pool_options pool={o->gather_workers,SIZE_MAX};
    lie_status r=LIE_OK;
    for(uint32_t i=0;i<count;++i) {
        const lie_qwen_ple_weights *w=table_at(model,tables,i);lie_qwen_ngram_info n;
        if(!w || !lie_qwen_ple_weights_ngram(w))return fail(e,LIE_INVALID,"Missing PLE table binding");
        lie_qwen_ple_storage selected=table_storage(w,storage);
        if(selected==LIE_QWEN_PLE_SSD && o->gather_workers!=LIE_ROW_READ_WORKERS &&
           o->gather_workers!=LIE_ROW_READ_FALLBACK_WORKERS)
            return fail(e,LIE_INVALID,"SSD PLE requires the 64-worker native or 16-worker fallback profile");
        r=lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(w),&n,e);if(r!=LIE_OK)return r;
        uint64_t count=(uint64_t)o->max_rows*n.heads;if(count>UINT32_MAX || count>SIZE_MAX/8)return fail(e,LIE_INVALID,"PLE pipeline row count overflows");
        lie_qwen_ple_host_sizes host;r=selected==LIE_QWEN_PLE_SSD?lie_qwen_ple_ssd_plan(w,(uint32_t)count,&host,e):deferred?lie_qwen_ple_host_plan_native(w,(uint32_t)count,o->gather_workers,&host,e):
            lie_qwen_ple_host_plan(w,(uint32_t)count,o->gather_workers,&host,e);if(r!=LIE_OK)return r;
        lie_affine4_layout raw=host.raw;p->scratch_bytes[i]=host.scratch_bytes;p->host_bytes[i]=host.own_host_bytes;p->jobs[i]=host.jobs_capacity;
        p->mapped_virtual_bytes=saturated(p->mapped_virtual_bytes,host.mapped_virtual_bytes);
        if(selected==LIE_QWEN_PLE_SSD) {
            ++p->ssd_tables;
            if(p->jobs[i]>p->ssd_jobs)p->ssd_jobs=p->jobs[i];
        } else {
            ++p->mapped_gather_tables;
            r=lie_io_pool_plan_sized(&pool,p->jobs[i],&p->pool_bytes[i],e);if(r!=LIE_OK)return r;
            keys=saturated(keys,p->pool_bytes[i]);
        }
        if(raw.bytes>SIZE_MAX-15 || p->scratch_bytes[i]>SIZE_MAX-15)return fail(e,LIE_INVALID,"PLE pipeline buffer size overflows");
        p->heads[i]=n.heads;p->key_bytes[i]=(size_t)count*8;p->raw_bytes[i]=(raw.bytes+15)&~(size_t)15;p->scratch_bytes[i]=(p->scratch_bytes[i]+15)&~(size_t)15;
        if(p->raw_bytes[i]>SIZE_MAX/o->slots || p->scratch_bytes[i]>SIZE_MAX/o->slots ||
           !reserve(&heap,p->raw_bytes[i]*o->slots,&p->raw_offset[i]) || !reserve(&heap,p->scratch_bytes[i]*o->slots,&p->scratch_offset[i]))
            return fail(e,LIE_INVALID,"PLE pipeline storage overflows");
        lie_read_ahead_options ahead={2,o->slots,p->key_bytes[i],SIZE_MAX};size_t bytes;r=lie_read_ahead_plan(&ahead,&bytes,e);if(r!=LIE_OK)return r;
        keys=saturated(keys,bytes);keys=saturated(keys,p->host_bytes[i]);queues=saturated(queues,queue_bytes);
    }
    if(p->ssd_tables) {
        r=lie_io_pool_plan_sized(&pool,p->ssd_jobs,&p->ssd_pool_bytes,e);if(r!=LIE_OK)return r;
        keys=saturated(keys,p->ssd_pool_bytes);
    }
    uint32_t helper_workers=o->gather_workers-1;
    uint32_t workers=count+p->mapped_gather_tables*helper_workers+(p->ssd_tables?helper_workers:0);
    uint64_t stacks=(uint64_t)workers*LIE_IO_WORKER_STACK_BYTES;
    uint64_t own=saturated(heap,keys),total=saturated(saturated(own,queues),stacks);
    if(own>=SIZE_MAX || queues>=SIZE_MAX || total>=SIZE_MAX)return fail(e,LIE_INVALID,"PLE pipeline total overflows");
    p->sizes=(lie_qwen_ple_pipeline_sizes){own,queues,stacks,total,count,workers};return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_plan(const lie_qwen_model_weights *m,const lie_qwen_ple_pipeline_options *o,lie_qwen_ple_pipeline_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing PLE pipeline size output");
    pipeline_layout p;lie_status r=layout(m,NULL,0,o,0,LIE_QWEN_PLE_MAPPED,&p,e);if(r==LIE_OK)*out=p.sizes;return r;
}
lie_status lie_qwen_ple_pipeline_plan_deferred(const lie_qwen_model_weights *m,const lie_qwen_ple_pipeline_options *o,lie_qwen_ple_pipeline_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing deferred PLE pipeline size output");
    pipeline_layout p;lie_status r=layout(m,NULL,0,o,1,LIE_QWEN_PLE_MAPPED,&p,e);if(r==LIE_OK)*out=p.sizes;return r;
}
lie_status lie_qwen_ple_pipeline_plan_storage(const lie_qwen_model_weights *m,const lie_qwen_ple_pipeline_options *o,lie_qwen_ple_storage storage,uint32_t deferred,lie_qwen_ple_pipeline_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing storage-selected PLE plan");
    pipeline_layout p;lie_status r=layout(m,NULL,0,o,deferred,storage,&p,e);if(r==LIE_OK)*out=p.sizes;return r;
}
lie_status lie_qwen_ple_pipeline_plan_modelopt_storage(const lie_qwen_modelopt_text_weights *m,
    const lie_qwen_ple_weights *const *tables,const lie_qwen_ple_pipeline_options *o,
    lie_qwen_ple_storage storage,lie_qwen_ple_pipeline_sizes *out,lie_error *e) {
    uint32_t count;lie_status r=modelopt_set(m,tables,&count,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt table pipeline plan output");
    pipeline_layout p;r=layout(NULL,tables,count,o,1,storage,&p,e);
    if(r==LIE_OK)*out=p.sizes;
    return r;
}
lie_status lie_qwen_ple_pipeline_plan_modelopt(const lie_qwen_modelopt_text_weights *m,
    const lie_qwen_ple_weights *const *tables,const lie_qwen_ple_pipeline_options *o,
    lie_qwen_ple_pipeline_sizes *out,lie_error *e) {
    return lie_qwen_ple_pipeline_plan_modelopt_storage(m,tables,o,LIE_QWEN_PLE_MAPPED,out,e);
}
static lie_status read_rows(const lie_io_task *task,const void *key,size_t bytes,uint32_t slot,void *context,lie_error *e) {
    table *t=context;
    if(bytes%8 || !bytes || bytes/8>UINT32_MAX || slot>=t->owner->options.slots || bytes/8%t->heads)return fail(e,LIE_INVALID,"Invalid PLE future byte key");
    if(lie_io_task_cancelled(task))return LIE_CANCELLED;
    rows *b=&t->buffers[slot];b->stats=(lie_affine4_gather_stats){0};b->bytes=0;lie_qwen_ple_host_sizes shape;
    uint32_t ssd=t->storage==LIE_QWEN_PLE_SSD;
    lie_status r=ssd?lie_qwen_ple_ssd_gather_layout(t->ssd,(uint32_t)(bytes/8),&shape,e):lie_qwen_ple_host_gather_layout(t->host,(uint32_t)(bytes/8),&shape,e);if(r!=LIE_OK)return r;
    if(shape.raw.bytes>t->raw_bytes || shape.scratch_bytes>t->scratch_bytes)return fail(e,LIE_INVALID,"PLE future exceeds planned buffers");
    const lie_io_batch *shared=ssd || (t->owner->options.gather_workers>1 && bytes/8>=1024)?lie_io_pool_batch(t->gather):NULL;
    if(ssd && pthread_mutex_lock(&t->owner->ssd_gather_mutex))return fail(e,LIE_BACKEND_FAILED,"Cannot enter shared SSD gather batch");
    r=ssd?lie_qwen_ple_ssd_gather(t->ssd,key,(uint32_t)(bytes/8),b->raw,t->raw_bytes,b->scratch,t->scratch_bytes,&b->stats,shared,e):
        lie_qwen_ple_host_gather(t->host,key,(uint32_t)(bytes/8),b->raw,t->raw_bytes,b->scratch,t->scratch_bytes,&b->stats,shared,e);
    if(ssd && pthread_mutex_unlock(&t->owner->ssd_gather_mutex))return fail(e,LIE_BACKEND_FAILED,"Cannot leave shared SSD gather batch");
    if(r==LIE_OK) { b->bytes=shape.raw.bytes;account(&t->owner->source_bytes,b->stats.source_bytes);account(&t->owner->staged_bytes,b->stats.staged_bytes); }
    return r;
}
static lie_status create(const lie_qwen_model_weights *m,
    const lie_qwen_modelopt_text_weights *modelopt,
    const lie_qwen_ple_weights *const *tables,uint32_t table_count,
    lie_io *direct,lie_wake *wake,const lie_qwen_ple_pipeline_options *o,
    uint32_t deferred,lie_qwen_ple_storage storage,lie_qwen_ple_pipeline **out,lie_error *e) {
    if(!out || *out || !direct || !wake)return fail(e,LIE_INVALID,"Invalid PLE pipeline destination");
    if(!lie_io_is_owner(direct))return fail(e,LIE_WRONG_OWNER,"PLE direct I/O belongs to another thread");
    if(lie_io_notice(direct)!=wake)return fail(e,LIE_INVALID,"PLE direct queue has a different reactor notice");
    pipeline_layout l;lie_status r=layout(m,tables,table_count,o,deferred,storage,&l,e);if(r!=LIE_OK)return r;
    if(l.sizes.total_bytes>o->host_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"PLE pipeline exceeds host memory budget");
    lie_io_state io;if(lie_io_snapshot(direct,&io)!=LIE_IO_OK || io.stopping || io.capacity<l.sizes.tables || io.argument_bytes<lie_read_ahead_argument_bytes())return fail(e,LIE_INVALID,"PLE pipeline requires compatible direct I/O");
    uint64_t core_bytes=0;
    for(uint32_t i=0;i<l.sizes.tables;++i) {
        lie_read_ahead_options a={2,o->slots,l.key_bytes[i],SIZE_MAX};size_t n;r=lie_read_ahead_plan(&a,&n,e);if(r!=LIE_OK)return r;core_bytes+=n;
        core_bytes+=l.pool_bytes[i]+l.host_bytes[i];
    }
    core_bytes+=l.ssd_pool_bytes;
    lie_qwen_ple_pipeline *p=calloc(1,(size_t)(l.sizes.own_host_bytes-core_bytes));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate PLE pipeline buffers");
    p->owner=pthread_self();p->model=m;p->modelopt=modelopt;p->direct=direct;p->wake=wake;p->options=*o;p->sizes=l.sizes;p->count=l.sizes.tables;p->deferred=deferred;p->storage=storage;
    atomic_init(&p->source_bytes,0);atomic_init(&p->staged_bytes,0);*out=p;
    if(l.ssd_tables) {
        if(pthread_mutex_init(&p->ssd_gather_mutex,NULL))return fail(e,LIE_BACKEND_FAILED,"Cannot initialize shared SSD gather mutex");
        p->ssd_gather_mutex_initialized=1;
        lie_io_pool_options pool={o->gather_workers,l.ssd_pool_bytes};
        r=lie_io_pool_create_sized(&pool,l.ssd_jobs,wake,&p->ssd_gather,e);if(r!=LIE_OK)return r;
    }
    for(uint32_t i=0;i<p->count;++i) {
        table *t=&p->tables[i];t->owner=p;t->weights=table_at(m,tables,i);t->heads=l.heads[i];t->raw_bytes=l.raw_bytes[i];t->scratch_bytes=l.scratch_bytes[i];
        t->storage=table_storage(t->weights,storage);
        for(uint32_t j=0;j<o->slots;++j)t->buffers[j]=(rows){.raw=(char*)p+l.raw_offset[i]+j*t->raw_bytes,.scratch=(char*)p+l.scratch_offset[i]+j*t->scratch_bytes};
        t->host_bytes=l.host_bytes[i];
        if(!deferred) {r=t->storage==LIE_QWEN_PLE_SSD?lie_qwen_ple_ssd_create(t->weights,t->host_bytes,&t->ssd,e):lie_qwen_ple_host_create(t->weights,o->gather_workers,t->host_bytes,&t->host,e);if(r!=LIE_OK)return r;}
        if(t->storage==LIE_QWEN_PLE_SSD)t->gather=p->ssd_gather;
        else {
            lie_io_pool_options pool={o->gather_workers,l.pool_bytes[i]};r=lie_io_pool_create_sized(&pool,l.jobs[i],wake,&t->gather,e);if(r!=LIE_OK)return r;
            t->gather_owned=1;
        }
        lie_io_options queue={o->slots,lie_read_ahead_argument_bytes(),SIZE_MAX,1};
        if(lie_io_create_notified(&queue,wake,&t->future)!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot create PLE future I/O queue");
        lie_read_ahead_options a={2,o->slots,l.key_bytes[i],SIZE_MAX};r=lie_read_ahead_create_split(t->future,direct,&a,read_rows,t,&t->ahead,e);if(r!=LIE_OK)return r;
    }
    return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_create(const lie_qwen_model_weights *m,lie_io *direct,lie_wake *wake,
    const lie_qwen_ple_pipeline_options *o,lie_qwen_ple_pipeline **out,lie_error *e) {
    return create(m,NULL,NULL,0,direct,wake,o,0,LIE_QWEN_PLE_MAPPED,out,e);
}
lie_status lie_qwen_ple_pipeline_create_deferred(const lie_qwen_model_weights *m,lie_io *direct,lie_wake *wake,
    const lie_qwen_ple_pipeline_options *o,lie_qwen_ple_pipeline **out,lie_error *e) {
    return create(m,NULL,NULL,0,direct,wake,o,1,LIE_QWEN_PLE_MAPPED,out,e);
}
lie_status lie_qwen_ple_pipeline_create_modelopt_deferred_storage(const lie_qwen_modelopt_text_weights *m,
    const lie_qwen_ple_weights *const *tables,lie_io *direct,lie_wake *wake,
    const lie_qwen_ple_pipeline_options *o,lie_qwen_ple_storage storage,
    lie_qwen_ple_pipeline **out,lie_error *e) {
    uint32_t count;lie_status r=modelopt_set(m,tables,&count,e);if(r!=LIE_OK)return r;
    return create(NULL,m,tables,count,direct,wake,o,1,storage,out,e);
}
lie_status lie_qwen_ple_pipeline_create_modelopt_deferred(const lie_qwen_modelopt_text_weights *m,
    const lie_qwen_ple_weights *const *tables,lie_io *direct,lie_wake *wake,
    const lie_qwen_ple_pipeline_options *o,lie_qwen_ple_pipeline **out,lie_error *e) {
    return lie_qwen_ple_pipeline_create_modelopt_deferred_storage(m,tables,direct,wake,o,
        LIE_QWEN_PLE_MAPPED,out,e);
}
lie_qwen_ple_storage lie_qwen_ple_pipeline_storage(const lie_qwen_ple_pipeline *p) {
    if(p)for(uint32_t i=0;i<p->count;++i)if(p->tables[i].storage==LIE_QWEN_PLE_SSD)return LIE_QWEN_PLE_SSD;
    return LIE_QWEN_PLE_MAPPED;
}
lie_qwen_ple_storage lie_qwen_ple_pipeline_table_storage(const lie_qwen_ple_pipeline *p,uint32_t ordinal) {
    return p && ordinal<p->count?p->tables[ordinal].storage:LIE_QWEN_PLE_MAPPED;
}
const lie_qwen_ple_weights *lie_qwen_ple_pipeline_table_binding(const lie_qwen_ple_pipeline *p,uint32_t ordinal) {
    return p && ordinal<p->count?p->tables[ordinal].weights:NULL;
}
lie_status lie_qwen_ple_pipeline_create_storage(const lie_qwen_model_weights *m,lie_io *direct,lie_wake *wake,const lie_qwen_ple_pipeline_options *o,
    lie_qwen_ple_storage storage,uint32_t deferred,lie_qwen_ple_pipeline **out,lie_error *e) {return create(m,NULL,NULL,0,direct,wake,o,deferred,storage,out,e);}
lie_status lie_qwen_ple_pipeline_pin(lie_qwen_ple_pipeline *p,const lie_qwen_model_weights *m,lie_io *q,uint32_t max_rows,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(p->startup.enabled || p->deferred) {r=lie_qwen_ple_pipeline_startup_ready(p,e);if(r!=LIE_OK)return r;}
    if(!m || p->modelopt || p->stopping || p->model!=m || p->direct!=q || !max_rows || max_rows>p->options.max_rows || p->borrowers==UINT32_MAX)return fail(e,LIE_INVALID,"PLE pipeline cannot bind this session");
    for(uint32_t i=0;i<p->count;++i)if(!p->tables[i].ahead)return fail(e,LIE_INVALID,"PLE pipeline creation is incomplete");
    ++p->borrowers;return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_pin_modelopt(lie_qwen_ple_pipeline *p,
    const lie_qwen_modelopt_text_weights *m,lie_io *q,uint32_t max_rows,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    r=lie_qwen_ple_pipeline_startup_ready(p,e);if(r!=LIE_OK)return r;
    if(!m || p->model || p->modelopt!=m || p->stopping || p->direct!=q ||
       !max_rows || max_rows>p->options.max_rows || p->borrowers==UINT32_MAX)
        return fail(e,LIE_INVALID,"ModelOpt table pipeline cannot bind this session");
    for(uint32_t i=0;i<p->count;++i)if(!p->tables[i].ahead)
        return fail(e,LIE_INVALID,"ModelOpt table pipeline creation is incomplete");
    ++p->borrowers;return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_unpin(lie_qwen_ple_pipeline *p,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!p->borrowers)return fail(e,LIE_INVALID,"PLE pipeline has no session borrower");
    --p->borrowers;return LIE_OK;
}
lie_wake *lie_qwen_ple_pipeline_wake(const lie_qwen_ple_pipeline *p) { return p?p->wake:NULL; }
lie_status lie_qwen_ple_pipeline_startup_plan(const lie_qwen_model_weights *m,lie_qwen_ple_startup_sizes *out,lie_error *e) {
    return lie_qwen_ple_pipeline_startup_plan_storage(m,LIE_QWEN_PLE_MAPPED,out,e);
}
static lie_status startup_plan_tables(const lie_qwen_model_weights *m,
    const lie_qwen_ple_weights *const *tables,uint32_t count,
    lie_qwen_ple_storage storage,lie_qwen_ple_startup_sizes *out,lie_error *e) {
    if(!out || (!m && !tables) || (!count && !m) || count>LIE_QWEN_MLX_PLE_LAYERS)
        return fail(e,LIE_INVALID,"Missing original table startup plan");
    lie_qwen_ple_startup_sizes s={.tables=count};
    /* Engine/weights guard cold prefetch and lock by the requested option,
     * even for BF16Table (which still maps its rows). Keep that distinction. */
    if(storage==LIE_QWEN_PLE_SSD) {*out=s;return LIE_OK;}
    if(storage!=LIE_QWEN_PLE_MAPPED)return fail(e,LIE_INVALID,"Invalid PLE startup storage");
    for(uint32_t i=0;i<count;++i) {
        lie_table_page_sizes pages;uint32_t ranges;
        lie_status r=lie_qwen_ple_host_page_plan(table_at(m,tables,i),&pages,&ranges,e);if(r!=LIE_OK)return r;
        lie_table_pages_io_sizes io;r=lie_table_pages_io_plan(&pages,&io,e);if(r!=LIE_OK)return r;
#define PAGE_ADD(field,value) do {uint64_t v_=(value);if(v_>UINT64_MAX-s.field)return fail(e,LIE_RESOURCE_LIMIT,"Original table startup plan overflows");s.field+=v_;} while(0)
        PAGE_ADD(own_bytes,(uint64_t)ranges*sizeof(lie_table_page_range));PAGE_ADD(reader_metadata_bytes,io.metadata_bytes);
        PAGE_ADD(scratch_bytes,io.scratch_bytes);PAGE_ADD(worker_stack_bytes,io.worker_stack_bytes);PAGE_ADD(source_bytes,pages.source_bytes);
        s.readers+=pages.readers;
    }
    PAGE_ADD(total_bytes,s.own_bytes);PAGE_ADD(total_bytes,s.reader_metadata_bytes);PAGE_ADD(total_bytes,s.scratch_bytes);PAGE_ADD(total_bytes,s.worker_stack_bytes);
#undef PAGE_ADD
    *out=s;return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_startup_plan_storage(const lie_qwen_model_weights *m,lie_qwen_ple_storage storage,lie_qwen_ple_startup_sizes *out,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(m);
    if(!c)return fail(e,LIE_INVALID,"Missing original table startup configuration");
    return startup_plan_tables(m,NULL,c->ple_count,storage,out,e);
}
lie_status lie_qwen_ple_pipeline_startup_plan_modelopt_storage(const lie_qwen_modelopt_text_weights *m,
    const lie_qwen_ple_weights *const *tables,lie_qwen_ple_storage storage,
    lie_qwen_ple_startup_sizes *out,lie_error *e) {
    uint32_t count;lie_status r=modelopt_set(m,tables,&count,e);if(r!=LIE_OK)return r;
    return startup_plan_tables(NULL,tables,count,storage,out,e);
}
lie_status lie_qwen_ple_pipeline_startup_plan_modelopt(const lie_qwen_modelopt_text_weights *m,
    const lie_qwen_ple_weights *const *tables,lie_qwen_ple_startup_sizes *out,lie_error *e) {
    return lie_qwen_ple_pipeline_startup_plan_modelopt_storage(m,tables,LIE_QWEN_PLE_MAPPED,out,e);
}
lie_status lie_qwen_ple_pipeline_startup_enable(lie_qwen_ple_pipeline *p,uint64_t budget,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(p->startup.enabled || p->stopping || p->borrowers)return fail(e,LIE_INVALID,"Original table startup cannot be enabled now");
    const lie_qwen_ple_weights *tables[LIE_QWEN_MLX_PLE_LAYERS];
    for(uint32_t i=0;i<p->count;++i)tables[i]=p->tables[i].weights;
    lie_qwen_ple_startup_sizes s;
    r=startup_plan_tables(p->model,p->modelopt?tables:NULL,p->count,p->storage,&s,e);
    if(r!=LIE_OK)return r;
    if(s.total_bytes>budget)return fail(e,LIE_RESOURCE_LIMIT,"Original table startup exceeds admitted cold envelope");
    /* Check every sparse lane before making the new startup owner visible. */
    for(uint32_t i=0;i<p->count;++i) {
        lie_read_ahead_state a;if(!p->tables[i].ahead)return fail(e,LIE_INVALID,"Original table startup pipeline is incomplete");
        r=lie_read_ahead_snapshot(p->tables[i].ahead,&a,e);if(r!=LIE_OK)return r;
        if(a.pending || a.ready || a.cached || a.consumers || a.stopping)return fail(e,LIE_INVALID,"Original table startup requires unused sparse lanes");
    }
    p->startup.enabled=1;p->startup.source_bytes=s.source_bytes;
    if(p->storage==LIE_QWEN_PLE_SSD)return LIE_OK;
    for(uint32_t i=0;i<p->count;++i) {
        table *t=p->tables+i;lie_table_page_sizes shape;uint32_t count;
        r=lie_qwen_ple_host_page_plan(t->weights,&shape,&count,e);if(r!=LIE_OK)return r;
        t->page_ranges=calloc(count,sizeof(*t->page_ranges));if(!t->page_ranges)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate admitted table page ranges");
        t->page_count=count;if(p->deferred)continue;
        r=lie_qwen_ple_host_page_ranges(t->host,t->page_ranges,count,&t->page_count,e);if(r!=LIE_OK)return r;
        r=lie_table_pages_io_create(t->page_ranges,t->page_count,LIE_TABLE_PREFETCH_READERS,t->future,UINT64_MAX,&t->pages,e);if(r!=LIE_OK)return r;
    }
    return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_startup_bind(lie_qwen_ple_pipeline *p,const lie_qwen_model_weights *m,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!m || p->modelopt || p->model!=m || !p->startup.enabled || p->startup.sealed || p->stopping || p->borrowers || p->startup.started)
        return fail(e,LIE_INVALID,"Original table startup cannot bind this weight load");
    for(uint32_t i=0;i<p->count;++i) {
        table *t=p->tables+i;
        if(p->storage==LIE_QWEN_PLE_SSD) {
            uint32_t opened=t->storage==LIE_QWEN_PLE_SSD?!!t->ssd:!!t->host;
            if((t->storage==LIE_QWEN_PLE_SSD?t->host!=NULL:t->ssd!=NULL) || t->pages || t->page_ranges || (p->deferred?opened:!opened))
                return fail(e,LIE_INVALID,"Original SSD-selected table startup construction is incomplete");
        } else if(!t->page_ranges || !t->page_count || (!p->deferred && !t->pages) || (p->deferred && (t->host || t->pages)))
            return fail(e,LIE_INVALID,"Original table startup construction is incomplete");
    }
    return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_startup_bind_deferred(lie_qwen_ple_pipeline *p,const lie_qwen_model_weights *m,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!p->deferred)return fail(e,LIE_INVALID,"Native CUDA loading requires deferred PLE maps");
    return lie_qwen_ple_pipeline_startup_bind(p,m,e);
}
lie_status lie_qwen_ple_pipeline_startup_bind_modelopt(lie_qwen_ple_pipeline *p,
    const lie_qwen_modelopt_text_weights *m,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!m || p->model || p->modelopt!=m || !p->deferred ||
       !p->startup.enabled || p->startup.sealed || p->stopping ||
       p->borrowers || p->startup.started)
        return fail(e,LIE_INVALID,"ModelOpt table startup cannot bind this weight load");
    for(uint32_t i=0;i<p->count;++i) {
        const table *t=p->tables+i;
        if((p->storage==LIE_QWEN_PLE_SSD?
            (t->page_ranges || t->page_count):(!t->page_ranges || !t->page_count)) ||
           t->host || t->ssd || t->pages)
            return fail(e,LIE_INVALID,"ModelOpt table startup construction is incomplete");
    }
    return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_startup_map(lie_qwen_ple_pipeline *p,uint32_t i,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!p->startup.enabled || p->startup.sealed || p->stopping || i>=p->count || i!=p->startup.started)
        return fail(e,LIE_INVALID,"Invalid original table startup loading point");
    table *t=p->tables+i;
    if(t->page_mapped)return fail(e,LIE_INVALID,"Original PLE table is already mapped");
    if(p->deferred) {
        if(!lie_qwen_ple_weights_checked(t->weights))return fail(e,LIE_INVALID,"Original PLE mapping requires retired GPU constant checks");
        if(t->storage==LIE_QWEN_PLE_SSD) {
            if(t->ssd)return fail(e,LIE_INVALID,"Original PLE SSD source is already open");
            r=lie_qwen_ple_ssd_create(t->weights,t->host_bytes,&t->ssd,e);if(r!=LIE_OK)goto failed_start;
            t->page_mapped=1;return LIE_OK;
        }
        if(t->host || t->pages || (p->storage==LIE_QWEN_PLE_MAPPED && !t->page_ranges))return fail(e,LIE_INVALID,"Original PLE deferred mapping is incomplete or already started");
        r=lie_qwen_ple_host_create_native(t->weights,p->options.gather_workers,t->host_bytes,&t->host,e);if(r!=LIE_OK)goto failed_start;
        if(p->storage==LIE_QWEN_PLE_SSD) {t->page_mapped=1;return LIE_OK;}
        uint32_t capacity=t->page_count;
        r=lie_qwen_ple_host_page_ranges(t->host,t->page_ranges,capacity,&t->page_count,e);if(r!=LIE_OK)goto failed_start;
        r=lie_table_pages_io_create(t->page_ranges,t->page_count,LIE_TABLE_PREFETCH_READERS,t->future,UINT64_MAX,&t->pages,e);
        if(r!=LIE_OK)goto failed_start;
    }
    t->page_mapped=1;return LIE_OK;
failed_start:p->stopping=1;return r;
}
lie_status lie_qwen_ple_pipeline_startup_start(lie_qwen_ple_pipeline *p,uint32_t i,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!p->startup.enabled || p->startup.sealed || p->stopping || i>=p->count || i!=p->startup.started)
        return fail(e,LIE_INVALID,"Invalid original table startup loading point");
    table *t=p->tables+i;
    if(!t->page_mapped) {r=lie_qwen_ple_pipeline_startup_map(p,i,e);if(r!=LIE_OK)return r;}
    if(p->storage==LIE_QWEN_PLE_SSD) {
        t->page_started=t->page_complete=1;t->page_status=LIE_OK;++p->startup.started;++p->startup.complete;return LIE_OK;
    }
    r=lie_table_pages_io_start(t->pages,e);if(r!=LIE_OK)goto failed_start;
    t->page_started=1;++p->startup.started;return LIE_OK;
failed_start:p->stopping=1;return r;
}
lie_status lie_qwen_ple_pipeline_startup_seal(lie_qwen_ple_pipeline *p,uint32_t loaded,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!p->startup.enabled || p->startup.sealed || loaded>1 || (loaded && p->startup.started!=p->count))
        return fail(e,LIE_INVALID,"Invalid original table startup completion seal");
    p->startup.sealed=1;p->startup.loaded=loaded;return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_startup_poll(lie_qwen_ple_pipeline *p,uint32_t *ready,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;if(!ready || !p->startup.enabled)return fail(e,LIE_INVALID,"Missing original table startup poll");
    *ready=0;lie_status first=LIE_OK;lie_error first_error={0};
    for(uint32_t i=0;i<p->count;++i) {
        table *t=p->tables+i;if(!t->page_started || t->page_complete)continue;
        lie_error error={0};r=lie_table_pages_io_step(t->pages,&error);
        if(r!=LIE_OK) {if(first==LIE_OK) {first=r;first_error=error;}continue;}
        lie_table_pages_io_state state;r=lie_table_pages_io_snapshot(t->pages,&state,&error);
        if(r==LIE_OK && state.done) {
            t->page_status=state.status;t->page_error=state.error;
            r=lie_table_pages_io_close(&t->pages,&error);
            if(r==LIE_OK) {t->page_complete=1;++p->startup.complete;}
        }
        if(r!=LIE_OK && first==LIE_OK) {first=r;first_error=error;}
    }
    p->startup.pending=p->startup.started-p->startup.complete;
    if(first!=LIE_OK) {if(e)*e=first_error;return first;}
    if(p->startup.sealed && !p->startup.pending) {
        *ready=1;p->startup.status=p->startup.loaded?LIE_OK:LIE_CANCELLED;
        for(uint32_t i=0;i<p->count;++i)if(p->tables[i].page_complete && p->tables[i].page_status!=LIE_OK) {
            p->startup.status=p->tables[i].page_status;p->startup.error=p->tables[i].page_error;break;
        }
    }
    return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_startup_ready(lie_qwen_ple_pipeline *p,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!p->startup.enabled || !p->startup.sealed || !p->startup.loaded || p->startup.started!=p->count || p->startup.complete!=p->count)
        return fail(e,LIE_INVALID,"Original table reads must retire before State");
    if(p->startup.status!=LIE_OK) {if(e)*e=p->startup.error;return p->startup.status;}return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_startup_lock(lie_qwen_ple_pipeline *p,uint64_t budget,uint64_t estimate,lie_error *e) {
    lie_status r=lie_qwen_ple_pipeline_startup_ready(p,e);if(r!=LIE_OK)return r;
    if(budget<estimate)return fail(e,LIE_INVALID,"Original table lock capacity plan underflows");
    if(p->startup.locks_attempted)return LIE_OK;
    if(p->storage==LIE_QWEN_PLE_SSD) {p->startup.locks_attempted=1;return LIE_OK;}
    if(budget-estimate>=p->startup.source_bytes)for(uint32_t i=0;i<p->count;++i) {
        table *t=p->tables+i;uint32_t locked=0;
        /* NVFP4Table.lock() deliberately declines page locking. */
        if(lie_qwen_ple_weights_table_kind(t->weights)==LIE_QWEN_PLE_NVFP4)continue;
        r=lie_table_pages_lock(t->page_ranges,t->page_count,&t->page_locks,&locked,e);if(r!=LIE_OK)return r;
        p->startup.locked_tables+=locked;
    }
    p->startup.locks_attempted=1;return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_startup_snapshot(lie_qwen_ple_pipeline *p,lie_qwen_ple_startup_state *out,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing original table startup snapshot");
    lie_qwen_ple_startup_state s=p->startup;s.pending=s.started-s.complete;s.live_scratch_bytes=0;s.retained_locks=0;
    for(uint32_t i=0;i<p->count;++i) {
        table *t=p->tables+i;s.retained_locks+=t->page_locks.held;
        if(t->pages) {lie_table_pages_io_state state;r=lie_table_pages_io_snapshot(t->pages,&state,e);if(r!=LIE_OK)return r;s.live_scratch_bytes+=state.live_scratch_bytes;}
    }
    *out=s;return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_admit(lie_qwen_ple_pipeline *p,uint32_t next,uint32_t *accepted,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(p->startup.enabled || p->deferred) {r=lie_qwen_ple_pipeline_startup_ready(p,e);if(r!=LIE_OK)return r;}
    if(!accepted || next>1 || p->stopping)return fail(e,LIE_INVALID,"Invalid PLE window admission");
    *accepted=0;lie_io_state q;if(lie_io_snapshot(p->direct,&q)!=LIE_IO_OK || q.stopping)return fail(e,LIE_BACKEND_FAILED,"PLE direct queue is stopping");
    if(q.capacity-q.queued-q.running-q.ready-q.borrowed<p->count)return LIE_OK;
    if(q.submitted>UINT64_MAX-p->count)return fail(e,LIE_RESOURCE_LIMIT,"PLE direct ticket space is exhausted");
    for(uint32_t i=0;i<p->count;++i) {
        table *t=&p->tables[i];r=lie_read_ahead_poll(t->ahead,e);if(r!=LIE_OK)return r;
        uint32_t future=next && t->storage==LIE_QWEN_PLE_SSD;
        lie_read_ahead_state a;r=lie_read_ahead_snapshot(t->ahead,&a,e);if(r!=LIE_OK)return r;
        if(a.stopping || a.failed)return fail(e,LIE_BACKEND_FAILED,"PLE read-ahead table is stopped");
        if(a.slots-a.pending-a.ready<1+future)return LIE_OK;
        if(future) {
            if(lie_io_snapshot(t->future,&q)!=LIE_IO_OK || q.stopping)return fail(e,LIE_BACKEND_FAILED,"PLE future queue is stopping");
            if(q.capacity-q.queued-q.running-q.ready-q.borrowed<1)return LIE_OK;
            if(q.submitted==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"PLE future ticket space is exhausted");
        }
    }
    *accepted=1;return LIE_OK;
}
static lie_status table_input(lie_qwen_ple_pipeline *p,uint32_t ordinal,const uint64_t *ids,uint32_t count,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(p->startup.enabled || p->deferred) {r=lie_qwen_ple_pipeline_startup_ready(p,e);if(r!=LIE_OK)return r;}
    if(p->stopping || ordinal>=p->count || !ids || !count || count%p->tables[ordinal].heads || count/p->tables[ordinal].heads>p->options.max_rows)return fail(e,LIE_INVALID,"Invalid PLE pipeline lookup");
    return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_prefetch(lie_qwen_ple_pipeline *p,uint32_t ordinal,const uint64_t *ids,uint32_t count,uint32_t *accepted,lie_error *e) {
    lie_status r=table_input(p,ordinal,ids,count,e);if(r!=LIE_OK)return r;
    if(!accepted)return fail(e,LIE_INVALID,"Missing PLE prefetch admission destination");
    if(p->tables[ordinal].storage==LIE_QWEN_PLE_MAPPED) {*accepted=1;return LIE_OK;}
    return lie_read_ahead_prefetch(p->tables[ordinal].ahead,ids,(size_t)count*8,accepted,e);
}
lie_status lie_qwen_ple_pipeline_gather(lie_qwen_ple_pipeline *p,uint32_t ordinal,const uint64_t *ids,uint32_t count,lie_qwen_ple_pipeline_ticket *out,uint32_t *accepted,lie_error *e) {
    lie_status r=table_input(p,ordinal,ids,count,e);if(r!=LIE_OK)return r;
    if(!out || !accepted)return fail(e,LIE_INVALID,"Missing PLE pipeline ticket output");
    lie_read_ahead_ticket t;r=lie_read_ahead_gather(p->tables[ordinal].ahead,ids,(size_t)count*8,&t,accepted,e);
    if(r==LIE_OK && *accepted)*out=(lie_qwen_ple_pipeline_ticket){p,ordinal,t};
    return r;
}
static lie_status ticket(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    return t.owner==p && t.ordinal<p->count?LIE_OK:fail(e,LIE_INVALID,"Invalid PLE pipeline consumer ticket");
}
lie_status lie_qwen_ple_pipeline_observe(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_qwen_ple_pipeline_result *out,lie_error *e) {
    lie_status r=ticket(p,t,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing PLE pipeline result output");
    lie_read_ahead_result a;r=lie_read_ahead_observe(p->tables[t.ordinal].ahead,t.read,&a,e);if(r!=LIE_OK)return r;
    *out=(lie_qwen_ple_pipeline_result){.ready=a.ready,.cancelled=a.cancelled,.status=a.status,.error=a.error};
    if(a.ready && a.status==LIE_OK && !a.cancelled) { rows *b=&p->tables[t.ordinal].buffers[a.slot];out->data=b->raw;out->bytes=b->bytes;out->stats=b->stats; }
    return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_release(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_error *e) {
    lie_status r=ticket(p,t,e);return r==LIE_OK?lie_read_ahead_release(p->tables[t.ordinal].ahead,t.read,e):r;
}
lie_status lie_qwen_ple_pipeline_cancel(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_ticket t,lie_error *e) {
    lie_status r=ticket(p,t,e);return r==LIE_OK?lie_read_ahead_cancel(p->tables[t.ordinal].ahead,t.read,e):r;
}
lie_status lie_qwen_ple_pipeline_snapshot(lie_qwen_ple_pipeline *p,lie_qwen_ple_pipeline_state *out,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing PLE pipeline snapshot");
    *out=(lie_qwen_ple_pipeline_state){.borrowers=p->borrowers,.stopping=p->stopping,.source_bytes=atomic_load_explicit(&p->source_bytes,memory_order_relaxed),.staged_bytes=atomic_load_explicit(&p->staged_bytes,memory_order_relaxed)};
    for(uint32_t i=0;i<p->count;++i)if(p->tables[i].ahead) {
        lie_read_ahead_state a;r=lie_read_ahead_snapshot(p->tables[i].ahead,&a,e);if(r!=LIE_OK)return r;
        out->cached+=a.cached;out->pending+=a.pending;out->ready+=a.ready;out->consumers+=a.consumers;out->retiring+=a.retiring;
        out->submitted=saturated(out->submitted,a.submitted);out->hits=saturated(out->hits,a.hits);out->misses=saturated(out->misses,a.misses);out->duplicates=saturated(out->duplicates,a.duplicates);out->evicted=saturated(out->evicted,a.evicted);
    }
    return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_gather_snapshot(lie_qwen_ple_pipeline *p,uint32_t ordinal,lie_io_pool_state *out,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(ordinal>=p->count || !p->tables[ordinal].gather)return fail(e,LIE_INVALID,"Missing PLE gather pool");
    return lie_io_pool_snapshot(p->tables[ordinal].gather,out,e);
}
lie_status lie_qwen_ple_pipeline_mapping_snapshot(lie_qwen_ple_pipeline *p,uint64_t *bytes,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!bytes)return fail(e,LIE_INVALID,"Missing mapped virtual byte output");
    uint64_t actual=0;
    for(uint32_t i=0;i<p->count;++i) {
        uint64_t table_bytes=0;r=lie_qwen_ple_host_mapping_snapshot(p->tables[i].host,&table_bytes,e);if(r!=LIE_OK)return r;
        if(table_bytes>UINT64_MAX-actual)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE byte accounting overflows");
        actual+=table_bytes;
    }
    *bytes=actual;return LIE_OK;
}
lie_status lie_qwen_ple_pipeline_close(lie_qwen_ple_pipeline **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing PLE pipeline handle");
    lie_qwen_ple_pipeline *p=*out;if(!p)return LIE_OK;lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(p->borrowers)return fail(e,LIE_INVALID,"PLE pipeline still has session borrowers");
    uint32_t page_pending=0;
    for(uint32_t i=0;i<p->count;++i) {
        r=lie_table_pages_io_close(&p->tables[i].pages,e);if(r==LIE_INVALID)page_pending=1;else if(r!=LIE_OK)return r;
    }
    if(page_pending)return fail(e,LIE_INVALID,"PLE pipeline retains original startup reads");
    for(uint32_t i=0;i<p->count;++i) {r=lie_table_pages_unlock(&p->tables[i].page_locks,e);if(r!=LIE_OK)return r;}
    for(uint32_t i=0;i<p->count;++i)if(p->tables[i].ahead) { lie_read_ahead_state a;r=lie_read_ahead_snapshot(p->tables[i].ahead,&a,e);if(r!=LIE_OK)return r;if(a.consumers)return fail(e,LIE_INVALID,"PLE pipeline still has consumer loans"); }
    p->stopping=1;uint32_t pending=0;
    for(uint32_t i=0;i<p->count;++i) {
        table *t=&p->tables[i];r=lie_read_ahead_close(&t->ahead,e);
        if(r==LIE_INVALID)pending=1;else if(r!=LIE_OK)return r;
        if(t->future && lie_io_stop(t->future)!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot stop PLE future queue");
        if(t->future && !t->ahead) {
            lie_io_status ir=lie_io_close(&t->future);if(ir==LIE_IO_BUSY)pending=1;else if(ir!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot retire PLE future queue");
        }
        if(!t->ahead && !t->future) {
            if(t->gather_owned) {
                r=lie_io_pool_close(&t->gather,e);if(r==LIE_INVALID)pending=1;else if(r!=LIE_OK)return r;
            }
            if(!t->gather_owned || !t->gather) {
                r=lie_qwen_ple_host_close(&t->host,e);if(r!=LIE_OK)return r;
                r=lie_qwen_ple_ssd_close(&t->ssd,e);if(r!=LIE_OK)return r;
            }
        }
    }
    if(pending)return fail(e,LIE_INVALID,"PLE pipeline is waiting for actual I/O retirement");
    r=lie_io_pool_close(&p->ssd_gather,e);if(r==LIE_INVALID)return fail(e,LIE_INVALID,"PLE pipeline is waiting for shared SSD gather retirement");if(r!=LIE_OK)return r;
    for(uint32_t i=0;i<p->count;++i)if(!p->tables[i].gather_owned)p->tables[i].gather=NULL;
    if(p->ssd_gather_mutex_initialized && pthread_mutex_destroy(&p->ssd_gather_mutex))return fail(e,LIE_BACKEND_FAILED,"Cannot retire shared SSD gather mutex");
    for(uint32_t i=0;i<p->count;++i)free(p->tables[i].page_ranges);
    free(p);*out=NULL;return LIE_OK;
}
