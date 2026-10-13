/* SPDX-License-Identifier: MIT */
/* Spark PLE futures/direct lanes, adapted to original BF16 GGUF table rows. */
#include "lie/qwen4exp_ple_pipeline.h"
#include "lie/io_pool.h"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { void *output,*scratch;size_t bytes;lie_row_read_stats stats; } slot;
struct lie_qwen4exp_ple_pipeline {
    pthread_t owner;pthread_mutex_t mutex;uint32_t mutex_ready,stopping;
    lie_qwen4exp_ple_table *table;lie_io *direct,*future;
    lie_wake *wake;lie_io_pool *pool;lie_read_ahead *ahead;
    lie_qwen4exp_ple_pipeline_options options;
    lie_qwen4exp_ple_pipeline_sizes sizes;
    slot slots[LIE_QWEN4EXP_PLE_PIPELINE_SLOTS];
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static lie_status owner(lie_qwen4exp_ple_pipeline *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original-GGUF PLE pipeline");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"PLE pipeline belongs to another thread");
    return LIE_OK;
}
static lie_read_ahead_options ahead_options(const lie_qwen4exp_ple_pipeline_options *o) {
    return (lie_read_ahead_options){2,LIE_QWEN4EXP_PLE_PIPELINE_SLOTS,
        (size_t)o->max_count*sizeof(uint32_t),SIZE_MAX};
}
static lie_io_options queue_options(void) {
    return (lie_io_options){LIE_QWEN4EXP_PLE_PIPELINE_SLOTS,
        lie_read_ahead_argument_bytes(),SIZE_MAX,1};
}
lie_status lie_qwen4exp_ple_pipeline_plan_table_sizes(const lie_qwen4exp_ple_table_sizes *z,
    const lie_qwen4exp_ple_pipeline_options *o,lie_qwen4exp_ple_pipeline_sizes *out,lie_error *e) {
    if(!z||!o||!out||!o->max_count||!o->workers||o->workers>64u||
       z->max_rows!=o->max_count||(uint64_t)o->max_count*sizeof(uint32_t)>SIZE_MAX||
       !z->output_bytes)return fail(e,LIE_INVALID,"Invalid original-GGUF PLE pipeline plan");
    size_t output=z->output_bytes,scratch=z->scratch_bytes,ra=0,io=0,pool=0;
    if(scratch>SIZE_MAX-63u)return fail(e,LIE_RESOURCE_LIMIT,"PLE scratch alignment overflows");
    scratch=(scratch+63u)&~(size_t)63u;
    lie_read_ahead_options a=ahead_options(o);lie_status s=lie_read_ahead_plan(&a,&ra,e);if(s!=LIE_OK)return s;
    lie_io_options q=queue_options();if(lie_io_storage(&q,&io)!=LIE_IO_OK)return fail(e,LIE_INVALID,"Invalid PLE future queue plan");
    lie_io_pool_options g={o->workers,UINT64_MAX};s=lie_io_pool_plan(&g,&pool,e);if(s!=LIE_OK)return s;
    uint64_t own=sizeof(lie_qwen4exp_ple_pipeline),parts[]={ra,io,pool,lie_wake_storage()};
    for(size_t i=0;i<sizeof(parts)/sizeof(parts[0]);++i) {
        if(parts[i]>UINT64_MAX-own)return fail(e,LIE_RESOURCE_LIMIT,"PLE pipeline metadata overflows");
        own+=parts[i];
    }
    if(scratch> (UINT64_MAX-own)/LIE_QWEN4EXP_PLE_PIPELINE_SLOTS||
       output>UINT64_MAX/LIE_QWEN4EXP_PLE_PIPELINE_SLOTS)return fail(e,LIE_RESOURCE_LIMIT,"PLE pipeline buffers overflow");
    own+=(uint64_t)scratch*LIE_QWEN4EXP_PLE_PIPELINE_SLOTS;
    uint64_t stacks=(uint64_t)o->workers*LIE_IO_WORKER_STACK_BYTES;
    if(own>o->host_budget_bytes||stacks>o->host_budget_bytes-own)return fail(e,LIE_RESOURCE_LIMIT,"PLE pipeline exceeds admitted host budget");
    *out=(lie_qwen4exp_ple_pipeline_sizes){.own_host_bytes=own,.worker_stack_bytes=stacks,
        .borrowed_output_bytes=(uint64_t)output*LIE_QWEN4EXP_PLE_PIPELINE_SLOTS,
        .output_bytes=output,.scratch_bytes=scratch,.background_workers=o->workers};return LIE_OK;
}
lie_status lie_qwen4exp_ple_pipeline_plan(const lie_qwen4exp_ple_table *t,
    const lie_qwen4exp_ple_pipeline_options *o,lie_qwen4exp_ple_pipeline_sizes *out,lie_error *e) {
    if(!t||!o)return fail(e,LIE_INVALID,"Invalid original-GGUF PLE pipeline table");
    lie_qwen4exp_ple_table_sizes z={.max_rows=o->max_count};
    lie_status s=lie_qwen4exp_ple_table_gather_layout(t,o->max_count,&z.output_bytes,&z.scratch_bytes,e);
    return s==LIE_OK?lie_qwen4exp_ple_pipeline_plan_table_sizes(&z,o,out,e):s;
}
static lie_status read_rows(const lie_io_task *task,const void *key,size_t bytes,uint32_t index,void *context,lie_error *e) {
    lie_qwen4exp_ple_pipeline *p=context;
    if(!bytes||bytes%sizeof(uint32_t)||bytes/sizeof(uint32_t)>p->options.max_count||
       index>=LIE_QWEN4EXP_PLE_PIPELINE_SLOTS)return fail(e,LIE_INVALID,"Invalid original-GGUF PLE future key");
    if(lie_io_task_cancelled(task))return LIE_CANCELLED;
    slot *b=&p->slots[index];b->bytes=0;memset(&b->stats,0,sizeof(b->stats));
    size_t output=0,scratch=0;
    lie_status s=lie_qwen4exp_ple_table_gather_layout(p->table,(uint32_t)(bytes/sizeof(uint32_t)),&output,&scratch,e);
    if(s!=LIE_OK)return s;
    if(output>p->sizes.output_bytes||scratch>p->sizes.scratch_bytes)return fail(e,LIE_INVALID,"PLE future exceeds its slot buffers");
    /* DS4 qwen4_ngram_read (Linux), pinned at
     * 31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e: requests below 256 rows
     * stay on one reader. This is already an asynchronous I/O worker, not
     * the numerical submission owner. Keep the persistent pool for larger
     * requests and the checked sorted/deduplicated BF16 gather for both.
     * Upstream MIT: third_party/ds4-spark-top5/LICENSE. */
    uint32_t count=(uint32_t)(bytes/sizeof(uint32_t));
    const lie_io_batch *batch=count<256u?NULL:lie_io_pool_batch(p->pool);
    if(pthread_mutex_lock(&p->mutex))return fail(e,LIE_BACKEND_FAILED,"Cannot enter shared SSD gather batch");
    s=lie_io_task_cancelled(task)?LIE_CANCELLED:
        lie_qwen4exp_ple_table_gather(p->table,key,(uint32_t)(bytes/sizeof(uint32_t)),
            b->output,p->sizes.output_bytes,b->scratch,p->sizes.scratch_bytes,
            batch,&b->stats,e);
    if(pthread_mutex_unlock(&p->mutex))return fail(e,LIE_BACKEND_FAILED,"Cannot leave shared SSD gather batch");
    if(s==LIE_OK)b->bytes=output;
    return s;
}
lie_status lie_qwen4exp_ple_pipeline_create(lie_qwen4exp_ple_table *t,lie_io *direct,
    void *const outputs[LIE_QWEN4EXP_PLE_PIPELINE_SLOTS],size_t capacity,
    const lie_qwen4exp_ple_pipeline_options *o,lie_qwen4exp_ple_pipeline **out,lie_error *e) {
    if(!out||*out||!direct||!outputs)return fail(e,LIE_INVALID,"Invalid PLE pipeline destination");
    if(!lie_io_is_owner(direct))return fail(e,LIE_WRONG_OWNER,"PLE direct queue belongs to another thread");
    lie_qwen4exp_ple_pipeline_sizes z;lie_status s=lie_qwen4exp_ple_pipeline_plan(t,o,&z,e);if(s!=LIE_OK)return s;
    lie_io_state qs;
    if(lie_io_snapshot(direct,&qs)!=LIE_IO_OK||qs.stopping||qs.argument_bytes<lie_read_ahead_argument_bytes()||qs.capacity<2u)
        return fail(e,LIE_INVALID,"PLE pipeline requires a compatible direct queue");
    if(capacity<z.output_bytes)return fail(e,LIE_BUFFER_SMALL,"PLE pipeline output capacity is too small");
    for(uint32_t i=0;i<LIE_QWEN4EXP_PLE_PIPELINE_SLOTS;++i) {
        uintptr_t at=(uintptr_t)outputs[i];
        if(!at||at%_Alignof(uint16_t)||z.output_bytes>UINTPTR_MAX-at)return fail(e,LIE_INVALID,"Invalid PLE output span");
        for(uint32_t j=0;j<i;++j) {
            uintptr_t before=(uintptr_t)outputs[j];
            if(at<before?before-at<z.output_bytes:at-before<z.output_bytes)return fail(e,LIE_INVALID,"PLE output slots overlap");
        }
    }
    lie_qwen4exp_ple_pipeline *p=calloc(1,sizeof(*p));
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate PLE pipeline");
    p->owner=pthread_self();p->table=t;p->direct=direct;p->options=*o;p->sizes=z;*out=p;
    if(pthread_mutex_init(&p->mutex,NULL))return fail(e,LIE_BACKEND_FAILED,"Cannot initialize SSD gather mutex");
    p->mutex_ready=1;
    for(uint32_t i=0;i<LIE_QWEN4EXP_PLE_PIPELINE_SLOTS;++i) {
        p->slots[i].output=outputs[i];
        if(z.scratch_bytes) {
            p->slots[i].scratch=aligned_alloc(64u,z.scratch_bytes);
            if(!p->slots[i].scratch)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate PLE gather scratch");
        }
    }
    /* Watchdog remains disarmed; this private wake carries producer notices. */
    lie_wake_options w={10,lie_wake_storage()};s=lie_wake_create(&w,&p->wake,e);if(s!=LIE_OK)return s;
    lie_io_pool_options g={o->workers,UINT64_MAX};s=lie_io_pool_create(&g,p->wake,&p->pool,e);if(s!=LIE_OK)return s;
    lie_io_options q=queue_options();
    if(lie_io_create_notified(&q,p->wake,&p->future)!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot create PLE future lane");
    lie_read_ahead_options a=ahead_options(o);
    return lie_read_ahead_create_split(p->future,direct,&a,read_rows,p,&p->ahead,e);
}
static lie_status key_check(lie_qwen4exp_ple_pipeline *p,const uint32_t *ids,uint32_t count,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;
    if(!p->ahead||p->stopping||!ids||(uintptr_t)ids%_Alignof(uint32_t)||!count||count>p->options.max_count)
        return fail(e,LIE_INVALID,"Invalid PLE pipeline row key or lifecycle");
    return LIE_OK;
}
lie_status lie_qwen4exp_ple_pipeline_prefetch(lie_qwen4exp_ple_pipeline *p,const uint32_t *ids,uint32_t count,uint32_t *accepted,lie_error *e) {
    lie_status s=key_check(p,ids,count,e);if(s!=LIE_OK)return s;
    return lie_read_ahead_prefetch(p->ahead,ids,(size_t)count*sizeof(*ids),accepted,e);
}
lie_status lie_qwen4exp_ple_pipeline_gather(lie_qwen4exp_ple_pipeline *p,const uint32_t *ids,uint32_t count,lie_read_ahead_ticket *ticket,uint32_t *accepted,lie_error *e) {
    lie_status s=key_check(p,ids,count,e);if(s!=LIE_OK)return s;
    return lie_read_ahead_gather(p->ahead,ids,(size_t)count*sizeof(*ids),ticket,accepted,e);
}
lie_status lie_qwen4exp_ple_pipeline_observe(lie_qwen4exp_ple_pipeline *p,lie_read_ahead_ticket ticket,lie_qwen4exp_ple_pipeline_result *out,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing PLE pipeline result");
    lie_read_ahead_result r;s=lie_read_ahead_observe(p->ahead,ticket,&r,e);if(s!=LIE_OK)return s;
    *out=(lie_qwen4exp_ple_pipeline_result){.ready=r.ready,.cancelled=r.cancelled,.status=r.status,.error=r.error};
    if(r.ready&&!r.cancelled&&r.status==LIE_OK) {
        slot *b=&p->slots[r.slot];out->data=b->output;out->bytes=b->bytes;out->stats=b->stats;
    }
    return LIE_OK;
}
lie_status lie_qwen4exp_ple_pipeline_release(lie_qwen4exp_ple_pipeline *p,lie_read_ahead_ticket t,lie_error *e) {
    lie_status s=owner(p,e);return s==LIE_OK?lie_read_ahead_release(p->ahead,t,e):s;
}
lie_status lie_qwen4exp_ple_pipeline_cancel(lie_qwen4exp_ple_pipeline *p,lie_read_ahead_ticket t,lie_error *e) {
    lie_status s=owner(p,e);return s==LIE_OK?lie_read_ahead_cancel(p->ahead,t,e):s;
}
lie_status lie_qwen4exp_ple_pipeline_snapshot(lie_qwen4exp_ple_pipeline *p,lie_read_ahead_state *out,lie_error *e) {
    lie_status s=owner(p,e);return s==LIE_OK?lie_read_ahead_snapshot(p->ahead,out,e):s;
}
int lie_qwen4exp_ple_pipeline_fd(const lie_qwen4exp_ple_pipeline *p,unsigned kind) {
    if(!p||kind>1u)return -1;
    return kind?lie_io_fd(p->direct):lie_wake_fd(p->wake,LIE_WAKE_NOTICE);
}
lie_status lie_qwen4exp_ple_pipeline_drain(lie_qwen4exp_ple_pipeline *p,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;
    if(p->wake) {lie_wake_events w;s=lie_wake_drain(p->wake,&w,e);if(s!=LIE_OK)return s;}
    if(p->future&&lie_io_drain(p->future)!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot drain PLE future lane");
    if(lie_io_drain(p->direct)!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot drain PLE direct lane");
    return LIE_OK;
}
lie_status lie_qwen4exp_ple_pipeline_close(lie_qwen4exp_ple_pipeline **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing PLE pipeline close handle");
    lie_qwen4exp_ple_pipeline *p=*handle;if(!p)return LIE_OK;
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;
    if(p->ahead) {s=lie_read_ahead_close(&p->ahead,e);if(s!=LIE_OK)return s;}
    p->stopping=1;
    if(p->future) {
        lie_io_status q=lie_io_stop(p->future);if(q!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot stop PLE future lane");
        q=lie_io_close(&p->future);
        if(q!=LIE_IO_OK)return fail(e,q==LIE_IO_BUSY?LIE_INVALID:LIE_BACKEND_FAILED,"PLE future lane has not retired");
    }
    if(p->pool) {s=lie_io_pool_close(&p->pool,e);if(s!=LIE_OK)return s;}
    if(p->wake) {s=lie_wake_close(&p->wake,e);if(s!=LIE_OK)return s;}
    if(p->mutex_ready&&pthread_mutex_destroy(&p->mutex))return fail(e,LIE_BACKEND_FAILED,"Cannot retire SSD gather mutex");
    for(uint32_t i=0;i<LIE_QWEN4EXP_PLE_PIPELINE_SLOTS;++i)free(p->slots[i].scratch);
    free(p);*handle=NULL;return LIE_OK;
}
