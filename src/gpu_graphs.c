/* SPDX-License-Identifier: MIT */
#include "lie/gpu_graphs.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    uint64_t key;
    void *graph, *executable;
    unsigned state; /* 0 empty, 1 occupied, 2 tombstone. */
    bool warmed;
} graph_slot;
struct lie_gpu_graphs {
    lie_gpu_graph_operations ops;
    lie_gpu_graph_options options;
    pthread_t creator;
    graph_slot *slots;
    size_t capacity, count, tombstones, active;
    uint32_t device;
    void *stream;
    bool busy, failed, closing, capture_open, pending;
};
static _Thread_local const lie_gpu_graphs *current_body;
lie_gpu_graph_body_route lie_gpu_graphs_current_body_route(void *stream) {
    if(!current_body||current_body->stream!=stream)return LIE_GPU_GRAPH_BODY_UNKNOWN;
    return current_body->capture_open?LIE_GPU_GRAPH_BODY_CAPTURE:LIE_GPU_GRAPH_BODY_EAGER;
}
static lie_status run_body(lie_gpu_graphs *g,lie_gpu_graph_body body,void *context,
    lie_error *e) {
    const lie_gpu_graphs *previous=current_body;
    current_body=g;
    lie_status rc=body(context,e);
    current_body=previous;
    return rc;
}
static lie_status fail(lie_error *e, lie_status rc, const char *s) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",s);
    return rc;
}
static void *allocate(lie_gpu_graphs *g,size_t n) {
    return g->options.allocator.allocate ?
        g->options.allocator.allocate(g->options.allocator.context,n):malloc(n);
}
static void release(lie_gpu_graphs *g,void *p) {
    if(!p)return;
    if(g->options.allocator.release)g->options.allocator.release(g->options.allocator.context,p);
    else free(p);
}
static lie_status enter(lie_gpu_graphs *g,lie_error *e) {
    if(!g)return fail(e,LIE_INVALID,"Missing GPU graph owner");
    if(!pthread_equal(g->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"GPU graphs belong to another owner");
    if(g->busy)return fail(e,LIE_BACKEND_FAILED,"GPU graph callback reentry");
    g->busy=true;return LIE_OK;
}
static size_t hash(uint64_t key,size_t mask) {
    key^=key>>30;key*=UINT64_C(0xbf58476d1ce4e5b9);
    key^=key>>27;key*=UINT64_C(0x94d049bb133111eb);
    return (size_t)(key^(key>>31))&mask;
}
static size_t locate(graph_slot *slots,size_t capacity,uint64_t key,bool insert) {
    if(!capacity)return SIZE_MAX;
    size_t at=hash(key,capacity-1),deleted=SIZE_MAX;
    for(size_t n=0;n<capacity;++n,at=(at+1)&(capacity-1)) {
        if(slots[at].state==1&&slots[at].key==key)return at;
        if(slots[at].state==2&&deleted==SIZE_MAX)deleted=at;
        if(slots[at].state==0)return insert?(deleted==SIZE_MAX?at:deleted):SIZE_MAX;
    }
    return insert?deleted:SIZE_MAX;
}
static lie_status reserve(lie_gpu_graphs *g,uint64_t key,size_t *index,lie_error *e) {
    size_t found=locate(g->slots,g->capacity,key,false);
    if(found!=SIZE_MAX){*index=found;return LIE_OK;}
    size_t next=g->capacity?g->capacity:16;
    if(g->count>=next-next/4) {
        if(next>SIZE_MAX/2)return fail(e,LIE_RESOURCE_LIMIT,"GPU graph metadata overflow");
        next*=2;
    }
    if(next!=g->capacity||g->tombstones>g->capacity/4) {
        if(next>(SIZE_MAX-sizeof(*g))/sizeof(graph_slot))
            return fail(e,LIE_RESOURCE_LIMIT,"GPU graph metadata overflow");
        size_t bytes=next*sizeof(graph_slot);
        if(g->options.metadata_budget&&sizeof(*g)+bytes>g->options.metadata_budget)
            return fail(e,LIE_RESOURCE_LIMIT,"GPU graph metadata budget exceeded");
        graph_slot *slots=allocate(g,bytes);
        if(!slots)return fail(e,LIE_RESOURCE_LIMIT,"GPU graph metadata allocation failed");
        memset(slots,0,bytes);
        for(size_t i=0;i<g->capacity;++i)if(g->slots[i].state==1)
            slots[locate(slots,next,g->slots[i].key,true)]=g->slots[i];
        release(g,g->slots);g->slots=slots;g->capacity=next;g->tombstones=0;
    }
    found=locate(g->slots,g->capacity,key,true);
    if(found==SIZE_MAX)return fail(e,LIE_BACKEND_FAILED,"GPU graph metadata table is full");
    if(g->slots[found].state==2)--g->tombstones;
    g->slots[found]=(graph_slot){.key=key,.state=1};++g->count;*index=found;
    return LIE_OK;
}
lie_status lie_gpu_graphs_open(uint32_t device,void *stream,
    const lie_gpu_graph_operations *ops,const lie_gpu_graph_options *options,
    lie_gpu_graphs **out,lie_error *e) {
    if(!ops||!options||!out||*out||!ops->begin||!ops->end||!ops->instantiate||
       !ops->destroy_graph||!ops->destroy_executable||!ops->launch||!ops->drain||
       options->abi_version!=LIE_GPU_GRAPHS_ABI||options->struct_bytes!=sizeof(*options)||
       !!options->allocator.allocate!=!!options->allocator.release)
        return fail(e,LIE_INVALID,"Invalid GPU graph owner options");
    if(options->metadata_budget&&options->metadata_budget<sizeof(lie_gpu_graphs))
        return fail(e,LIE_RESOURCE_LIMIT,"GPU graph metadata budget exceeded");
    lie_gpu_graphs initial={.options=*options};
    lie_gpu_graphs *g=allocate(&initial,sizeof(*g));
    if(!g)return fail(e,LIE_RESOURCE_LIMIT,"GPU graph owner allocation failed");
    memset(g,0,sizeof(*g));g->ops=*ops;g->options=*options;g->device=device;
    g->stream=stream;g->creator=pthread_self();g->active=SIZE_MAX;*out=g;return LIE_OK;
}
static lie_status end_capture(lie_gpu_graphs *g,lie_error *e) {
    graph_slot *slot=&g->slots[g->active];bool ended=false;
    lie_status rc=g->ops.end(g->ops.context,&slot->graph,&ended,e);
    if(ended){g->capture_open=false;g->active=SIZE_MAX;}
    if(rc==LIE_OK&&!ended)return fail(e,LIE_BACKEND_FAILED,"GPU capture end remained open");
    return rc;
}
static lie_status destroy(lie_gpu_graphs *g,graph_slot *slot,lie_error *e) {
    lie_status rc=LIE_OK;
    if(slot->executable) {
        rc=g->ops.destroy_executable(g->ops.context,slot->executable,e);
        if(rc)return rc;
        slot->executable=NULL;
    }
    if(slot->graph) {
        rc=g->ops.destroy_graph(g->ops.context,slot->graph,e);
        if(rc)return rc;
        slot->graph=NULL;
    }
    return rc;
}
lie_status lie_gpu_graphs_run(lie_gpu_graphs *g,uint64_t key,bool graph,
    lie_gpu_graph_body body,void *context,bool synchronize,lie_error *e) {
    lie_status rc=enter(g,e);if(rc)return rc;
    if(!body||g->failed||g->closing||g->capture_open) {
        rc=fail(e,LIE_BACKEND_FAILED,"GPU graph owner cannot accept execution");goto done;
    }
    size_t index;rc=reserve(g,key,&index,e);if(rc)goto done;
    graph_slot *slot=&g->slots[index];
    if(graph&&slot->warmed) {
        if(!slot->executable) {
            rc=g->ops.begin(g->ops.context,e);if(rc)goto fault;
            g->capture_open=true;g->active=index;
            lie_status body_rc=run_body(g,body,context,e);
            rc=end_capture(g,e);
            if(rc||body_rc) {
                if(!g->capture_open) {
                    lie_error cleanup_error={0};lie_status cleanup=destroy(g,slot,&cleanup_error);
                    if(cleanup){if(e)*e=cleanup_error;rc=cleanup;}
                }
                if(!rc)rc=body_rc;
                goto fault;
            }
            if(!slot->graph){rc=fail(e,LIE_BACKEND_FAILED,"GPU capture returned no graph");goto fault;}
            rc=g->ops.instantiate(g->ops.context,slot->graph,&slot->executable,e);
            lie_error cleanup_error={0};
            lie_status cleanup=g->ops.destroy_graph(g->ops.context,slot->graph,&cleanup_error);
            if(!cleanup)slot->graph=NULL;
            else {if(e)*e=cleanup_error;rc=cleanup;}
            if(rc)goto fault;
            if(!slot->executable){rc=fail(e,LIE_BACKEND_FAILED,"GPU capture returned no executable");goto fault;}
        }
        g->pending=true;rc=g->ops.launch(g->ops.context,slot->executable,e);if(rc)goto fault;
    } else {
        g->pending=true;rc=run_body(g,body,context,e);if(rc)goto fault;
        slot->warmed=true;
    }
    if(synchronize){rc=g->ops.drain(g->ops.context,e);if(rc)goto fault;g->pending=false;}
    goto done;
fault:
    g->failed=true;
done:
    g->busy=false;return rc;
}
lie_status lie_gpu_graphs_contains(lie_gpu_graphs *g,uint64_t key,bool *out,lie_error *e) {
    lie_status rc=enter(g,e);if(rc)return rc;
    if(g->failed||g->closing)rc=fail(e,LIE_BACKEND_FAILED,"GPU graph owner cannot accept lookup");
    else if(!out)rc=fail(e,LIE_INVALID,"Missing GPU graph presence output");
    else {size_t i=locate(g->slots,g->capacity,key,false);*out=i!=SIZE_MAX&&g->slots[i].executable!=NULL;}
    g->busy=false;return rc;
}
lie_status lie_gpu_graphs_inspect(lie_gpu_graphs *g,lie_gpu_graph_info *out,lie_error *e) {
    lie_status rc=enter(g,e);if(rc)return rc;
    if(!out)rc=fail(e,LIE_INVALID,"Missing GPU graph status output");
    else {
        lie_gpu_graph_info info={.device=g->device,.stream=g->stream,.keys=g->count,
            .metadata_bytes=sizeof(*g)+g->capacity*sizeof(graph_slot),.capture_open=g->capture_open,
            .failed=g->failed,.closing=g->closing};
        for(size_t i=0;i<g->capacity;++i)if(g->slots[i].state==1) {
            info.warmed+=g->slots[i].warmed;info.executables+=g->slots[i].executable!=NULL;
            info.captured_graphs+=g->slots[i].graph!=NULL;
        }
        *out=info;
    }
    g->busy=false;return rc;
}
static lie_status invalidate(lie_gpu_graphs *g,lie_gpu_graph_key_filter filter,
    void *context,bool clear_warm,bool drain,lie_error *e) {
    if(g->capture_open) {
        lie_status rc=end_capture(g,e);if(rc)return rc;
    }
    if(drain) {
        lie_status rc=g->ops.drain(g->ops.context,e);if(rc)return rc;
        g->pending=false;
    }
    for(size_t i=0;i<g->capacity;++i)if(g->slots[i].state==1&&(!filter||filter(context,g->slots[i].key))) {
        lie_status rc=destroy(g,&g->slots[i],e);if(rc)return rc;
        if(clear_warm)g->slots[i].warmed=false;
        if(!g->slots[i].warmed){g->slots[i].state=2;--g->count;++g->tombstones;}
    }
    return LIE_OK;
}
lie_status lie_gpu_graphs_invalidate(lie_gpu_graphs *g,lie_gpu_graph_key_filter filter,
    void *context,bool clear_warm,bool drain,lie_error *e) {
    lie_status rc=enter(g,e);if(rc)return rc;
    rc=invalidate(g,filter,context,clear_warm,drain,e);if(rc)g->failed=true;
    g->busy=false;return rc;
}
lie_status lie_gpu_graphs_close(lie_gpu_graphs **out,lie_error *e) {
    if(!out||!*out)return fail(e,LIE_INVALID,"Missing GPU graph close owner");
    lie_gpu_graphs *g=*out;lie_status rc=enter(g,e);if(rc)return rc;g->closing=true;
    rc=invalidate(g,NULL,NULL,true,g->pending||g->capture_open,e);
    if(rc){g->failed=true;g->busy=false;return rc;}
    release(g,g->slots);lie_host_allocator a=g->options.allocator;
    if(a.release)a.release(a.context,g);else free(g);
    *out=NULL;return LIE_OK;
}
