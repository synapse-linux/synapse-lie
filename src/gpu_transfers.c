/* SPDX-License-Identifier: MIT */
#include "lie/gpu_transfers.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct staging {
    struct staging *next;
    size_t bytes;
    max_align_t alignment;
    unsigned char data[];
} staging;
struct lie_gpu_transfers {
    lie_gpu_transfer_operations ops;
    lie_gpu_transfer_options options;
    lie_gpu_transfer_info info;
    pthread_t creator;
    staging *buffers;
    bool busy;
};
static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static void *allocate(const lie_host_allocator *a,size_t n) {
    return a->allocate?a->allocate(a->context,n):malloc(n);
}
static void drop(const lie_host_allocator *a,void *p) {
    if(a->release)a->release(a->context,p);else free(p);
}
static lie_status enter(lie_gpu_transfers *t,lie_error *e) {
    if(!t)return fail(e,LIE_INVALID,"Missing GPU transfer owner");
    if(!pthread_equal(t->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"GPU transfers belong to another owner");
    if(t->busy)return fail(e,LIE_BACKEND_FAILED,"GPU transfer callback reentry");
    t->busy=true;return LIE_OK;
}
static lie_status active(lie_gpu_transfers *t,lie_error *e) {
    return t->info.failed?fail(e,LIE_BACKEND_FAILED,"GPU transfer owner cannot accept work"):LIE_OK;
}
lie_status lie_gpu_transfers_open(void *stream,const lie_gpu_transfer_operations *ops,
    const lie_gpu_transfer_options *options,lie_gpu_transfers **out,lie_error *e) {
    if(!out||*out||!ops||!ops->copy||!ops->drain||!options||
       options->abi_version!=LIE_GPU_TRANSFERS_ABI||options->struct_bytes!=sizeof(*options)||
       !!options->allocator.allocate!=!!options->allocator.release)
        return fail(e,LIE_INVALID,"Invalid GPU transfer operations/options");
    lie_gpu_transfers *t=allocate(&options->allocator,sizeof(*t));
    if(!t)return fail(e,LIE_RESOURCE_LIMIT,"GPU transfer metadata allocation failed");
    memset(t,0,sizeof(*t));t->ops=*ops;t->options=*options;t->creator=pthread_self();
    t->info.stream=stream;*out=t;return LIE_OK;
}
lie_status lie_gpu_transfers_stage(lie_gpu_transfers *t,size_t bytes,void **out,lie_error *e) {
    lie_status rc=enter(t,e);if(rc)return rc;rc=active(t,e);if(rc)goto done;
    if(!out||!bytes){rc=fail(e,LIE_INVALID,"Invalid GPU staging output/size");goto done;}
    if(bytes>SIZE_MAX-sizeof(staging)||bytes>SIZE_MAX-t->info.staging_bytes||
       (t->options.staging_budget&&(t->info.staging_bytes>t->options.staging_budget||
        bytes>t->options.staging_budget-t->info.staging_bytes))) {
        rc=fail(e,LIE_RESOURCE_LIMIT,"GPU transfer staging budget/size exceeded");goto done;
    }
    staging *s=allocate(&t->options.allocator,sizeof(*s)+bytes);
    if(!s){rc=fail(e,LIE_RESOURCE_LIMIT,"GPU transfer staging allocation failed");goto done;}
    s->next=t->buffers;s->bytes=bytes;t->buffers=s;
    t->info.staging_bytes+=bytes;++t->info.staging_buffers;*out=s->data;
done:
    t->busy=false;return rc;
}
static int span(lie_gpu_transfers *t,const void *p,size_t bytes) {
    for(staging *s=t->buffers;s;s=s->next)
        if((uintptr_t)p>=(uintptr_t)s->data&&
           (uintptr_t)p-(uintptr_t)s->data<=s->bytes)
            return bytes<=s->bytes-((uintptr_t)p-(uintptr_t)s->data)?1:-1;
    return 0;
}
lie_status lie_gpu_transfers_copy(lie_gpu_transfers *t,void *dst,const void *src,size_t bytes,
    lie_gpu_transfer_direction direction,lie_error *e) {
    lie_status rc=enter(t,e);if(rc)return rc;rc=active(t,e);if(rc)goto done;
    int owned=span(t,direction==LIE_GPU_UPLOAD?src:dst,bytes);
    if(!dst||!src||!bytes||(direction!=LIE_GPU_UPLOAD&&direction!=LIE_GPU_READBACK)||
       owned<0||(direction==LIE_GPU_READBACK&&!owned)) {
        rc=fail(e,LIE_INVALID,"Invalid GPU transfer direction/staged span");goto done;
    }
    t->info.pending=true;
    rc=t->ops.copy(t->ops.context,dst,src,bytes,direction,t->info.stream,e);
    if(rc)t->info.failed=true;
done:
    t->busy=false;return rc;
}
static lie_status drain(lie_gpu_transfers *t,lie_error *e) {
    lie_status rc=t->ops.drain(t->ops.context,t->info.stream,e);
    if(rc)t->info.failed=true;else t->info.pending=false;
    return rc;
}
lie_status lie_gpu_transfers_drain(lie_gpu_transfers *t,lie_error *e) {
    lie_status rc=enter(t,e);if(rc)return rc;
    rc=drain(t,e);t->busy=false;return rc;
}
lie_status lie_gpu_transfers_prepare_release(lie_gpu_transfers *t,
    lie_gpu_resources *memory,lie_error *e) {
    lie_status rc=enter(t,e);if(rc)return rc;
    lie_gpu_resource_info info;
    rc=lie_gpu_resources_inspect(memory,&info,e);if(rc)goto done;
    if(info.stream!=t->info.stream){rc=fail(e,LIE_INVALID,"GPU transfer retirement queue differs");goto done;}
    rc=lie_gpu_resources_prepare_close(memory,e);
    if(rc) {
        lie_gpu_resource_info failure;
        if(lie_gpu_resources_inspect(memory,&failure,NULL)==LIE_OK&&failure.failed)t->info.failed=true;
    } else if((info.drained||!info.resources)&&t->info.pending)rc=drain(t,e);
    else t->info.pending=false;
done:
    t->busy=false;return rc;
}
lie_status lie_gpu_transfers_release(lie_gpu_transfers *t,void *p,lie_error *e) {
    lie_status rc=enter(t,e);if(rc)return rc;
    if(t->info.pending){rc=fail(e,LIE_BACKEND_FAILED,"GPU staging is still queued");goto done;}
    staging **link=&t->buffers;
    while(*link&&(*link)->data!=p)link=&(*link)->next;
    if(!*link){rc=fail(e,LIE_INVALID,"GPU staging address is not owned");goto done;}
    staging *s=*link;*link=s->next;t->info.staging_bytes-=s->bytes;--t->info.staging_buffers;
    drop(&t->options.allocator,s);
done:
    t->busy=false;return rc;
}
lie_status lie_gpu_transfers_inspect(lie_gpu_transfers *t,lie_gpu_transfer_info *out,lie_error *e) {
    lie_status rc=enter(t,e);if(rc)return rc;
    if(!out)rc=fail(e,LIE_INVALID,"Missing GPU transfer status output");else *out=t->info;
    t->busy=false;return rc;
}
lie_status lie_gpu_transfers_close(lie_gpu_transfers **out,lie_error *e) {
    if(!out||!*out)return fail(e,LIE_INVALID,"Missing GPU transfer close owner");
    lie_gpu_transfers *t=*out;lie_status rc=enter(t,e);if(rc)return rc;
    if(t->info.pending){rc=drain(t,e);if(rc){t->busy=false;return rc;}}
    while(t->buffers){staging *s=t->buffers;t->buffers=s->next;drop(&t->options.allocator,s);}
    lie_host_allocator allocator=t->options.allocator;drop(&allocator,t);*out=NULL;return LIE_OK;
}
