/* SPDX-License-Identifier: MIT */
#include "lie/gpu_resources.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct resource_node {
    void *address;
    size_t bytes;
    lie_gpu_resource_kind kind;
    struct resource_node *next;
} resource_node;
typedef struct resource_group {
    uint32_t order;
    resource_node *head, *tail;
    struct resource_group *next;
} resource_group;
struct lie_gpu_resources {
    lie_gpu_resource_operations ops;
    lie_gpu_resource_options options;
    lie_gpu_resource_info info;
    pthread_t creator;
    resource_group *groups;
    bool busy;
    uint32_t scopes;
};
static lie_status fail(lie_error *e,lie_status status,const char *s) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",s);
    return status;
}
static void *allocate(const lie_host_allocator *a,size_t bytes) {
    return a->allocate?a->allocate(a->context,bytes):malloc(bytes);
}
static void drop(const lie_host_allocator *a,void *p) {
    if(!p)return;
    if(a->release)a->release(a->context,p);else free(p);
}
static lie_status enter(lie_gpu_resources *r,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing GPU resource owner");
    if(!pthread_equal(r->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"GPU resources belong to another owner");
    if(r->busy)return fail(e,LIE_BACKEND_FAILED,"GPU resource callback reentry");
    r->busy=true;return LIE_OK;
}
static void refused(lie_gpu_resources *r) {
    if(r->info.failed_requests!=UINT64_MAX)++r->info.failed_requests;
}
static lie_status active(lie_gpu_resources *r,lie_error *e) {
    return r->info.failed||r->info.closing?
        fail(e,LIE_BACKEND_FAILED,"GPU resource owner cannot accept work"):LIE_OK;
}
lie_status lie_gpu_resources_open(uint32_t device,void *stream,
    const lie_gpu_resource_operations *ops,const lie_gpu_resource_options *options,
    lie_gpu_resources **out,lie_error *e) {
    if(!out||*out||!ops||!options||!ops->allocate||!ops->zero||!ops->release||!ops->drain||
       options->abi_version!=LIE_GPU_RESOURCES_ABI||options->struct_bytes!=sizeof(*options)||
       !!options->allocator.allocate!=!!options->allocator.release)
        return fail(e,LIE_INVALID,"Invalid GPU resource operations/options");
    if(options->metadata_budget&&options->metadata_budget<sizeof(lie_gpu_resources))
        return fail(e,LIE_RESOURCE_LIMIT,"GPU resource metadata budget exceeded");
    lie_gpu_resources *r=allocate(&options->allocator,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"GPU resource owner allocation failed");
    memset(r,0,sizeof(*r));r->ops=*ops;r->options=*options;r->creator=pthread_self();
    r->info.device=device;r->info.stream=stream;r->info.metadata_bytes=sizeof(*r);*out=r;
    return LIE_OK;
}
lie_status lie_gpu_resources_bind_stream(lie_gpu_resources *r,void *stream,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    rc=active(r,e);
    if(!rc&&r->info.stream&&r->info.stream!=stream)rc=fail(e,LIE_INVALID,"GPU resource stream binding differs");
    if(!rc)r->info.stream=stream;
    r->busy=false;return rc;
}
static bool request_valid(const lie_gpu_resource_request *q) {
    if(!q||q->kind<LIE_GPU_DEVICE||q->kind>LIE_GPU_BLAS)return false;
    if(q->kind==LIE_GPU_DEVICE||q->kind==LIE_GPU_PINNED) {
        if(!q->bytes)return false;
        return q->kind==LIE_GPU_DEVICE?q->flags==0:(q->flags&~LIE_GPU_RESOURCE_MAPPED)==0;
    }
    if(q->bytes||q->zero)return false;
    if(q->kind==LIE_GPU_STREAM)return (q->flags&~LIE_GPU_RESOURCE_NONBLOCKING)==0;
    return q->kind==LIE_GPU_BLAS?q->flags==0:(q->flags&~LIE_GPU_RESOURCE_DISABLE_TIMING)==0;
}
static void account(lie_gpu_resources *r,const resource_node *n,bool add) {
    uint64_t *bytes=n->kind==LIE_GPU_DEVICE?&r->info.device_bytes:
        n->kind==LIE_GPU_PINNED?&r->info.pinned_bytes:NULL;
    if(bytes){if(add)*bytes+=n->bytes;else *bytes-=n->bytes;}
    if(add)++r->info.resources;else --r->info.resources;
}
static lie_status take(lie_gpu_resources *r,const lie_gpu_resource_request *q,void **out,lie_error *e) {
    lie_status rc=active(r,e);if(rc)return rc;
    if(!out||!request_valid(q))return fail(e,LIE_INVALID,"Invalid GPU resource request");
    uint64_t current=q->kind==LIE_GPU_DEVICE?r->info.device_bytes:r->info.pinned_bytes;
    uint64_t budget=q->kind==LIE_GPU_DEVICE?r->options.device_budget:r->options.pinned_budget;
    if(q->bytes&&(q->bytes>UINT64_MAX-current||(budget&&(current>budget||q->bytes>budget-current))))
        return fail(e,LIE_RESOURCE_LIMIT,"GPU resource byte budget exceeded");
    resource_group **link=&r->groups;
    while(*link&&(*link)->order<q->release_order)link=&(*link)->next;
    resource_group *group=*link;
    bool create=!group||group->order!=q->release_order;
    size_t bytes=sizeof(resource_node)+(create?sizeof(resource_group):0);
    if(bytes>SIZE_MAX-r->info.metadata_bytes||
       (r->options.metadata_budget&&bytes>r->options.metadata_budget-r->info.metadata_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"GPU resource metadata budget exceeded");
    resource_node *n=allocate(&r->options.allocator,sizeof(*n));
    if(!n)return fail(e,LIE_RESOURCE_LIMIT,"GPU resource node allocation failed");
    if(create) {
        group=allocate(&r->options.allocator,sizeof(*group));
        if(!group){drop(&r->options.allocator,n);return fail(e,LIE_RESOURCE_LIMIT,"GPU resource group allocation failed");}
        *group=(resource_group){.order=q->release_order};
    }
    *n=(resource_node){.bytes=q->bytes,.kind=q->kind};
    rc=r->ops.allocate(r->ops.context,q,&n->address,e);
    if(n->address) {
        if(create){group->next=*link;*link=group;r->info.metadata_bytes+=sizeof(*group);}
        if(group->tail)group->tail->next=n;else group->head=n;
        group->tail=n;r->info.metadata_bytes+=sizeof(*n);account(r,n,true);
    } else {
        if(create)drop(&r->options.allocator,group);
        drop(&r->options.allocator,n);
        if(!rc)rc=fail(e,LIE_BACKEND_FAILED,"GPU allocation returned no resource");
        r->info.failed=true;return rc;
    }
    if(!rc&&q->zero)rc=r->ops.zero(r->ops.context,q->kind,n->address,q->bytes,NULL,false,e);
    if(rc){r->info.failed=true;return rc;}
    *out=n->address;return LIE_OK;
}
lie_status lie_gpu_resources_take(lie_gpu_resources *r,const lie_gpu_resource_request *q,void **out,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    rc=take(r,q,out,e);if(rc)refused(r);r->busy=false;return rc;
}
lie_status lie_gpu_resources_array(lie_gpu_resources *r,size_t count,size_t element,
    uint32_t order,void **out,size_t *actual,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    size_t n=count?count:1;
    if(!element||n>SIZE_MAX/element)rc=fail(e,LIE_RESOURCE_LIMIT,"GPU element byte count overflow");
    else {
        lie_gpu_resource_request q={.kind=LIE_GPU_DEVICE,.bytes=n*element,.release_order=order,.zero=true};
        rc=take(r,&q,out,e);if(!rc&&actual)*actual=q.bytes;
    }
    if(rc)refused(r);
    r->busy=false;return rc;
}
static resource_node *find_span(lie_gpu_resources *r,lie_gpu_resource_kind kind,
    const void *address,size_t bytes) {
    const uintptr_t start=(uintptr_t)address;
    if(!start||!bytes||start>UINTPTR_MAX-bytes)return NULL;
    for(resource_group *g=r->groups;g;g=g->next)for(resource_node *n=g->head;n;n=n->next)
        if(n->kind==kind&&start>=(uintptr_t)n->address&&
           start-(uintptr_t)n->address<=n->bytes&&
           bytes<=n->bytes-(start-(uintptr_t)n->address))return n;
    return NULL;
}
lie_status lie_gpu_resources_validate_span(lie_gpu_resources *r,
    lie_gpu_resource_kind kind,const void *address,size_t bytes,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    rc=active(r,e);
    if(!rc&&((kind!=LIE_GPU_DEVICE&&kind!=LIE_GPU_PINNED)||
       !find_span(r,kind,address,bytes)))
        rc=fail(e,LIE_INVALID,"GPU span is outside owned storage");
    r->busy=false;return rc;
}
static lie_status zero(lie_gpu_resources *r,void *address,size_t bytes,void *stream,bool asynchronous,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;rc=active(r,e);if(rc)goto done;
    if(asynchronous&&stream!=r->info.stream){rc=fail(e,LIE_INVALID,"GPU zero queue binding differs");goto done;}
    resource_node *found=NULL;
    for(resource_group *g=r->groups;g&&!found;g=g->next)for(resource_node *n=g->head;n;n=n->next)
        if((n->kind==LIE_GPU_DEVICE||n->kind==LIE_GPU_PINNED)&&
           (uintptr_t)address>=(uintptr_t)n->address&&
           (uintptr_t)address-(uintptr_t)n->address<=n->bytes&&
           bytes<=n->bytes-((uintptr_t)address-(uintptr_t)n->address)){found=n;break;}
    if(!found)rc=fail(e,LIE_INVALID,"GPU zero span is outside owned storage");
    else {rc=r->ops.zero(r->ops.context,found->kind,address,bytes,stream,asynchronous,e);if(rc)r->info.failed=true;}
done:
    r->busy=false;return rc;
}
lie_status lie_gpu_resources_zero(lie_gpu_resources *r,void *p,size_t bytes,lie_error *e) {
    return zero(r,p,bytes,NULL,false,e);
}
lie_status lie_gpu_resources_zero_async(lie_gpu_resources *r,void *p,size_t bytes,void *stream,lie_error *e) {
    return zero(r,p,bytes,stream,true,e);
}
static lie_status drain(lie_gpu_resources *r,lie_error *e) {
    lie_status rc=r->ops.drain(r->ops.context,r->info.stream,e);
    if(rc)r->info.failed=true;
    return rc;
}
lie_status lie_gpu_resources_synchronize(lie_gpu_resources *r,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    rc=active(r,e);if(!rc)rc=drain(r,e);
    r->busy=false;return rc;
}
lie_status lie_gpu_resources_begin_scope(lie_gpu_resources *r,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;rc=active(r,e);
    if(!rc&&r->scopes==UINT32_MAX)rc=fail(e,LIE_RESOURCE_LIMIT,"GPU resource scope count overflow");
    if(!rc)++r->scopes;
    r->busy=false;return rc;
}
lie_status lie_gpu_resources_end_scope(lie_gpu_resources *r,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    if(!r->scopes)rc=fail(e,LIE_INVALID,"GPU resource scope is not active");
    else --r->scopes;
    r->busy=false;return rc;
}
lie_status lie_gpu_resources_bind_blas(lie_gpu_resources *r,void *handle,
    lie_gpu_blas_binding binding,void *context,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    rc=active(r,e);if(rc)goto done;
    bool found=false;
    for(resource_group *g=r->groups;g&&!found;g=g->next)
        for(resource_node *n=g->head;n;n=n->next)
            if(n->kind==LIE_GPU_BLAS&&n->address==handle){found=true;break;}
    if(!found||!binding)rc=fail(e,LIE_INVALID,"BLAS binding handle is not owned");
    else {rc=binding(context,handle,r->info.stream,e);if(rc)r->info.failed=true;}
done:
    r->busy=false;return rc;
}
static lie_status release(lie_gpu_resources *r,resource_group *group,
    resource_node *previous,resource_node *n,lie_error *e) {
    lie_status rc=r->ops.release(r->ops.context,n->kind,n->address,e);
    if(rc){r->info.failed=true;return rc;}
    if(previous)previous->next=n->next;else group->head=n->next;
    if(group->tail==n)group->tail=previous;
    if(n->kind==LIE_GPU_STREAM&&n->address==r->info.stream)r->info.stream=NULL;
    account(r,n,false);r->info.metadata_bytes-=sizeof(*n);drop(&r->options.allocator,n);return LIE_OK;
}
lie_status lie_gpu_resources_release(lie_gpu_resources *r,void *address,bool synchronize,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    if(!address)goto done;
    if(r->scopes){rc=fail(e,LIE_INVALID,"GPU resources are still borrowed by a scope");goto done;}
    resource_group *group=r->groups;resource_node *n=NULL,*previous=NULL;
    for(;group;group=group->next) {
        previous=NULL;
        for(n=group->head;n&&n->address!=address;n=n->next)previous=n;
        if(n)break;
    }
    if(!n){rc=fail(e,LIE_INVALID,"GPU release address is not owned");goto done;}
    if(synchronize){rc=drain(r,e);if(rc)goto done;}
    rc=release(r,group,previous,n,e);
done:
    r->busy=false;return rc;
}
lie_status lie_gpu_resources_inspect(lie_gpu_resources *r,lie_gpu_resource_info *out,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    if(!out)rc=fail(e,LIE_INVALID,"Missing GPU resource status output");else *out=r->info;
    r->busy=false;return rc;
}
static lie_status prepare_close(lie_gpu_resources *r,lie_error *e) {
    if(r->scopes)return fail(e,LIE_INVALID,"GPU resources are still borrowed by a scope");
    r->info.closing=true;
    if(r->info.drained||!r->info.resources)return LIE_OK;
    lie_status rc=drain(r,e);if(!rc)r->info.drained=true;return rc;
}
lie_status lie_gpu_resources_prepare_close(lie_gpu_resources *r,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;rc=prepare_close(r,e);r->busy=false;return rc;
}
lie_status lie_gpu_resources_close(lie_gpu_resources **out,lie_error *e) {
    if(!out||!*out)return fail(e,LIE_INVALID,"Missing GPU resource close owner");
    lie_gpu_resources *r=*out;lie_status rc=enter(r,e);if(rc)return rc;
    rc=prepare_close(r,e);if(rc)goto done;
    while(r->groups) {
        resource_group *group=r->groups;
        while(group->head){rc=release(r,group,NULL,group->head,e);if(rc)goto done;}
        r->groups=group->next;r->info.metadata_bytes-=sizeof(*group);drop(&r->options.allocator,group);
    }
    lie_host_allocator allocator=r->options.allocator;drop(&allocator,r);*out=NULL;return LIE_OK;
done:
    r->busy=false;return rc;
}
