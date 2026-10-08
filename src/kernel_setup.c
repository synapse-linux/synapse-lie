/* SPDX-License-Identifier: MIT */
/* Backend-neutral C17 setup ownership; no SDK, HTTP or model arithmetic. */
#include "lie/kernel_setup.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
typedef struct {const void *symbol;uint64_t value,parameter;uint32_t property,configured;} entry;
struct lie_kernel_setup {
    pthread_t creator;
    lie_kernel_setup_options options;
    entry *entries;
    uint32_t count,configured,failed,busy;
    lie_status last_status;
    uint64_t requests,hits,attempts,reserved;
};
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,uint64_t n,size_t a) {uintptr_t x=(uintptr_t)p;return x && !(x%a) && n<=SIZE_MAX && n<=UINTPTR_MAX-x;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {
    if(!a || !b || !n || !m)return 0;
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;
}
static int destination(lie_kernel_setup *p,const void *out,uint64_t n,size_t a) {
    return span(out,n,a) && !overlap(p,sizeof(*p),out,n) &&
        !overlap(p->entries,(uint64_t)p->options.max_entries*sizeof(entry),out,n);
}
static int error_destination(lie_error *e,const void *input,uint64_t ni,const void *out,uint64_t no) {
    return !e || (span(e,sizeof(*e),_Alignof(lie_error)) &&
        !overlap(e,sizeof(*e),input,ni) && !overlap(e,sizeof(*e),out,no));
}
static lie_status checked(lie_kernel_setup *p,uint32_t failed,lie_error *e) {
    if(e && !span(e,sizeof(*e),_Alignof(lie_error)))return LIE_INVALID;
    if(p && e && !destination(p,e,sizeof(*e),_Alignof(lie_error)))return LIE_INVALID;
    if(!p)return fail(e,LIE_INVALID,"Missing kernel setup owner");
    if(!pthread_equal(p->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Kernel setup belongs to another thread");
    if(p->busy)return fail(e,LIE_INVALID,"Kernel setup callback cannot reenter its owner");
    if(p->failed && !failed)return fail(e,LIE_BACKEND_FAILED,"Kernel setup owner is poisoned");
    return LIE_OK;
}
lie_status lie_kernel_setup_plan(const lie_kernel_setup_options *o,uint64_t *out,lie_error *e) {
    if(!error_destination(e,o,sizeof(*o),out,sizeof(*out)))return LIE_INVALID;
    if(!span(o,sizeof(*o),_Alignof(lie_kernel_setup_options)) || !span(out,sizeof(*out),_Alignof(uint64_t)) ||
       overlap(o,sizeof(*o),out,sizeof(*out)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->max_entries || o->max_entries>4096 || o->reserved)
        return fail(e,LIE_INVALID,"Invalid kernel setup metadata options");
    uint64_t bytes=sizeof(lie_kernel_setup)+(uint64_t)o->max_entries*sizeof(entry);
    if(bytes>SIZE_MAX || bytes>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Kernel setup metadata exceeds its envelope");
    *out=bytes;return LIE_OK;
}
lie_status lie_kernel_setup_create(const lie_kernel_setup_options *o,lie_kernel_setup **out,lie_error *e) {
    if(!error_destination(e,o,sizeof(*o),out,sizeof(*out)))return LIE_INVALID;
    if(!span(out,sizeof(*out),_Alignof(lie_kernel_setup *)) || *out || overlap(o,sizeof(*o),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid kernel setup owner destination");
    uint64_t bytes;lie_status r=lie_kernel_setup_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    lie_kernel_setup *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate kernel setup owner");
    p->creator=pthread_self();p->options=*o;p->reserved=bytes;p->failed=1;p->last_status=LIE_RESOURCE_LIMIT;*out=p;
    p->entries=calloc(o->max_entries,sizeof(*p->entries));
    if(!p->entries)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded kernel setup entries");
    p->failed=0;p->last_status=LIE_OK;return LIE_OK;
}
lie_status lie_kernel_setup_borrow(lie_kernel_setup *p,lie_kernel_setup **out,lie_error *e) {
    if(!error_destination(e,NULL,0,out,sizeof(*out)))return LIE_INVALID;
    lie_status r=checked(p,0,e);if(r!=LIE_OK)return r;
    if(!destination(p,out,sizeof(*out),_Alignof(lie_kernel_setup *)) || *out)
        return fail(e,LIE_INVALID,"Invalid kernel setup loan destination");
    *out=p;return LIE_OK;
}
lie_status lie_kernel_setup_require(lie_kernel_setup *p,const void *symbol,uint32_t property,uint64_t value,
    lie_kernel_setup_callback callback,void *context,lie_error *e) {
    lie_status r=checked(p,0,e);if(r!=LIE_OK)return r;
    if(!symbol || !callback || property!=LIE_KERNEL_SETUP_SHARED_LIMIT || !value)
        return fail(e,LIE_INVALID,"Invalid immutable kernel setup request");
    if(p->requests==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Kernel setup request counter exhausted");
    for(uint32_t i=0;i<p->count;++i) {entry *q=p->entries+i;
        if(q->symbol!=symbol || q->property!=property)continue;
        if(q->value!=value)return fail(e,LIE_INVALID,"Kernel setup property changed within its backend lifetime");
        if(!q->configured)return fail(e,LIE_BACKEND_FAILED,"Kernel setup entry retains a failed attempt");
        if(p->hits==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Kernel setup hit counter exhausted");
        ++p->requests;++p->hits;return LIE_OK;
    }
    if(p->count==p->options.max_entries || p->attempts==UINT64_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Kernel setup entry or attempt envelope exhausted");
    entry *q=p->entries+p->count++;*q=(entry){.symbol=symbol,.value=value,.parameter=value,.property=property};++p->requests;++p->attempts;
    p->busy=1;r=callback(context,symbol,property,value,e);p->busy=0;p->last_status=r;
    if(r!=LIE_OK) {p->failed=1;return r;}
    q->configured=1;++p->configured;return LIE_OK;
}
lie_status lie_kernel_setup_query(lie_kernel_setup *p,const void *symbol,uint32_t property,uint64_t parameter,
    lie_kernel_setup_query_callback callback,void *context,uint64_t *out,lie_error *e) {
    if(!error_destination(e,NULL,0,out,sizeof(*out)))return LIE_INVALID;
    lie_status r=checked(p,0,e);if(r!=LIE_OK)return r;
    if(!symbol || !callback || property!=LIE_KERNEL_SETUP_LAUNCH_CAPACITY ||
       !destination(p,out,sizeof(*out),_Alignof(uint64_t)))
        return fail(e,LIE_INVALID,"Invalid immutable kernel setup query");
    if(p->requests==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Kernel setup request counter exhausted");
    for(uint32_t i=0;i<p->count;++i) {entry *q=p->entries+i;
        if(q->symbol!=symbol || q->property!=property)continue;
        if(q->parameter!=parameter)return fail(e,LIE_INVALID,"Kernel query parameter changed within its backend lifetime");
        if(!q->configured)return fail(e,LIE_BACKEND_FAILED,"Kernel setup entry retains a failed attempt");
        if(p->hits==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Kernel setup hit counter exhausted");
        ++p->requests;++p->hits;*out=q->value;return LIE_OK;
    }
    if(p->count==p->options.max_entries || p->attempts==UINT64_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Kernel setup entry or attempt envelope exhausted");
    entry *q=p->entries+p->count++;*q=(entry){.symbol=symbol,.parameter=parameter,.property=property};
    ++p->requests;++p->attempts;uint64_t value=0;
    p->busy=1;r=callback(context,symbol,property,parameter,&value,e);p->busy=0;
    if(r==LIE_OK && !value)r=fail(e,LIE_BACKEND_FAILED,"Kernel query returned no launch capacity");
    p->last_status=r;
    if(r!=LIE_OK) {p->failed=1;return r;}
    q->value=value;q->configured=1;++p->configured;*out=value;return LIE_OK;
}
lie_status lie_kernel_setup_snapshot(lie_kernel_setup *p,lie_kernel_setup_status *out,lie_error *e) {
    if(!error_destination(e,NULL,0,out,sizeof(*out)))return LIE_INVALID;
    lie_status r=checked(p,1,e);if(r!=LIE_OK)return r;
    if(!destination(p,out,sizeof(*out),_Alignof(lie_kernel_setup_status)))return fail(e,LIE_INVALID,"Invalid kernel setup snapshot destination");
    *out=(lie_kernel_setup_status){.capacity=p->options.max_entries,.entries=p->count,.configured=p->configured,
        .failed=p->failed,.busy=p->busy,.last_status=p->last_status,.requests=p->requests,.hits=p->hits,.attempts=p->attempts,
        .owned_metadata_bytes=sizeof(*p)+(p->entries?(uint64_t)p->options.max_entries*sizeof(entry):0),.reserved_metadata_bytes=p->reserved};
    return LIE_OK;
}
lie_status lie_kernel_setup_close(lie_kernel_setup **out,lie_error *e) {
    if(!error_destination(e,NULL,0,out,sizeof(*out)))return LIE_INVALID;
    if(!span(out,sizeof(*out),_Alignof(lie_kernel_setup *)))return fail(e,LIE_INVALID,"Invalid kernel setup close destination");
    lie_kernel_setup *p=*out;if(!p)return LIE_OK;lie_status r=checked(p,1,e);if(r!=LIE_OK)return r;
    if(!destination(p,out,sizeof(*out),_Alignof(lie_kernel_setup *)))return fail(e,LIE_INVALID,"Kernel setup close aliases its owner");
    free(p->entries);free(p);*out=NULL;return LIE_OK;
}
