/* SPDX-License-Identifier: MIT */
#include "json_float.h"
#include "json_float_shim/pycore_pystate.h"
#include <fenv.h>
#include <pthread.h>
typedef union float_allocation float_allocation;
union float_allocation {
    max_align_t alignment;
    struct {float_allocation *previous,*next;size_t bytes;} allocation;
};
typedef struct {
    PyInterpreterState interpreter;
    pthread_t owner;
    float_allocation *allocations;
    size_t ceiling,live,peak;
    unsigned error,busy;
} float_owner;
static _Thread_local float_owner *current;
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
size_t lie_json_float_storage(void) {return sizeof(float_owner);}
lie_status lie_json_float_init(void *storage,size_t ceiling,lie_error *e) {
    if(!storage || (uintptr_t)storage%_Alignof(float_owner) || !ceiling)
        return fail(e,LIE_INVALID,"Invalid original JSON float admission");
    float_owner *p=storage;memset(p,0,sizeof(*p));p->owner=pthread_self();p->ceiling=ceiling;
    p->interpreter.dtoa.preallocated_next=p->interpreter.dtoa.preallocated;
    return LIE_OK;
}
PyInterpreterState *lie_json_float_current_state(void) {
    if(!current)abort();
    return &current->interpreter;
}
void lie_json_float_runtime_error(void) {if(!current)abort();current->error=1;}
void *lie_json_float_malloc(size_t n) {
    float_owner *p=current;if(!p)abort();
    if(n>SIZE_MAX-sizeof(float_allocation) || n+sizeof(float_allocation)>p->ceiling-p->live) {
        p->error=1;return NULL;
    }
    size_t bytes=n+sizeof(float_allocation);float_allocation *a=malloc(bytes);
    if(!a){p->error=1;return NULL;}
    a->allocation.previous=NULL;a->allocation.next=p->allocations;a->allocation.bytes=bytes;
    if(p->allocations)p->allocations->allocation.previous=a;
    p->allocations=a;p->live+=bytes;if(p->live>p->peak)p->peak=p->live;
    return a+1;
}
void lie_json_float_free(void *value) {
    if(!value)return;
    float_owner *p=current;if(!p)abort();float_allocation *a=p->allocations;
    while(a && (void *)(a+1)!=value)a=a->allocation.next;
    if(!a)abort();
    if(a->allocation.previous)a->allocation.previous->allocation.next=a->allocation.next;
    else p->allocations=a->allocation.next;
    if(a->allocation.next)a->allocation.next->allocation.previous=a->allocation.previous;
    p->live-=a->allocation.bytes;free(a);
}
lie_status lie_json_float_format(void *storage,const char *number,char *out,size_t capacity,size_t *length,double *value,lie_error *e) {
    float_owner *p=storage;
    if(!p || !number || !out || !length || !capacity || p->busy || current)
        return fail(e,LIE_INVALID,"Invalid or reentered original JSON float conversion");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original JSON float belongs to another thread");
    if(fegetround()!=FE_TONEAREST)return fail(e,LIE_UNSUPPORTED,"Original JSON float requires round to nearest, ties to even");
    p->busy=1;p->error=0;current=p;double d;char *end=NULL,*owned=NULL;const char *text=NULL;
    lie_status result=LIE_OK;
    if(!strcmp(number,"NaN"))d=NAN;
    else if(!strcmp(number,"Infinity"))d=INFINITY;
    else if(!strcmp(number,"-Infinity"))d=-INFINITY;
    else {
        errno=0;d=_Py_dg_strtod(number,&end);
        if(errno==ENOMEM || p->error)result=fail(e,LIE_RESOURCE_LIMIT,"Original JSON float scratch ceiling exceeded");
        else if(!end || *end)result=fail(e,LIE_INVALID,"Invalid original JSON float literal");
    }
    if(result==LIE_OK) {
        /* Original Modules/_json.c encoder_encode_float handles these first. */
        if(isnan(d))text="NaN";
        else if(isinf(d))text=d>0?"Infinity":"-Infinity";
        else {owned=PyOS_double_to_string(d,'r',0,Py_DTSF_ADD_DOT_0,NULL);text=owned;}
        if(!text || p->error)result=fail(e,LIE_RESOURCE_LIMIT,"Original JSON float repr allocation failed");
        else {
            size_t n=strlen(text);
            if(n>=capacity)result=fail(e,LIE_RESOURCE_LIMIT,"Original JSON float output ceiling exceeded");
            else {memcpy(out,text,n+1);*length=n;if(value)*value=d;}
        }
    }
    PyMem_Free(owned);current=NULL;p->busy=0;return result;
}
size_t lie_json_float_peak(void *storage) {return ((float_owner *)storage)->peak;}
void lie_json_float_close(void *storage) {
    float_owner *p=storage;if(!p)return;
    if(p->busy || !pthread_equal(p->owner,pthread_self()))abort();
    while(p->allocations){float_allocation *a=p->allocations;p->allocations=a->allocation.next;free(a);}
    p->live=0;p->interpreter.dtoa=(struct _dtoa_state){0};
}
