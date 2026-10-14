/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* ReadAhead._read/take CUDA flow at TensorFold
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Frozen LICENSE/NOTICE retained.
 * C17 ownership and checked resource operations are first-party MIT. */
#include "lie/cuda_weight_ahead.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
typedef struct {void *data;size_t bytes;uint32_t made,discarded;} cut;
typedef struct {
    lie_cuda_weight_ahead *owner;void *raw;size_t bytes;
    cudaEvent_t uploaded;uint32_t count,issued,recorded,source_retired;
    cut tensors[];
} packet;
struct lie_cuda_weight_ahead {
    pthread_t owner;pthread_mutex_t mutex;int device;
    cudaStream_t side,compute;uint32_t packets,side_borrowed;
    lie_cuda_weight_ahead_allocator allocator;lie_weight_ahead_backend operations;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static lie_status result(cudaError_t c,lie_error *e) {
    if(c==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA read-ahead operation failed: %s",cudaGetErrorString(c));
    return LIE_BACKEND_FAILED;
}
static lie_status creator(lie_cuda_weight_ahead *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing CUDA read-ahead backend");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA read-ahead belongs to another creator");
    int device;lie_status s=result(cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
    return device==p->device?LIE_OK:fail(e,LIE_WRONG_OWNER,"CUDA read-ahead belongs to another device");
}
static lie_status enter(lie_cuda_weight_ahead *p,int *saved,lie_error *e) {
    lie_status s=result(cudaGetDevice(saved),e);if(s!=LIE_OK)return s;
    return *saved==p->device?LIE_OK:result(cudaSetDevice(p->device),e);
}
static lie_status leave(lie_cuda_weight_ahead *p,int saved,lie_status s,lie_error *e) {
    if(saved!=p->device) {lie_error restore={0};lie_status r=result(cudaSetDevice(saved),&restore);
        if(s==LIE_OK && r!=LIE_OK) {if(e)*e=restore;return r;}}
    return s;
}
static lie_status plan(void *context,size_t bytes,uint32_t count,uint64_t cut_bytes,uint64_t *out,lie_error *e) {
    lie_cuda_weight_ahead *p=context;
    if(!out || !count || count>1048576)return fail(e,LIE_INVALID,"Invalid CUDA read-ahead packet plan");
    uint64_t metadata=sizeof(packet)+(uint64_t)count*sizeof(cut),resident;
    if(metadata>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"CUDA read-ahead packet metadata exceeds address space");
    lie_status s=p->allocator.plan(p->allocator.context,bytes,count,cut_bytes,&resident,e);if(s!=LIE_OK)return s;
    if(cut_bytes>UINT64_MAX-bytes || resident<bytes+cut_bytes || resident>UINT64_MAX-metadata)
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA read-ahead allocator envelope is incomplete or overflows");
    *out=resident+metadata;return LIE_OK;
}
lie_status lie_cuda_weight_ahead_packet_storage(uint32_t count,uint64_t *out,lie_error *e) {
    if(!out || !count || count>1048576)return fail(e,LIE_INVALID,"Invalid CUDA read-ahead packet metadata plan");
    *out=sizeof(packet)+(uint64_t)count*sizeof(cut);return LIE_OK;
}
static lie_status open_packet(void *context,const void *host,size_t bytes,uint32_t count,void **out,lie_error *e) {
    lie_cuda_weight_ahead *p=context;
    if(!out || *out || !count || count>1048576 || (bytes && !host))
        return fail(e,LIE_INVALID,"Invalid CUDA read-ahead upload");
    packet *r=calloc(1,sizeof(*r)+(size_t)count*sizeof(cut));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA read-ahead packet");
    r->owner=p;r->bytes=bytes;r->count=count;
    pthread_mutex_lock(&p->mutex);
    if(p->packets==UINT32_MAX) {pthread_mutex_unlock(&p->mutex);free(r);return fail(e,LIE_RESOURCE_LIMIT,"CUDA read-ahead packet counter exhausted");}
    ++p->packets;pthread_mutex_unlock(&p->mutex);*out=r;
    int saved;lie_status s=enter(p,&saved,e);if(s!=LIE_OK)return s;
    pthread_mutex_lock(&p->mutex);
    if(!p->side)s=result(cudaStreamCreateWithFlags(&p->side,cudaStreamNonBlocking),e);
    pthread_mutex_unlock(&p->mutex);
    if(s==LIE_OK && bytes) {
        r->issued=1;s=p->allocator.allocate(p->allocator.context,bytes,(void*)p->side,&r->raw,e);
        if(s==LIE_OK && !r->raw)s=fail(e,LIE_BACKEND_FAILED,"CUDA read-ahead allocator returned an empty raw extent");
        if(s==LIE_OK)s=result(cudaMemcpyAsync(r->raw,host,bytes,cudaMemcpyHostToDevice,p->side),e);
    }
    return leave(p,saved,s,e);
}
static lie_status clone_cut(void *context,void *opaque,uint32_t ordinal,size_t offset,size_t bytes,lie_error *e) {
    lie_cuda_weight_ahead *p=context;packet *r=opaque;
    if(!r || r->owner!=p || ordinal>=r->count || r->tensors[ordinal].made || offset>r->bytes || bytes>r->bytes-offset)
        return fail(e,LIE_INVALID,"Invalid CUDA read-ahead tensor cut");
    int saved;lie_status s=enter(p,&saved,e);if(s!=LIE_OK)return s;
    cut *t=r->tensors+ordinal;t->made=1;t->bytes=bytes;
    if(bytes) {
        r->issued=1;s=p->allocator.allocate(p->allocator.context,bytes,(void*)p->side,&t->data,e);
        if(s==LIE_OK && !t->data)s=fail(e,LIE_BACKEND_FAILED,"CUDA read-ahead allocator returned an empty cut extent");
        if(s==LIE_OK)s=result(cudaMemcpyAsync(t->data,(unsigned char*)r->raw+offset,bytes,cudaMemcpyDeviceToDevice,p->side),e);
    }
    return leave(p,saved,s,e);
}
static lie_status record(void *context,void *opaque,lie_error *e) {
    lie_cuda_weight_ahead *p=context;packet *r=opaque;
    if(!r || r->owner!=p || r->uploaded)return fail(e,LIE_INVALID,"Invalid CUDA read-ahead upload event");
    int saved;lie_status s=enter(p,&saved,e);if(s!=LIE_OK)return s;
    s=result(cudaEventCreateWithFlags(&r->uploaded,cudaEventDisableTiming),e);
    if(s==LIE_OK) {r->issued=1;s=result(cudaEventRecord(r->uploaded,p->side),e);if(s==LIE_OK)r->recorded=1;}
    return leave(p,saved,s,e);
}
static lie_status view(void *context,void *opaque,uint32_t ordinal,const void **out,size_t *bytes,lie_error *e) {
    lie_cuda_weight_ahead *p=context;lie_status s=creator(p,e);if(s!=LIE_OK)return s;packet *r=opaque;
    if(!r || r->owner!=p || !out || !bytes || ordinal>=r->count || !r->recorded ||
       !r->tensors[ordinal].made || r->tensors[ordinal].discarded)
        return fail(e,LIE_INVALID,"Invalid CUDA read-ahead consumer view");
    s=result(cudaStreamWaitEvent(p->compute,r->uploaded,0),e);if(s!=LIE_OK)return s;
    if(p->allocator.record_stream && r->tensors[ordinal].bytes) {
        s=p->allocator.record_stream(p->allocator.context,r->tensors[ordinal].data,
            r->tensors[ordinal].bytes,(void*)p->compute,e);if(s!=LIE_OK)return s;
    }
    *out=r->tensors[ordinal].data;*bytes=r->tensors[ordinal].bytes;return LIE_OK;
}
static lie_status source_done(void *context,void *opaque,uint32_t wait,uint32_t *ready,lie_error *e) {
    lie_cuda_weight_ahead *p=context;lie_status s=creator(p,e);if(s!=LIE_OK)return s;packet *r=opaque;
    if(!r || r->owner!=p || !ready || wait>1)return fail(e,LIE_INVALID,"Invalid CUDA read-ahead source retirement");
    *ready=r->source_retired;if(r->source_retired)return LIE_OK;
    if(r->issued) {
        cudaError_t code=r->recorded?(wait?cudaEventSynchronize(r->uploaded):cudaEventQuery(r->uploaded)):
            (wait?cudaStreamSynchronize(p->side):cudaStreamQuery(p->side));
        if(code==cudaErrorNotReady && !wait)return LIE_OK;
        s=result(code,e);if(s!=LIE_OK)return s;
    }
    if(r->raw) {
        s=p->allocator.retire(p->allocator.context,&r->raw,r->bytes,(void*)p->side,e);if(s!=LIE_OK)return s;
        if(r->raw)return fail(e,LIE_BACKEND_FAILED,"CUDA read-ahead raw retirement retained a successful allocation");
    }
    r->source_retired=1;*ready=1;return LIE_OK;
}
static lie_status discard(void *context,void *opaque,uint32_t ordinal,lie_error *e) {
    lie_cuda_weight_ahead *p=context;lie_status s=creator(p,e);if(s!=LIE_OK)return s;packet *r=opaque;
    if(!r || r->owner!=p || ordinal>=r->count)return fail(e,LIE_INVALID,"Invalid CUDA read-ahead cut retirement");
    cut *t=r->tensors+ordinal;if(t->discarded)return LIE_OK;
    if(t->data) {
        s=p->allocator.retire(p->allocator.context,&t->data,t->bytes,(void*)p->side,e);if(s!=LIE_OK)return s;
        if(t->data)return fail(e,LIE_BACKEND_FAILED,"CUDA read-ahead cut retirement retained a successful allocation");
    }
    t->discarded=1;return LIE_OK;
}
static lie_status retire(void *context,void **opaque,lie_error *e) {
    lie_cuda_weight_ahead *p=context;lie_status s=creator(p,e);if(s!=LIE_OK)return s;
    if(!opaque)return fail(e,LIE_INVALID,"Missing CUDA read-ahead packet handle");
    packet *r=*opaque;
    if(!r)return LIE_OK;
    if(r->owner!=p || !r->source_retired)return fail(e,LIE_INVALID,"CUDA read-ahead source has not actually retired");
    for(uint32_t i=0;i<r->count;++i) {s=discard(p,r,i,e);if(s!=LIE_OK)return s;}
    if(r->uploaded) {s=result(cudaEventDestroy(r->uploaded),e);if(s!=LIE_OK)return s;r->uploaded=NULL;}
    pthread_mutex_lock(&p->mutex);--p->packets;pthread_mutex_unlock(&p->mutex);free(r);*opaque=NULL;return LIE_OK;
}
static lie_status detach(void *context,void *opaque,uint32_t ordinal,lie_error *e) {
    lie_cuda_weight_ahead *p=context;lie_status s=creator(p,e);if(s!=LIE_OK)return s;packet *r=opaque;
    if(!r || r->owner!=p || ordinal>=r->count || !r->recorded || !p->allocator.record_stream)
        return fail(e,LIE_INVALID,"Invalid persistent CUDA read-ahead cut transfer");
    cut *t=r->tensors+ordinal;
    if(!t->made || t->discarded || !t->data || !t->bytes)
        return fail(e,LIE_INVALID,"CUDA read-ahead cut is absent or already transferred");
    /* view already installed the compute consumer and wait. The independent
     * cached allocation stays live under the caller's pinned memory parent. */
    t->data=NULL;t->discarded=1;return LIE_OK;
}
size_t lie_cuda_weight_ahead_storage(void) {return sizeof(lie_cuda_weight_ahead);}
static lie_status create(void *compute,void *side,const lie_cuda_weight_ahead_allocator *a,
    uint64_t budget,lie_cuda_weight_ahead **out,lie_error *e) {
    if(!out || *out || !a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->plan || !a->allocate || !a->retire)
        return fail(e,LIE_INVALID,"Invalid CUDA read-ahead allocator or destination");
    if(sizeof(lie_cuda_weight_ahead)>budget)return fail(e,LIE_RESOURCE_LIMIT,"CUDA read-ahead backend exceeds metadata budget");
    int device;lie_status s=result(cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
    lie_cuda_weight_ahead *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA read-ahead backend");
    if(pthread_mutex_init(&p->mutex,NULL)) {free(p);return fail(e,LIE_BACKEND_FAILED,"Cannot initialize CUDA read-ahead stream ownership");}
    p->owner=pthread_self();p->device=device;p->compute=(cudaStream_t)compute;p->allocator=*a;
    p->side=(cudaStream_t)side;p->side_borrowed=side!=NULL;
    p->operations=(lie_weight_ahead_backend){1,sizeof(p->operations),p,plan,open_packet,clone_cut,record,
        view,source_done,discard,retire,a->record_stream!=NULL,a->record_stream?detach:NULL};
    *out=p;return LIE_OK;
}
lie_status lie_cuda_weight_ahead_create(void *compute,const lie_cuda_weight_ahead_allocator *a,
    uint64_t budget,lie_cuda_weight_ahead **out,lie_error *e) {return create(compute,NULL,a,budget,out,e);}
lie_status lie_cuda_weight_ahead_create_shared(void *compute,void *upload,const lie_cuda_weight_ahead_allocator *a,
    uint64_t budget,lie_cuda_weight_ahead **out,lie_error *e) {
    if(!upload || compute==upload || !a || !a->record_stream)return fail(e,LIE_INVALID,"Shared weight upload requires distinct borrowed queues and record_stream");
    return create(compute,upload,a,budget,out,e);
}
const lie_weight_ahead_backend *lie_cuda_weight_ahead_operations(const lie_cuda_weight_ahead *p) {return p?&p->operations:NULL;}
lie_status lie_cuda_weight_ahead_close(lie_cuda_weight_ahead **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA read-ahead backend handle");
    lie_cuda_weight_ahead *p=*out;
    if(!p)return LIE_OK;
    lie_status s=creator(p,e);if(s!=LIE_OK)return s;
    pthread_mutex_lock(&p->mutex);uint32_t packets=p->packets;pthread_mutex_unlock(&p->mutex);
    if(packets)return fail(e,LIE_INVALID,"CUDA read-ahead still has upload packets");
    if(p->side) {
        s=result(cudaStreamSynchronize(p->side),e);if(s!=LIE_OK)return s;
        if(!p->side_borrowed) {s=result(cudaStreamDestroy(p->side),e);if(s!=LIE_OK)return s;}p->side=NULL;
    }
    pthread_mutex_destroy(&p->mutex);free(p);*out=NULL;return LIE_OK;
}
