/* SPDX-License-Identifier: MIT */
/* ModelOpt platform ownership and reactor composition; no HTTP types or
 * CPU neural forward. The pinned numerical path remains in the model owner. */
#include "lie/cuda_modelopt_runtime.h"
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

struct lie_cuda_modelopt_runtime {
    pthread_t owner;
    lie_wake *wake;
    lie_io *io;
    lie_cuda_memory *memory;
    lie_cuda_modelopt_model *model;
};
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status check(lie_cuda_modelopt_runtime *r,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing ModelOpt runtime");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt runtime belongs to another thread");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_runtime_create(const lie_qwen_modelopt_text_weights *catalogue,
    const lie_cuda_modelopt_runtime_options *o,lie_cuda_modelopt_runtime **out,
    lie_error *e) {
    if(!catalogue || !o || !out || *out ||
       o->abi_version!=LIE_CUDA_MODELOPT_RUNTIME_ABI ||
       o->struct_bytes!=sizeof(*o) || !o->memory_events)
        return fail(e,LIE_INVALID,"Invalid ModelOpt runtime envelope");
    lie_cuda_modelopt_runtime *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt runtime");
    *out=r;r->owner=pthread_self();
    lie_status s=lie_wake_create(&o->io_wake,&r->wake,e);
    if(s!=LIE_OK)return s;
    if(lie_io_create_notified(&o->io,r->wake,&r->io)!=LIE_IO_OK)
        return fail(e,LIE_BACKEND_FAILED,"Cannot create ModelOpt notified I/O queue");
    s=lie_cuda_memory_create_queued(&o->memory,o->memory_events,&r->memory,e);
    if(s!=LIE_OK)return s;
    return lie_cuda_modelopt_model_create(catalogue,r->memory,r->io,r->wake,
        &o->model,&r->model,e);
}
lie_status lie_cuda_modelopt_runtime_advance(lie_cuda_modelopt_runtime *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(!r->model)return fail(e,LIE_INVALID,"ModelOpt runtime has no model");
    return lie_cuda_modelopt_model_advance(r->model,ready,e);
}
lie_status lie_cuda_modelopt_runtime_serial(lie_cuda_modelopt_runtime *r,
    lie_cuda_modelopt_serial **out,lie_error *e) {
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(!r->model)return fail(e,LIE_INVALID,"ModelOpt runtime has no model");
    return lie_cuda_modelopt_model_serial(r->model,out,e);
}
lie_status lie_cuda_modelopt_runtime_serial_release(lie_cuda_modelopt_runtime *r,
    lie_error *e) {
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(!r->model)return fail(e,LIE_INVALID,"ModelOpt runtime has no model");
    return lie_cuda_modelopt_model_serial_release(r->model,e);
}
lie_status lie_cuda_modelopt_runtime_wait(lie_cuda_modelopt_runtime *r,
    uint32_t timeout_ms,uint32_t *woken,lie_error *e) {
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(!r->wake || !woken || timeout_ms>INT32_MAX)
        return fail(e,LIE_INVALID,"Invalid ModelOpt runtime wait");
    *woken=0;
    struct pollfd fds[4];nfds_t count=0;
    for(unsigned kind=0;kind<2;++kind) {
        int fd=lie_wake_fd(r->wake,kind);
        if(fd>=0)fds[count++]=(struct pollfd){.fd=fd,.events=POLLIN};
    }
    if(r->model)for(unsigned kind=0;kind<2;++kind) {
        int fd=lie_cuda_modelopt_model_completion_fd(r->model,kind);
        if(fd>=0)fds[count++]=(struct pollfd){.fd=fd,.events=POLLIN};
    }
    if(!count)return fail(e,LIE_INVALID,"ModelOpt runtime has no reactor descriptors");
    s=lie_wake_arm(r->wake,1,e);if(s!=LIE_OK)return s;
    int n=poll(fds,count,(int)timeout_ms);
    int saved_errno=errno;
    lie_status disarm=lie_wake_arm(r->wake,0,e);
    if(disarm!=LIE_OK)return disarm;
    lie_wake_events events={0};
    s=lie_wake_drain(r->wake,&events,e);if(s!=LIE_OK)return s;
    if(n<0) {
        if(saved_errno==EINTR)return LIE_OK;
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt reactor poll failed");
    }
    for(nfds_t i=0;i<count;++i)if(fds[i].revents&(POLLERR|POLLHUP|POLLNVAL))
        return fail(e,LIE_BACKEND_FAILED,"ModelOpt reactor descriptor failed");
    *woken=n>0;return LIE_OK;
}
lie_status lie_cuda_modelopt_runtime_close(lie_cuda_modelopt_runtime **out,
    lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt runtime close destination");
    lie_cuda_modelopt_runtime *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_model_close(&r->model,e);if(s!=LIE_OK)return s;
    s=lie_cuda_memory_close(&r->memory,e);if(s!=LIE_OK)return s;
    if(r->io) {
        lie_io_status io=lie_io_close(&r->io);
        if(io!=LIE_IO_OK)
            return fail(e,LIE_BACKEND_FAILED,"ModelOpt notified I/O queue is still live");
    }
    s=lie_wake_close(&r->wake,e);if(s!=LIE_OK)return s;
    free(r);*out=NULL;return LIE_OK;
}
