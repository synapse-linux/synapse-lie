/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 gufo contributors; Synapse C17 adaptation. */
#define _GNU_SOURCE
#include "lie/weight_upload.h"
#include "lie/gpu_resources.h"
#include "lie/release_plan.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
typedef struct {int fd,direct_fd;uint64_t bytes;} upload_shard;
typedef struct {uint32_t shard;uint64_t offset;size_t bytes;void *destination;} upload_task;
typedef struct {
    struct lie_weight_upload *upload;
    lie_gpu_resources *resources;
    void *buffer,*stream;
    pthread_t reader;
    bool started,joined,needs_drain;
} upload_slot;
struct lie_weight_upload {
    lie_weight_upload_operations ops;
    lie_release_plan release;
    upload_shard *shards;
    size_t shard_count;
    upload_slot slots[LIE_WEIGHT_UPLOAD_READERS];
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    bool mutex_ready,condition_ready,initializing,busy,stopping;
    upload_task queue[LIE_WEIGHT_UPLOAD_QUEUE];
    size_t head,queued,pending;
    lie_status failure;
    lie_error first_error;
};
static lie_status error(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
/* Called with mutex held, or before any reader can run. */
static void failed(lie_weight_upload *p,lie_status rc,const lie_error *e) {
    if(!p->failure){p->failure=rc;if(e)p->first_error=*e;else snprintf(p->first_error.message,sizeof(p->first_error.message),"weight upload operation failed");}
    p->pending-=p->queued;p->queued=0;
    if(p->condition_ready)pthread_cond_broadcast(&p->changed);
}
static lie_status status(lie_weight_upload *p,lie_error *e) {
    if(p->failure&&e)*e=p->first_error;
    return p->failure;
}
static lie_status enter(lie_weight_upload *p,lie_error *e) {
    if(!p)return error(e,LIE_INVALID,"Missing weight upload owner");
    if(!pthread_equal(p->release.creator,pthread_self()))return error(e,LIE_WRONG_OWNER,"Weight upload belongs to another owner");
    if(p->initializing||p->busy)return error(e,LIE_INVALID,"Weight upload callback reentry");
    if(p->release.closing)return error(e,LIE_BACKEND_FAILED,"Weight upload is closing");
    p->busy=true;return LIE_OK;
}
static bool read_fully(int fd,void *buffer,uint64_t offset,size_t length,size_t required) {
    size_t got=0;
    while(got<required) {
        ssize_t n=pread(fd,(char *)buffer+got,length-got,(off_t)(offset+got));
        if(n<0&&errno==EINTR)continue;
        if(n<=0){if(!n)errno=EIO;return false;}
        got+=(size_t)n;
    }
    return true;
}
static lie_status transfer(upload_slot *slot,const upload_task *task,lie_error *e) {
    lie_weight_upload *p=slot->upload;
    const upload_shard *shard=&p->shards[task->shard];
    const void *payload=slot->buffer;bool read=false;
    if(shard->direct_fd>=0) {
        const uint64_t begin=task->offset&~(uint64_t)(LIE_WEIGHT_UPLOAD_ALIGNMENT-1);
        const size_t skip=(size_t)(task->offset-begin);
        const size_t length=(skip+task->bytes+LIE_WEIGHT_UPLOAD_ALIGNMENT-1)&~(size_t)(LIE_WEIGHT_UPLOAD_ALIGNMENT-1);
        read=read_fully(shard->direct_fd,slot->buffer,begin,length,skip+task->bytes);
        payload=(const char *)slot->buffer+skip;
        if(!read&&errno!=EINVAL&&errno!=EOPNOTSUPP) {
            snprintf(e->message,sizeof(e->message),"shard read failed: %s",strerror(errno));return LIE_BACKEND_FAILED;
        }
    }
    if(!read) {
        if(!read_fully(shard->fd,slot->buffer,task->offset,task->bytes,task->bytes)) {
            snprintf(e->message,sizeof(e->message),"shard read failed: %s",strerror(errno));return LIE_BACKEND_FAILED;
        }
        payload=slot->buffer;
        (void)posix_fadvise(shard->fd,(off_t)task->offset,(off_t)task->bytes,POSIX_FADV_DONTNEED);
    }
    slot->needs_drain=true;
    lie_error detail={{0}};
    lie_status rc=p->ops.copy(p->ops.context,slot->stream,task->destination,payload,task->bytes,&detail);
    if(rc==LIE_OK)rc=p->ops.drain(p->ops.context,slot->stream,&detail);
    if(rc!=LIE_OK){snprintf(e->message,sizeof(e->message),"weight upload failed: %.230s",detail.message);return rc;}
    slot->needs_drain=false;return LIE_OK;
}
static void *run(void *context) {
    upload_slot *slot=context;lie_weight_upload *p=slot->upload;
    for(;;) {
        pthread_mutex_lock(&p->mutex);
        while(!p->stopping&&!p->queued)pthread_cond_wait(&p->changed,&p->mutex);
        if(!p->queued){pthread_mutex_unlock(&p->mutex);return NULL;}
        upload_task task=p->queue[p->head];p->head=(p->head+1)%LIE_WEIGHT_UPLOAD_QUEUE;--p->queued;
        pthread_cond_broadcast(&p->changed);pthread_mutex_unlock(&p->mutex);
        lie_error detail={{0}};lie_status rc=transfer(slot,&task,&detail);
        pthread_mutex_lock(&p->mutex);--p->pending;
        if(rc!=LIE_OK)failed(p,rc,&detail);
        pthread_cond_broadcast(&p->changed);pthread_mutex_unlock(&p->mutex);
    }
}
static lie_status allocate_resource(void *context,const lie_gpu_resource_request *q,void **out,lie_error *e) {
    upload_slot *slot=context;lie_weight_upload *p=slot->upload;
    if(q->kind==LIE_GPU_PINNED)return p->ops.host_allocate(p->ops.context,q->bytes,out,e);
    if(q->kind==LIE_GPU_STREAM)return p->ops.stream_create(p->ops.context,out,e);
    return error(e,LIE_INVALID,"Invalid upload staging resource");
}
static lie_status zero_resource(void *context,lie_gpu_resource_kind kind,void *address,size_t bytes,void *stream,bool async,lie_error *e) {
    (void)context;(void)kind;(void)address;(void)bytes;(void)stream;(void)async;
    return error(e,LIE_UNSUPPORTED,"Upload staging zero is not used");
}
static lie_status release_resource(void *context,lie_gpu_resource_kind kind,void *address,lie_error *e) {
    upload_slot *slot=context;lie_weight_upload *p=slot->upload;
    return kind==LIE_GPU_STREAM?p->ops.stream_release(p->ops.context,address,e):
        p->ops.host_release(p->ops.context,address,e);
}
static lie_status drain_resource(void *context,void *stream,lie_error *e) {
    upload_slot *slot=context;lie_weight_upload *p=slot->upload;
    if(!slot->needs_drain)return LIE_OK; /* Last worker wait already completed this queue. */
    lie_status rc=p->ops.drain(p->ops.context,stream,e);
    if(rc==LIE_OK)slot->needs_drain=false;
    return rc;
}
static lie_status stop_readers(void *context,lie_error *e) {
    lie_weight_upload *p=context;
    if(p->mutex_ready) {
        pthread_mutex_lock(&p->mutex);p->stopping=true;
        if(p->condition_ready)pthread_cond_broadcast(&p->changed);
        pthread_mutex_unlock(&p->mutex);
    }
    for(size_t i=0;i<LIE_WEIGHT_UPLOAD_READERS;++i) {
        upload_slot *s=&p->slots[i];
        if(s->started&&!s->joined) {
            int rc=pthread_join(s->reader,NULL);
            if(rc){snprintf(e->message,sizeof(e->message),"weight upload reader join failed: %s",strerror(rc));return LIE_BACKEND_FAILED;}
            s->joined=true;
        }
    }
    return LIE_OK;
}
static lie_status close_slots(void *context,lie_error *e) {
    lie_weight_upload *p=context;
    for(size_t i=0;i<LIE_WEIGHT_UPLOAD_READERS;++i) {
        upload_slot *s=&p->slots[i];
        if(s->resources) {
            lie_status rc=lie_gpu_resources_close(&s->resources,e);if(rc!=LIE_OK)return rc;
            s->buffer=NULL;s->stream=NULL;
        }
    }
    return LIE_OK;
}
static lie_status close_descriptor(int *fd,lie_error *e) {
    if(*fd<0)return LIE_OK;
    int owned=*fd;*fd=-1;
    /* Linux releases the descriptor even on close error; retrying its number
     * could close an unrelated, newly reused descriptor. Keep the error once. */
    if(close(owned)<0){snprintf(e->message,sizeof(e->message),"weight upload descriptor close failed: %s",strerror(errno));return LIE_BACKEND_FAILED;}
    return LIE_OK;
}
static lie_status close_descriptors(void *context,lie_error *e) {
    lie_weight_upload *p=context;
    for(size_t i=0;i<p->shard_count;++i) {
        lie_status rc=close_descriptor(&p->shards[i].fd,e);if(rc!=LIE_OK)return rc;
        rc=close_descriptor(&p->shards[i].direct_fd,e);if(rc!=LIE_OK)return rc;
    }
    return LIE_OK;
}
static lie_status close_sync(void *context,lie_error *e) {
    lie_weight_upload *p=context;int rc=0;
    if(p->condition_ready) {
        rc=pthread_cond_destroy(&p->changed);
        if(rc)return error(e,LIE_BACKEND_FAILED,"weight upload condition retirement failed");
        p->condition_ready=false;
    }
    if(p->mutex_ready) {
        rc=pthread_mutex_destroy(&p->mutex);
        if(rc)return error(e,LIE_BACKEND_FAILED,"weight upload mutex retirement failed");
        p->mutex_ready=false;
    }
    return LIE_OK;
}
lie_status lie_weight_upload_open(const lie_weight_upload_region *regions,size_t count,
    const lie_weight_upload_operations *ops,lie_weight_upload **out,lie_error *e) {
    if(!regions||!count||count>UINT32_MAX||count>SIZE_MAX/sizeof(upload_shard)||!out||*out||!ops||
       !ops->host_allocate||!ops->stream_create||!ops->copy||!ops->drain||!ops->stream_release||!ops->host_release)
        return error(e,LIE_INVALID,"Invalid weight upload binding");
    lie_weight_upload *p=calloc(1,sizeof(*p));if(!p)return error(e,LIE_RESOURCE_LIMIT,"Cannot allocate weight upload owner");
    static const lie_release_step steps[]={stop_readers,close_slots,close_descriptors,close_sync};
    lie_status rc=lie_release_plan_init(&p->release,steps,4,p,e);
    if(rc!=LIE_OK){free(p);return rc;}
    p->ops=*ops;p->initializing=true;*out=p;
    p->shards=calloc(count,sizeof(*p->shards));
    if(!p->shards){rc=error(e,LIE_RESOURCE_LIMIT,"Cannot allocate upload shard metadata");goto failed;}
    p->shard_count=count;
    for(size_t i=0;i<count;++i)p->shards[i].fd=p->shards[i].direct_fd=-1;
    if(pthread_mutex_init(&p->mutex,NULL)){rc=error(e,LIE_RESOURCE_LIMIT,"Cannot initialize upload mutex");goto failed;}
    p->mutex_ready=true;
    if(pthread_cond_init(&p->changed,NULL)){rc=error(e,LIE_RESOURCE_LIMIT,"Cannot initialize upload condition");goto failed;}
    p->condition_ready=true;
    for(size_t i=0;i<count;++i) {
        upload_shard *s=&p->shards[i];struct stat info;
        s->fd=fcntl(regions[i].descriptor,F_DUPFD_CLOEXEC,0);
        if(s->fd<0||fstat(s->fd,&info)||info.st_size<=0||(uint64_t)info.st_size!=regions[i].bytes) {
            rc=error(e,LIE_BACKEND_FAILED,"cannot read the mapped GGUF shard");goto failed;
        }
        s->bytes=(uint64_t)info.st_size;
        char path[64];snprintf(path,sizeof(path),"/proc/self/fd/%d",s->fd);
        s->direct_fd=open(path,O_RDONLY|O_CLOEXEC|O_DIRECT);
    }
    for(size_t i=0;i<LIE_WEIGHT_UPLOAD_READERS;++i) {
        upload_slot *s=&p->slots[i];s->upload=p;
        const lie_gpu_resource_operations resource_ops={s,allocate_resource,zero_resource,release_resource,drain_resource};
        const lie_gpu_resource_options options={LIE_GPU_RESOURCES_ABI,sizeof(options),0,0,0,{0}};
        rc=lie_gpu_resources_open(0,NULL,&resource_ops,&options,&s->resources,e);if(rc!=LIE_OK)goto failed;
        const lie_gpu_resource_request pinned={LIE_GPU_PINNED,LIE_WEIGHT_UPLOAD_CHUNK+LIE_WEIGHT_UPLOAD_ALIGNMENT,0,1,false};
        const lie_gpu_resource_request stream={LIE_GPU_STREAM,0,LIE_GPU_RESOURCE_NONBLOCKING,0,false};
        rc=lie_gpu_resources_take(s->resources,&pinned,&s->buffer,e);if(rc!=LIE_OK)goto failed;
        rc=lie_gpu_resources_take(s->resources,&stream,&s->stream,e);if(rc!=LIE_OK)goto failed;
        rc=lie_gpu_resources_bind_stream(s->resources,s->stream,e);if(rc!=LIE_OK)goto failed;
    }
    for(size_t i=0;i<LIE_WEIGHT_UPLOAD_READERS;++i) {
        int thread=pthread_create(&p->slots[i].reader,NULL,run,&p->slots[i]);
        if(thread) {
            pthread_mutex_lock(&p->mutex);
            rc=error(e,LIE_BACKEND_FAILED,"weight upload worker creation failed");failed(p,rc,e);
            pthread_mutex_unlock(&p->mutex);goto done;
        }
        p->slots[i].started=true;
    }
    p->initializing=false;return LIE_OK;
failed:
    /* No reader has started on these paths. */
    if(!p->failure){p->failure=rc;if(e)p->first_error=*e;}
done:
    p->initializing=false;return rc;
}
lie_status lie_weight_upload_copy(lie_weight_upload *p,uint32_t shard,uint64_t offset,
    size_t bytes,void *destination,lie_error *e) {
    lie_status rc=enter(p,e);if(rc!=LIE_OK)return rc;
    if(!p->mutex_ready){p->busy=false;return status(p,e);}
    pthread_mutex_lock(&p->mutex);
    if(shard>=p->shard_count||offset>p->shards[shard].bytes||bytes>p->shards[shard].bytes-offset||(bytes&&!destination)) {
        lie_error detail={{0}};error(&detail,LIE_INVALID,"weight upload range is outside its shard");failed(p,LIE_INVALID,&detail);
    }
    size_t done=0;
    while(!p->failure&&done<bytes) {
        while(!p->failure&&p->queued>=LIE_WEIGHT_UPLOAD_QUEUE)pthread_cond_wait(&p->changed,&p->mutex);
        if(p->failure)break;
        size_t n=bytes-done;if(n>LIE_WEIGHT_UPLOAD_CHUNK)n=LIE_WEIGHT_UPLOAD_CHUNK;
        p->queue[(p->head+p->queued)%LIE_WEIGHT_UPLOAD_QUEUE]=(upload_task){shard,offset+done,n,(char *)destination+done};
        ++p->queued;++p->pending;done+=n;pthread_cond_broadcast(&p->changed);
    }
    rc=status(p,e);pthread_mutex_unlock(&p->mutex);p->busy=false;return rc;
}
lie_status lie_weight_upload_finish(lie_weight_upload *p,lie_error *e) {
    lie_status rc=enter(p,e);if(rc!=LIE_OK)return rc;
    if(!p->mutex_ready){p->busy=false;return status(p,e);}
    pthread_mutex_lock(&p->mutex);
    while(p->pending)pthread_cond_wait(&p->changed,&p->mutex);
    rc=status(p,e);pthread_mutex_unlock(&p->mutex);p->busy=false;return rc;
}
lie_status lie_weight_upload_close(lie_weight_upload **out,lie_error *e) {
    if(!out||!*out)return LIE_OK;
    lie_weight_upload *p=*out;
    if(!pthread_equal(p->release.creator,pthread_self()))return error(e,LIE_WRONG_OWNER,"Weight upload belongs to another owner");
    if(p->initializing||p->busy)return error(e,LIE_INVALID,"Weight upload callback reentry");
    lie_status rc=lie_release_plan_run(&p->release,e);if(rc!=LIE_OK)return rc;
    free(p->shards);free(p);*out=NULL;return LIE_OK;
}
