/* SPDX-License-Identifier: MIT */
/* Two-buffer file/copy overlap follows the pinned DS4 streaming execution
 * structure; source/range ownership and the lie_io boundary are LIE C17.
 * Retain third_party/ds4-expert-priority-NOTICE and ds4-spark-top5/LICENSE. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include "expert_cache_internal.h"
#include <errno.h>
#include <unistd.h>

static lie_status read_full(const lie_io_task *task,ec_read *r,int fd,
    uint64_t offset,uint32_t bytes,lie_error *e) {
    uint32_t done=0;
    while(done<bytes) {
        if(lie_io_task_cancelled(task))return LIE_CANCELLED;
        ssize_t n=pread(fd,r->destination+done,bytes-done,(off_t)(offset+done));
        if(n<0 && errno==EINTR)continue;
        if(n<0 && errno==EINVAL && r->direct) {r->refused=1;return LIE_UNSUPPORTED;}
        if(n<=0)return ec_fail(e,LIE_BACKEND_FAILED,"Expert source read failed or ended before its extent");
        done+=(uint32_t)n;r->physical_bytes+=(uint64_t)n;
    }
    return LIE_OK;
}
lie_status ec_read_piece(const lie_io_task *task,void *arguments,size_t bytes,lie_error *e) {
    if(bytes!=sizeof(ec_read))return ec_fail(e,LIE_INVALID,"Invalid expert read descriptor");
    ec_read *r=arguments;int fd=-1;
    lie_status rc=lie_weight_source_check(&r->source,e);if(rc!=LIE_OK)return rc;
    uint64_t offset=r->source.offset+r->offset;
    uint64_t lo=offset&~(uint64_t)(EC_ALIGN-1u),hi=(offset+r->bytes+EC_ALIGN-1u)&~(uint64_t)(EC_ALIGN-1u);
    if(r->direct && hi<=lie_weight_source_file_bytes(&r->source)) {
        uint32_t refused=0;
        rc=lie_weight_source_open_direct(&r->source,&fd,&refused,e);
        if(rc!=LIE_OK)return rc;
        if(!refused) {
            r->payload_offset=(uint32_t)(offset-lo);
            rc=read_full(task,r,fd,lo,(uint32_t)(hi-lo),e);
            int closed=close(fd);fd=-1;
            if(closed && rc==LIE_OK)rc=ec_fail(e,LIE_BACKEND_FAILED,"Cannot close expert direct read descriptor");
            if(rc==LIE_OK)return lie_weight_source_check(&r->source,e);
            if(rc!=LIE_UNSUPPORTED)return rc;
        }
        r->refused=1;
    }
    r->direct=0;r->payload_offset=0;
    rc=lie_weight_source_open_random(&r->source,&fd,e);if(rc!=LIE_OK)return rc;
    rc=read_full(task,r,fd,offset,r->bytes,e);
    int closed=close(fd);
    if(closed && rc==LIE_OK)rc=ec_fail(e,LIE_BACKEND_FAILED,"Cannot close expert buffered read descriptor");
    if(rc==LIE_OK)rc=lie_weight_source_check(&r->source,e);
    return rc;
}
static uint32_t holds(const ec_slot *s) {return s->holds[0]+s->holds[1]+s->holds[2];}
static lie_status release_buffer(lie_expert_cache *c,ec_buffer *b,uint32_t completed,lie_error *e) {
    if(b->event) {
        lie_status rc=c->backend.release_event(c->backend.context,&b->event,e);
        if(rc!=LIE_OK || b->event) {b->state=EB_UNCERTAIN;return ec_poison(c,e,"Cannot retire expert transfer event");}
    }
    if(b->borrowed && lie_io_release(c->io,b->ticket)!=LIE_IO_OK) {
        b->state=EB_UNCERTAIN;return ec_poison(c,e,"Cannot retire expert read result");
    }
    ec_slot *s=c->slots+b->slot;
    if(completed) {
        s->completed+=b->bytes;
        c->info.transfer_bytes=ec_add(c->info.transfer_bytes,b->bytes);
    }
    --s->inflight;b->state=EB_FREE;b->borrowed=0;
    return LIE_OK;
}
static lie_status collect(lie_expert_cache *c,ec_buffer *b,lie_error *e) {
    lie_io_result result={0};lie_io_status io=lie_io_take_ticket(c->io,b->ticket,&result);
    if(io==LIE_IO_WOULD_BLOCK)return LIE_OK;
    if(io!=LIE_IO_OK)return ec_poison(c,e,"Cannot collect expert read completion");
    b->borrowed=1;
    const ec_read *r=result.arguments;
    c->info.read_bytes=ec_add(c->info.read_bytes,r->physical_bytes);
    if(r->refused) {c->direct=0;c->info.direct_refusals=ec_add(c->info.direct_refusals,1);}
    if(result.status==LIE_OK && !result.cancelled) {
        if(r->direct)c->info.direct_pieces=ec_add(c->info.direct_pieces,1);
        else c->info.buffered_pieces=ec_add(c->info.buffered_pieces,1);
    }
    ec_slot *s=c->slots+b->slot;
    if(c->info.failed || c->info.stopping || !holds(s) || result.cancelled || result.status==LIE_CANCELLED) {
        (void)release_buffer(c,b,0,e);return LIE_OK;
    }
    if(result.status!=LIE_OK) {
        (void)ec_poison(c,e,result.error.message[0]?result.error.message:"Expert read failed");
        (void)release_buffer(c,b,0,NULL);return LIE_BACKEND_FAILED;
    }
    void *destination=(unsigned char *)c->parts[b->part]+(size_t)b->slot*c->sizes.stride[b->part]+b->offset;
    b->state=EB_UNCERTAIN;c->drained=0;
    lie_status rc=c->backend.copy(c->backend.context,destination,b->aligned+r->payload_offset,
        b->bytes,&b->event,e);
    if(rc!=LIE_OK || !b->event)return ec_poison(c,e,"Expert upload failed; staging retained until explicit drain");
    b->state=EB_COPY;return LIE_OK;
}
static lie_status schedule(lie_expert_cache *c,ec_buffer *b,lie_error *e) {
    if(!c->slots || !c->sources || !c->io)
        return ec_poison(c,e,"Expert cache construction is incomplete; no I/O may be scheduled");
    uint32_t selected=UINT32_MAX,rank=3;
    uint64_t sequence=UINT64_MAX;
    for(uint32_t i=0;i<c->options.slots;++i) {
        ec_slot *s=c->slots+i;
        if(s->state!=EC_LOADING || !holds(s) || s->part==c->options.part_count)continue;
        uint32_t priority=s->holds[LIE_EXPERT_DEMAND]?0:s->holds[LIE_EXPERT_SEED]?1:2;
        if(priority<rank || (priority==rank && s->sequence<sequence)) {
            rank=priority;sequence=s->sequence;selected=i;
        }
    }
    if(selected==UINT32_MAX)return LIE_OK;
    ec_slot *s=c->slots+selected;const lie_weight_source *source=&c->sources[s->key].part[s->part];
    uint64_t remaining=source->bytes-s->offset;
    uint32_t take=remaining>c->options.piece_bytes?c->options.piece_bytes:(uint32_t)remaining;
    ec_read read={.source=*source,.destination=b->aligned,.offset=s->offset,.bytes=take,.direct=c->direct};
    lie_io_ticket t={0};lie_io_status io=lie_io_submit(c->io,ec_read_piece,&read,sizeof(read),&t);
    if(io==LIE_IO_WOULD_BLOCK)return LIE_OK;
    if(io!=LIE_IO_OK)return ec_poison(c,e,"Cannot submit bounded expert read");
    b->state=EB_READ;b->slot=selected;b->part=s->part;b->offset=s->offset;
    b->bytes=take;b->ticket=t;b->borrowed=0;
    s->offset+=take;s->issued+=take;++s->inflight;
    if(s->offset==source->bytes) {++s->part;s->offset=0;}
    return LIE_OK;
}
lie_status ec_transport_progress(lie_expert_cache *c,lie_error *e) {
    if(c->io && lie_io_drain(c->io)!=LIE_IO_OK)return ec_poison(c,e,"Cannot drain expert I/O readiness");
    for(unsigned i=0;i<EC_STAGE_COUNT;++i) {
        ec_buffer *b=c->buffers+i;
        if(b->state==EB_READ)(void)collect(c,b,e);
        if((b->state==EB_COPY || b->state==EB_UNCERTAIN) && c->drained)
            (void)release_buffer(c,b,0,e);
        else if(b->state==EB_COPY && !c->info.failed) {
            uint32_t complete=0;lie_status rc=c->backend.poll(c->backend.context,b->event,&complete,e);
            if(rc!=LIE_OK || complete>1)(void)ec_poison(c,e,"Expert transfer completion failed");
            else if(complete)(void)release_buffer(c,b,1,e);
        }
    }
    if(c->requests)for(uint32_t i=0;i<c->options.max_requests;++i) {
        ec_request *r=c->requests+i;
        if(r->state!=ER_RETIRING && r->state!=ER_UNCERTAIN)continue;
        uint32_t complete=c->drained;
        if(!complete && r->state==ER_RETIRING && !c->info.failed) {
            lie_status rc=c->backend.poll(c->backend.context,r->event,&complete,e);
            if(rc!=LIE_OK || complete>1) {(void)ec_poison(c,e,"Expert consumer completion failed");continue;}
        }
        if(!complete)continue;
        if(r->event) {
            lie_status rc=c->backend.release_event(c->backend.context,&r->event,e);
            if(rc!=LIE_OK || r->event) {(void)ec_poison(c,e,"Cannot retire expert consumer event");continue;}
        }
        ec_drop_request(c,r);
    }
    if(c->slots)for(uint32_t i=0;i<c->options.slots;++i) {
        ec_slot *s=c->slots+i;
        if(s->state!=EC_LOADING || s->inflight)continue;
        if(!holds(s)) {ec_empty(c,i);continue;}
        if(s->part==c->options.part_count && s->issued==s->completed && !c->info.failed && !c->info.stopping) {
            s->state=EC_READY;c->info.completed_loads=ec_add(c->info.completed_loads,1);
        }
    }
    if(!c->info.failed && !c->info.stopping)
        for(unsigned i=0;i<EC_STAGE_COUNT && !c->info.failed;++i)
            if(c->buffers[i].state==EB_FREE)(void)schedule(c,c->buffers+i,e);
    return c->info.failed?ec_poison(c,e,"Expert cache is poisoned"):LIE_OK;
}
lie_status lie_expert_cache_progress(lie_expert_cache *c,lie_error *e) {
    lie_status rc=ec_owner(c,e);return rc==LIE_OK?ec_transport_progress(c,e):rc;
}
