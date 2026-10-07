/* SPDX-License-Identifier: MIT */
/* Original TensorFold Reader byte-flow port; see docs/CUDA-SERIAL-LOADING.md. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include "lie/direct_reader.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

struct lie_direct_reader {
    lie_direct_reader_backend backend;
    pthread_t owner;
    uint64_t budget;
    void *blocks[2], *fallback;
    unsigned char *pieces[2];
    uint32_t pending[2], turn, device_active, fallback_pending;
    atomic_uint direct, failed, borrowers, loans, host_active;
    atomic_uint_fast64_t device_reads, host_reads, direct_pieces, buffered_pieces,
                         direct_refusals, source_bytes;
};
struct lie_direct_host {
    lie_direct_reader *reader;
    void *block, *clone;
    const void *data;
    size_t bytes;
    uint32_t pinned;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int owner(const lie_direct_reader *r) {return r && pthread_equal(r->owner,pthread_self());}
static lie_status check(lie_direct_reader *r,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing direct checkpoint reader");
    if(!owner(r))return fail(e,LIE_WRONG_OWNER,"Direct checkpoint reader belongs to another creator");
    return LIE_OK;
}
static uint64_t up(uint64_t n) {return (n+LIE_DIRECT_READ_ALIGN-1u)&~(uint64_t)(LIE_DIRECT_READ_ALIGN-1u);}
static size_t lead(const void *p) {return (size_t)(-(uintptr_t)p)&(LIE_DIRECT_READ_ALIGN-1u);}
static void refused(lie_direct_reader *r) {
    atomic_store(&r->direct,0);atomic_fetch_add(&r->direct_refusals,1);
}
lie_status lie_direct_reader_plan(lie_direct_reader_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing direct checkpoint reader plan");
    *out=(lie_direct_reader_sizes){sizeof(lie_direct_reader),2ull*LIE_DIRECT_READ_SLOT_BYTES,
                                 sizeof(lie_direct_reader)+2ull*LIE_DIRECT_READ_SLOT_BYTES};
    return LIE_OK;
}
lie_status lie_direct_reader_create(const lie_direct_reader_backend *b,uint64_t budget,lie_direct_reader **out,lie_error *e) {
    if(!b || !out || *out || b->abi_version!=1 || b->struct_bytes!=sizeof(*b) ||
       !b->allocate || !b->release || !b->copy || !b->record || !b->wait || !b->drain)
        return fail(e,LIE_INVALID,"Invalid direct checkpoint reader backend or destination");
    lie_direct_reader_sizes p;lie_status s=lie_direct_reader_plan(&p,e);if(s!=LIE_OK)return s;
    if(budget<p.total_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Direct checkpoint reader exceeds its complete slot budget");
    lie_direct_reader *r=calloc(1,sizeof(*r));if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate direct checkpoint reader");
    r->backend=*b;r->budget=budget;r->owner=pthread_self();
#ifdef O_DIRECT
    atomic_init(&r->direct,1);
#else
    atomic_init(&r->direct,0);
#endif
    atomic_init(&r->failed,0);atomic_init(&r->borrowers,0);atomic_init(&r->loans,0);atomic_init(&r->host_active,0);
    atomic_init(&r->device_reads,0);atomic_init(&r->host_reads,0);atomic_init(&r->direct_pieces,0);
    atomic_init(&r->buffered_pieces,0);atomic_init(&r->direct_refusals,0);atomic_init(&r->source_bytes,0);
    *out=r;return LIE_OK;
}
static lie_status fill(int fd,unsigned char *p,size_t span,uint64_t lo,size_t need,uint32_t *denied,lie_error *e) {
    size_t got=0;
    while(got<need) {
        struct iovec v={p+got,span-got};ssize_t n=preadv(fd,&v,1,(off_t)(lo+got));
        if(n<0 && errno==EINTR)continue;
        if(n<0 && errno==EINVAL) {*denied=1;return LIE_OK;}
        if(n<=0)return fail(e,LIE_BACKEND_FAILED,"Direct checkpoint read failed or ended before its logical extent");
        got+=(size_t)n;
    }
    return LIE_OK;
}
static lie_status buffered(lie_direct_reader *r,const lie_weight_source *source,void *data,lie_error *e) {
    size_t at=0,n=(size_t)source->bytes;
    while(at<n) {
        size_t take=n-at;if(take>LIE_DIRECT_READ_PIECE)take=LIE_DIRECT_READ_PIECE;
        lie_status s=lie_weight_source_read(source,at,(unsigned char*)data+at,take,e);if(s!=LIE_OK)return s;
        atomic_fetch_add(&r->buffered_pieces,1);at+=take;
    }
    return LIE_OK;
}
static lie_status slots(lie_direct_reader *r,lie_error *e) {
    for(unsigned i=0;i<2;++i)if(!r->blocks[i]) {
        lie_status s=r->backend.allocate(r->backend.context,LIE_DIRECT_READ_SLOT_BYTES,1,&r->blocks[i],e);
        if(s!=LIE_OK)return s;
        if(!r->blocks[i])return fail(e,LIE_INVALID,"Direct reader backend returned an empty pinned allocation");
        r->pieces[i]=(unsigned char*)r->blocks[i]+lead(r->blocks[i]);
    }
    return LIE_OK;
}
static lie_status device_buffered(lie_direct_reader *r,const lie_weight_source *source,void *device,lie_error *e) {
    if(!source->bytes)return LIE_OK;
    lie_status s=r->backend.allocate(r->backend.context,(size_t)source->bytes,0,&r->fallback,e);if(s!=LIE_OK)return s;
    if(!r->fallback)return fail(e,LIE_INVALID,"Direct reader backend returned an empty fallback allocation");
    s=buffered(r,source,r->fallback,e);if(s!=LIE_OK)return s;
    r->fallback_pending=1;
    s=r->backend.copy(r->backend.context,device,r->fallback,(size_t)source->bytes,1,UINT32_MAX,e);if(s!=LIE_OK)return s;
    r->fallback_pending=0;
    s=r->backend.release(r->backend.context,r->fallback,0,e);if(s==LIE_OK)r->fallback=NULL;
    return s;
}
lie_status lie_direct_reader_device(lie_direct_reader *r,const lie_weight_source *source,void *device,size_t capacity,lie_error *e) {
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(r->device_active || atomic_load(&r->failed))return fail(e,LIE_INVALID,"Direct reader has failed or is already submitting device work");
    s=lie_weight_source_check(source,e);if(s!=LIE_OK)return s;
    if(source->bytes>SIZE_MAX || source->bytes>capacity || (!device && source->bytes))
        return fail(e,LIE_INVALID,"Direct checkpoint device destination is too small");
    lie_direct_reader_sizes plan;lie_direct_reader_plan(&plan,NULL);
    if(source->bytes>r->budget-plan.total_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Direct reader budget excludes the complete buffered fallback");
    r->device_active=1;int fd=-1;uint32_t denied=0;
    uint32_t attempted=source->bytes && atomic_load(&r->direct);
    if(attempted) {
        s=slots(r,e);if(s!=LIE_OK)goto done;
        s=lie_weight_source_open_direct(source,&fd,&denied,e);if(s!=LIE_OK)goto done;
        if(!denied) {
            size_t at=0,n=(size_t)source->bytes;uint64_t end=up(lie_weight_source_file_bytes(source));
            while(at<n) {
                size_t take=n-at;if(take>LIE_DIRECT_READ_PIECE)take=LIE_DIRECT_READ_PIECE;
                unsigned slot=r->turn;r->turn^=1u;
                if(r->pending[slot]) {
                    s=r->backend.wait(r->backend.context,slot,e);if(s!=LIE_OK)goto done;
                    r->pending[slot]=0;
                }
                uint64_t begin=source->offset+at,lo=begin&~(uint64_t)(LIE_DIRECT_READ_ALIGN-1u);
                uint64_t hi=up(begin+take);if(hi>end)hi=end;
                size_t skip=(size_t)(begin-lo);
                s=fill(fd,r->pieces[slot],(size_t)(hi-lo),lo,skip+take,&denied,e);if(s!=LIE_OK || denied)break;
                atomic_fetch_add(&r->direct_pieces,1);
                /* A failed submission/record may still have consumed its source. */
                r->pending[slot]=1;
                s=r->backend.copy(r->backend.context,(unsigned char*)device+at,r->pieces[slot]+skip,take,0,slot,e);
                if(s!=LIE_OK)goto done;
                s=r->backend.record(r->backend.context,slot,e);if(s!=LIE_OK)goto done;
                at+=take;
            }
        }
        if(fd>=0) {int c=close(fd);fd=-1;if(c && s==LIE_OK)s=fail(e,LIE_BACKEND_FAILED,"Cannot close direct checkpoint descriptor");}
        if(s!=LIE_OK)goto done;
        if(denied)refused(r);
    }
    if(!attempted || denied) {
        s=device_buffered(r,source,device,e);if(s!=LIE_OK)goto done;
    }
    s=lie_weight_source_check(source,e);
    if(s==LIE_OK) {atomic_fetch_add(&r->device_reads,1);atomic_fetch_add(&r->source_bytes,source->bytes);}
done:
    if(fd>=0)(void)close(fd);
    r->device_active=0;if(s!=LIE_OK)atomic_store(&r->failed,1);return s;
}
lie_status lie_direct_reader_pin(lie_direct_reader *r,lie_error *e) {
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(atomic_load(&r->borrowers)==UINT_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Direct reader borrower count overflows");
    atomic_fetch_add(&r->borrowers,1);return LIE_OK;
}
lie_status lie_direct_reader_unpin(lie_direct_reader *r,lie_error *e) {
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(!atomic_load(&r->borrowers) || atomic_load(&r->host_active))return fail(e,LIE_INVALID,"Direct reader borrow is absent or host callbacks are still active");
    atomic_fetch_sub(&r->borrowers,1);return LIE_OK;
}
const void *lie_direct_host_data(const lie_direct_host *h) {return h?h->data:NULL;}
size_t lie_direct_host_bytes(const lie_direct_host *h) {return h?h->bytes:0;}
uint32_t lie_direct_host_pinned(const lie_direct_host *h) {return h?h->pinned:0;}
lie_status lie_direct_host_close(lie_direct_host **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing direct host allocation handle");
    lie_direct_host *h=*out;if(!h)return LIE_OK;lie_direct_reader *r=h->reader;
    if(h->clone) {
        lie_status s=r->backend.release(r->backend.context,h->clone,0,e);if(s!=LIE_OK)return s;
        h->clone=NULL;h->data=NULL;
    }
    if(h->block) {
        lie_status s=r->backend.release(r->backend.context,h->block,h->pinned,e);if(s!=LIE_OK)return s;
        h->block=NULL;h->data=NULL;
    }
    atomic_fetch_sub(&r->loans,1);free(h);*out=NULL;return LIE_OK;
}
lie_status lie_direct_reader_host_plan(const lie_weight_source *source,uint32_t pinned,uint64_t *out,lie_error *e) {
    if(!out || pinned>1)return fail(e,LIE_INVALID,"Invalid direct host read plan");
    lie_status s=lie_weight_source_check(source,e);if(s!=LIE_OK)return s;
    uint64_t allocation=source->bytes,clone=0;
    if(source->bytes) {
        if(source->offset+source->bytes>UINT64_MAX-(LIE_DIRECT_READ_ALIGN-1u))
            return fail(e,LIE_RESOURCE_LIMIT,"Direct host alignment envelope overflows");
        uint64_t lo=source->offset&~(uint64_t)(LIE_DIRECT_READ_ALIGN-1u);
        uint64_t span=up(source->offset+source->bytes)-lo;
        if(span>UINT64_MAX-LIE_DIRECT_READ_ALIGN)return fail(e,LIE_RESOURCE_LIMIT,"Direct host allocation overflows");
        allocation=span+LIE_DIRECT_READ_ALIGN;clone=pinned?0:source->bytes;
    }
    if(allocation>SIZE_MAX || clone>SIZE_MAX || allocation>UINT64_MAX-sizeof(lie_direct_host) ||
       clone>UINT64_MAX-sizeof(lie_direct_host)-allocation)
        return fail(e,LIE_RESOURCE_LIMIT,"Direct host read plan exceeds address space");
    *out=sizeof(lie_direct_host)+allocation+clone;return LIE_OK;
}
lie_status lie_direct_reader_host(lie_direct_reader *r,const lie_weight_source *source,uint32_t pinned,uint64_t budget,lie_direct_host **out,lie_error *e) {
    if(!r || !out || *out || pinned>1)return fail(e,LIE_INVALID,"Invalid direct host read destination");
    if(!owner(r) && !atomic_load(&r->borrowers))return fail(e,LIE_WRONG_OWNER,"Foreign direct host read requires a creator-held borrow");
    if(atomic_load(&r->failed))return fail(e,LIE_BACKEND_FAILED,"Direct checkpoint reader has failed");
    lie_status s=lie_weight_source_check(source,e);if(s!=LIE_OK)return s;
    uint64_t lo=source->offset&~(uint64_t)(LIE_DIRECT_READ_ALIGN-1u),hi=up(source->offset+source->bytes);
    uint64_t span=hi-lo,allocation=source->bytes;
    unsigned direct=source->bytes && atomic_load(&r->direct);
    if(direct)allocation=span+LIE_DIRECT_READ_ALIGN;
    uint64_t clone=direct && !pinned?source->bytes:0;
    if(allocation>SIZE_MAX || clone>SIZE_MAX || allocation>UINT64_MAX-sizeof(lie_direct_host) ||
       clone>UINT64_MAX-sizeof(lie_direct_host)-allocation ||
       sizeof(lie_direct_host)+allocation+clone>budget)
        return fail(e,LIE_RESOURCE_LIMIT,"Direct host read exceeds its allocation and alignment-clone budget");
    lie_direct_host *h=calloc(1,sizeof(*h));if(!h)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate direct host read metadata");
    h->reader=r;h->bytes=(size_t)source->bytes;atomic_fetch_add(&r->loans,1);atomic_fetch_add(&r->host_active,1);
    int fd=-1;uint32_t denied=0;
    if(direct) {
        s=lie_weight_source_open_direct(source,&fd,&denied,e);if(s!=LIE_OK)goto done_host;
        if(!denied) {
            h->pinned=pinned;
            s=r->backend.allocate(r->backend.context,(size_t)allocation,pinned,&h->block,e);if(s!=LIE_OK)goto done_host;
            if(!h->block) {s=fail(e,LIE_INVALID,"Direct host backend returned an empty allocation");goto done_host;}
            size_t start=lead(h->block),skip=(size_t)(source->offset-lo),at=0;
            unsigned char *view=(unsigned char*)h->block+start;
            while(at<skip+h->bytes) {
                size_t take=(size_t)span-at;if(take>LIE_DIRECT_READ_PIECE)take=LIE_DIRECT_READ_PIECE;
                size_t need=skip+h->bytes-at;if(need>take)need=take;
                s=fill(fd,view+at,take,lo+at,need,&denied,e);if(s!=LIE_OK || denied)goto after_direct;
                atomic_fetch_add(&r->direct_pieces,1);at+=take;
            }
            h->data=view+skip;
            if(!pinned && (start+skip)%8u) {
                s=r->backend.allocate(r->backend.context,h->bytes,0,&h->clone,e);if(s!=LIE_OK)goto done_host;
                if(!h->clone) {s=fail(e,LIE_INVALID,"Direct host backend returned an empty clone");goto done_host;}
                memcpy(h->clone,h->data,h->bytes);h->data=h->clone;
                s=r->backend.release(r->backend.context,h->block,pinned,e);if(s!=LIE_OK)goto done_host;
                h->block=NULL;
            }
        }
after_direct:
        if(fd>=0) {int c=close(fd);fd=-1;if(c && s==LIE_OK)s=fail(e,LIE_BACKEND_FAILED,"Cannot close direct host descriptor");}
        if(s!=LIE_OK)goto done_host;
        if(denied) {
            refused(r);
            if(h->block) {s=r->backend.release(r->backend.context,h->block,h->pinned,e);if(s!=LIE_OK)goto done_host;h->block=NULL;}
            h->pinned=0;h->data=NULL;
        }
    }
    /* Linux fallback is pageable even if a direct pinned read was requested. */
    if(!direct || denied) {
        h->pinned=0;
        if(h->bytes) {
            s=r->backend.allocate(r->backend.context,h->bytes,0,&h->block,e);if(s!=LIE_OK)goto done_host;
            if(!h->block) {s=fail(e,LIE_INVALID,"Buffered host backend returned an empty allocation");goto done_host;}
            s=buffered(r,source,h->block,e);if(s!=LIE_OK)goto done_host;h->data=h->block;
        }
    }
    s=lie_weight_source_check(source,e);
    if(s==LIE_OK) {atomic_fetch_add(&r->host_reads,1);atomic_fetch_add(&r->source_bytes,source->bytes);}
done_host:
    if(fd>=0)(void)close(fd);
    atomic_fetch_sub(&r->host_active,1);
    if(s!=LIE_OK) {
        atomic_store(&r->failed,1);h->data=NULL;lie_error cleanup={0};
        if(lie_direct_host_close(&h,&cleanup)!=LIE_OK)*out=h;
        return s;
    }
    *out=h;return LIE_OK;
}
lie_status lie_direct_reader_snapshot(lie_direct_reader *r,lie_direct_reader_state *out,lie_error *e) {
    lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing direct checkpoint reader state output");
    *out=(lie_direct_reader_state){atomic_load(&r->direct),atomic_load(&r->failed),r->turn,
        r->pending[0]+r->pending[1],atomic_load(&r->borrowers),atomic_load(&r->loans),atomic_load(&r->host_active),
        atomic_load(&r->device_reads),atomic_load(&r->host_reads),atomic_load(&r->direct_pieces),
        atomic_load(&r->buffered_pieces),atomic_load(&r->direct_refusals),atomic_load(&r->source_bytes)};
    return LIE_OK;
}
lie_status lie_direct_reader_close(lie_direct_reader **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing direct checkpoint reader handle");
    lie_direct_reader *r=*out;if(!r)return LIE_OK;lie_status s=check(r,e);if(s!=LIE_OK)return s;
    if(r->device_active || atomic_load(&r->borrowers) || atomic_load(&r->loans) || atomic_load(&r->host_active))
        return fail(e,LIE_INVALID,"Direct reader still has active device work or borrowed host reads");
    for(unsigned i=0;i<2;++i)if(r->pending[i]) {
        s=r->backend.wait(r->backend.context,i,e);if(s!=LIE_OK)return s;r->pending[i]=0;
    }
    if(r->fallback_pending) {s=r->backend.drain(r->backend.context,e);if(s!=LIE_OK)return s;r->fallback_pending=0;}
    if(r->fallback) {s=r->backend.release(r->backend.context,r->fallback,0,e);if(s!=LIE_OK)return s;r->fallback=NULL;}
    for(unsigned i=0;i<2;++i)if(r->blocks[i]) {
        s=r->backend.release(r->backend.context,r->blocks[i],1,e);if(s!=LIE_OK)return s;
        r->blocks[i]=NULL;r->pieces[i]=NULL;
    }
    free(r);*out=NULL;return LIE_OK;
}
