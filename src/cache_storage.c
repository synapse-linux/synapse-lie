/* SPDX-License-Identifier: MIT */
/* Per-layer zero/copy/retirement follows attributed TensorFold17c73e18
 * State.resize and KVCache.resized; independent model/platform-neutral C17
 * reactive ownership. Original source/notices remain in third_party/. */
#include "lie/cache_storage.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_cache_storage {
    pthread_t owner;lie_cache_storage_options options;lie_cache_storage_ops ops;void *context;
    lie_cache_plane planes[LIE_CACHE_STORAGE_PLANES];lie_cache_buffer next[LIE_CACHE_STORAGE_PLANES];
    lie_cache_storage_status status;uint32_t first,end,waiting,submitted,groups,ordered;
    uint32_t *layer_keep,*partition_ends,partitions,partition;
    lie_cache_buffer buffers[];
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static int add(uint64_t *p,uint64_t n) { if(n>UINT64_MAX-*p)return 0;*p+=n;return 1; }
static int mul(uint64_t a,uint64_t b,uint64_t *out) { if(b && a>UINT64_MAX/b)return 0;*out=a*b;return 1; }
static uint64_t bytes(lie_cache_plane p,uint32_t rows) {
    return p.element_bytes*(p.block_rows?((uint64_t)rows+p.block_rows-1)/p.block_rows:UINT64_C(1));
}
static lie_status shape(const lie_cache_storage_options *o,const lie_cache_plane *p,uint64_t *metadata,lie_error *e) {
    if(!o || !p || o->abi_version!=LIE_CACHE_STORAGE_ABI || o->struct_bytes!=sizeof(*o) || !o->layers || o->layers>4096 ||
       !o->planes || o->planes>LIE_CACHE_STORAGE_PLANES || !o->limit || !o->step || !o->budget_bytes || p[0].group)
        return fail(e,LIE_INVALID,"Invalid cache storage geometry or ABI");
    for(uint32_t i=0;i<o->planes;++i)if(!p[i].element_bytes || (i && (p[i].group<p[i-1].group || p[i].group>p[i-1].group+1)))
        return fail(e,LIE_INVALID,"Invalid cache storage plane or group order");
    for(uint32_t first=0;first<o->planes;) {
        uint32_t end=first+1;while(end<o->planes && p[end].group==p[first].group)++end;
        uint32_t seen=0;
        for(uint32_t i=first;i<end;++i) {
            if(p[i].retire_rank>=end-first || (seen & (UINT32_C(1)<<p[i].retire_rank)))
                return fail(e,LIE_INVALID,"Invalid cache storage retirement permutation");
            seen|=UINT32_C(1)<<p[i].retire_rank;
        }
        first=end;
    }
    uint64_t n;if(!mul((uint64_t)o->layers*o->planes,sizeof(lie_cache_buffer),&n) ||
       !add(&n,(uint64_t)o->layers*2u*sizeof(uint32_t)) || !add(&n,sizeof(lie_cache_storage)) || n>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Cache storage metadata overflows");
    *metadata=n;return LIE_OK;
}
lie_status lie_cache_storage_layout(const lie_cache_storage_options *o,const lie_cache_plane *p,uint32_t current,uint32_t target,uint32_t keep,lie_cache_storage_plan *out,lie_error *e) {
    uint64_t metadata;lie_status r=shape(o,p,&metadata,e);if(r!=LIE_OK)return r;
    if(!out || current>o->limit || target>o->limit || keep>current || keep>target)
        return fail(e,LIE_INVALID,"Cache resize cannot preserve the admitted prefix");
    uint64_t before=0,after=0;for(uint32_t i=0;i<o->planes;++i)if(!add(&before,bytes(p[i],current)) || !add(&after,bytes(p[i],target)))
        return fail(e,LIE_RESOURCE_LIMIT,"Cache storage layer overflows");
    lie_cache_storage_plan z={.layer_bytes=after,.metadata_bytes=metadata,.current_positions=current,.target_positions=target};
    if(!mul(before,o->layers,&z.current_bytes) || !mul(after,o->layers,&z.target_bytes))return fail(e,LIE_RESOURCE_LIMIT,"Cache storage total overflows");
    z.admitted_peak_bytes=z.current_bytes>z.target_bytes?z.current_bytes:z.target_bytes;
    if(!add(&z.admitted_peak_bytes,after))return fail(e,LIE_RESOURCE_LIMIT,"Cache storage peak overflows");
    *out=z;return LIE_OK;
}
lie_status lie_cache_storage_growth(const lie_cache_storage_options *o,const lie_cache_plane *p,uint32_t current,uint32_t needed,uint32_t keep,lie_cache_storage_plan *out,lie_error *e) {
    uint64_t metadata;lie_status r=shape(o,p,&metadata,e);if(r!=LIE_OK)return r;(void)metadata;
    if(needed>o->limit)return fail(e,LIE_RESOURCE_LIMIT,"Cache growth exceeds admitted capacity");
    uint64_t target=current;
    if(needed>current) { target=((uint64_t)needed+o->step-1)/o->step*o->step;if(target>o->limit)target=o->limit; }
    return lie_cache_storage_layout(o,p,current,(uint32_t)target,keep,out,e);
}
static lie_status owner(lie_cache_storage *s,int failed,lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing cache storage owner");
    if(!pthread_equal(s->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Cache storage belongs to another thread");
    if(!failed && s->status.phase==LIE_CACHE_STORAGE_FAILED)return fail(e,LIE_BACKEND_FAILED,"Cache storage is poisoned");
    return LIE_OK;
}
static lie_status poison(lie_cache_storage *s,lie_error *e) { s->status.phase=LIE_CACHE_STORAGE_FAILED;return fail(e,LIE_BACKEND_FAILED,"Cache storage backend operation failed; allocations retained"); }
static void start(lie_cache_storage *s,uint32_t target,uint32_t keep,lie_cache_storage_phase phase,const lie_cache_storage_plan *plan) {
    s->status.phase=phase;s->status.target=target;s->status.keep=keep;s->status.layer=s->status.group=0;
    s->status.admitted_peak_bytes=plan->admitted_peak_bytes;s->first=s->end=s->waiting=s->submitted=s->partition=0;
}
static lie_status create(const lie_cache_storage_options *o,const lie_cache_plane *p,const lie_cache_storage_ops *ops,void *context,uint32_t ordered,const uint32_t *parts,uint32_t count,lie_cache_storage **out,lie_error *e) {
    if(!out || *out || !ops || ops->abi_version!=LIE_CACHE_STORAGE_ABI || ops->struct_bytes!=sizeof(*ops) ||
       !ops->allocate || !ops->zero || !ops->copy || (!ordered && (!ops->fence || !ops->poll)) || !ops->drain || !ops->release)
        return fail(e,LIE_INVALID,"Invalid cache storage destination or callbacks");
    uint64_t metadata;lie_status r=shape(o,p,&metadata,e);if(r!=LIE_OK)return r;
    if(parts) {
        if(!count || count>o->layers)return fail(e,LIE_INVALID,"Invalid cache initialization partitions");
        uint32_t total=0;
        for(uint32_t i=0;i<count;++i) {
            if(!parts[i] || parts[i]>o->layers-total)return fail(e,LIE_INVALID,"Invalid cache initialization partition layers");
            total+=parts[i];
        }
        if(total!=o->layers)return fail(e,LIE_INVALID,"Cache initialization partitions do not cover every layer");
    } else if(count)return fail(e,LIE_INVALID,"Missing cache initialization partitions");
    uint32_t initial=o->initial<o->limit?o->initial:o->limit;lie_cache_storage_plan plan;
    r=lie_cache_storage_layout(o,p,0,initial,0,&plan,e);if(r!=LIE_OK)return r;
    /* Initial creation has no old buffers, including fixed scalar planes. */
    plan.admitted_peak_bytes=plan.target_bytes;
    if(plan.target_bytes>o->budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Initial cache storage exceeds byte budget");
    lie_cache_storage *s=calloc(1,(size_t)metadata);if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate cache storage metadata");
    s->owner=pthread_self();s->options=*o;s->ops=*ops;s->context=context;s->ordered=ordered;s->status.limit=o->limit;
    s->layer_keep=(uint32_t*)(s->buffers+(size_t)o->layers*o->planes);s->partition_ends=s->layer_keep+o->layers;
    s->partitions=parts?count:1;uint32_t end=0;
    for(uint32_t i=0;i<s->partitions;++i) { end+=parts?parts[i]:o->layers;s->partition_ends[i]=end; }
    memcpy(s->planes,p,(size_t)o->planes*sizeof(*p));s->groups=p[o->planes-1].group+1;
    start(s,initial,0,LIE_CACHE_STORAGE_INITIALIZING,&plan);*out=s;return LIE_OK;
}
lie_status lie_cache_storage_create(const lie_cache_storage_options *o,const lie_cache_plane *p,const lie_cache_storage_ops *ops,void *context,lie_cache_storage **out,lie_error *e) {
    return create(o,p,ops,context,0,NULL,0,out,e);
}
lie_status lie_cache_storage_create_ordered(const lie_cache_storage_options *o,const lie_cache_plane *p,const lie_cache_storage_ordered_ops *ops,void *context,lie_cache_storage **out,lie_error *e) {
    if(!ops || ops->abi_version!=LIE_CACHE_STORAGE_ABI || ops->struct_bytes!=sizeof(*ops))
        return fail(e,LIE_INVALID,"Invalid ordered cache storage callbacks or ABI");
    lie_cache_storage_ops ordered={LIE_CACHE_STORAGE_ABI,sizeof(ordered),ops->allocate,ops->zero,ops->copy,NULL,NULL,ops->drain,ops->retire};
    return create(o,p,&ordered,context,1,NULL,0,out,e);
}
lie_status lie_cache_storage_create_ordered_partitioned(const lie_cache_storage_options *o,const lie_cache_plane *p,const uint32_t *parts,uint32_t count,const lie_cache_storage_ordered_ops *ops,void *context,lie_cache_storage **out,lie_error *e) {
    if(!parts || !count || !ops || ops->abi_version!=LIE_CACHE_STORAGE_ABI || ops->struct_bytes!=sizeof(*ops))
        return fail(e,LIE_INVALID,"Invalid partitioned cache storage callbacks or ABI");
    lie_cache_storage_ops ordered={LIE_CACHE_STORAGE_ABI,sizeof(ordered),ops->allocate,ops->zero,ops->copy,NULL,NULL,ops->drain,ops->retire};
    return create(o,p,&ordered,context,1,parts,count,out,e);
}
lie_status lie_cache_storage_snapshot(lie_cache_storage *s,lie_cache_storage_status *out,lie_error *e) {
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing cache storage status destination");*out=s->status;return LIE_OK;
}
lie_status lie_cache_storage_step(lie_cache_storage *s,uint32_t *done,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;if(!done)return fail(e,LIE_INVALID,"Missing cache storage completion destination");
    if(s->status.phase==LIE_CACHE_STORAGE_READY) { *done=1;return LIE_OK; }
    *done=0;
    if(!s->submitted) {
        s->first=0;while(s->first<s->options.planes && s->planes[s->first].group<s->status.group)++s->first;
        s->end=s->first;while(s->end<s->options.planes && s->planes[s->end].group==s->status.group)++s->end;
        int work=0;
        for(uint32_t i=s->first;i<s->end;++i) {
            uint64_t n=bytes(s->planes[i],s->status.target);if(!n)continue;
            void *data=NULL;r=s->ops.allocate(s->context,n,&data,e);
            if(data) {
                s->next[i]=(lie_cache_buffer){data,n};
                if(!add(&s->status.live_bytes,n))return poison(s,e);
                if(s->status.live_bytes>s->status.observed_peak_bytes)s->status.observed_peak_bytes=s->status.live_bytes;
            }
            if(r!=LIE_OK || !data || s->status.live_bytes>s->options.budget_bytes)return poison(s,e);
            r=s->ops.zero(s->context,s->next[i],e);if(r!=LIE_OK)return poison(s,e);work=1;
        }
        for(uint32_t i=s->first;i<s->end;++i) {
            uint64_t n=s->planes[i].block_rows?bytes(s->planes[i],s->layer_keep[s->status.layer]):0;
            lie_cache_buffer old=s->buffers[(size_t)s->status.layer*s->options.planes+i];
            if(n) { if(n>old.bytes || n>s->next[i].bytes)return poison(s,e);r=s->ops.copy(s->context,s->next[i],old,n,e);if(r!=LIE_OK)return poison(s,e);work=1; }
        }
        s->submitted=1;s->waiting=(uint32_t)(work && !s->ordered);
        if(s->waiting) { r=s->ops.fence(s->context,e);if(r!=LIE_OK)return poison(s,e);return LIE_OK; }
    }
    if(s->waiting) {
        uint32_t ready=0;r=s->ops.poll(s->context,&ready,e);if(r!=LIE_OK || ready>1)return poison(s,e);if(!ready)return LIE_OK;s->waiting=0;
    }
    for(uint32_t rank=0;rank<s->end-s->first;++rank) {
        uint32_t i=s->first;while(s->planes[i].retire_rank!=rank)++i;
        lie_cache_buffer *old=&s->buffers[(size_t)s->status.layer*s->options.planes+i];
        if(old->data) { r=s->ops.release(s->context,*old,e);if(r!=LIE_OK)return poison(s,e);s->status.live_bytes-=old->bytes; }
        *old=s->next[i];s->next[i]=(lie_cache_buffer){0};
    }
    s->submitted=0;
    int resize=s->status.phase==LIE_CACHE_STORAGE_RESIZING,complete=0;
    if(resize) {
        if(++s->status.group==s->groups) { s->status.group=0;++s->status.layer; }
        complete=s->status.layer==s->options.layers;
    }else {
        if(++s->status.layer==s->partition_ends[s->partition]) {
            s->status.layer=s->partition?s->partition_ends[s->partition-1]:0;
            if(++s->status.group==s->groups) {
                s->status.group=0;s->status.layer=s->partition_ends[s->partition];++s->partition;
            }
        }
        complete=s->partition==s->partitions;
    }
    if(complete) {
        s->status.layer=s->options.layers;s->status.group=0;s->status.positions=s->status.target;
        s->status.phase=LIE_CACHE_STORAGE_READY;s->status.version+=(uint64_t)resize;*done=1;
    }
    return LIE_OK;
}
static lie_status begin(lie_cache_storage *s,uint32_t target,uint32_t keep,const uint32_t *frontiers,lie_error *e) {
    if(s->status.phase!=LIE_CACHE_STORAGE_READY || s->status.holds || s->status.version==UINT64_MAX)
        return fail(e,LIE_INVALID,"Cache storage cannot resize with live loans or work");
    lie_cache_storage_plan plan;lie_status r=lie_cache_storage_layout(&s->options,s->planes,s->status.positions,target,keep,&plan,e);if(r!=LIE_OK)return r;
    if(plan.admitted_peak_bytes>s->options.budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Cache relocation peak exceeds byte budget");
    for(uint32_t i=0;i<s->options.layers;++i)s->layer_keep[i]=frontiers?frontiers[i]:keep;
    start(s,target,keep,LIE_CACHE_STORAGE_RESIZING,&plan);return LIE_OK;
}
lie_status lie_cache_storage_resize(lie_cache_storage *s,uint32_t target,uint32_t keep,lie_error *e) { lie_status r=owner(s,0,e);return r==LIE_OK?begin(s,target,keep,NULL,e):r; }
lie_status lie_cache_storage_ensure(lie_cache_storage *s,uint32_t needed,uint32_t keep,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(s->status.phase!=LIE_CACHE_STORAGE_READY || s->status.holds)return fail(e,LIE_INVALID,"Cache storage cannot grow with live loans or work");
    lie_cache_storage_plan p;r=lie_cache_storage_growth(&s->options,s->planes,s->status.positions,needed,keep,&p,e);if(r!=LIE_OK)return r;
    return p.target_positions==s->status.positions?LIE_OK:begin(s,p.target_positions,keep,NULL,e);
}
static lie_status frontier_max(lie_cache_storage *s,const uint32_t *keep,uint32_t count,uint32_t *out,lie_error *e) {
    if(!keep || count!=s->options.layers)return fail(e,LIE_INVALID,"Invalid cache layer frontiers");
    uint32_t maximum=0;for(uint32_t i=0;i<count;++i)if(keep[i]>maximum)maximum=keep[i];
    *out=maximum;return LIE_OK;
}
lie_status lie_cache_storage_resize_layers(lie_cache_storage *s,uint32_t target,const uint32_t *keep,uint32_t count,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;uint32_t maximum;
    r=frontier_max(s,keep,count,&maximum,e);return r==LIE_OK?begin(s,target,maximum,keep,e):r;
}
lie_status lie_cache_storage_ensure_layers(lie_cache_storage *s,uint32_t needed,const uint32_t *keep,uint32_t count,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(s->status.phase!=LIE_CACHE_STORAGE_READY || s->status.holds)return fail(e,LIE_INVALID,"Cache storage cannot grow with live loans or work");
    uint32_t maximum;r=frontier_max(s,keep,count,&maximum,e);if(r!=LIE_OK)return r;
    lie_cache_storage_plan p;r=lie_cache_storage_growth(&s->options,s->planes,s->status.positions,needed,maximum,&p,e);if(r!=LIE_OK)return r;
    return p.target_positions==s->status.positions?LIE_OK:begin(s,p.target_positions,maximum,keep,e);
}
lie_status lie_cache_storage_borrow(lie_cache_storage *s,uint32_t layer,uint32_t plane,lie_cache_buffer *out,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!out || s->status.phase!=LIE_CACHE_STORAGE_READY || layer>=s->options.layers || plane>=s->options.planes)return fail(e,LIE_INVALID,"Cache buffer is not available");
    *out=s->buffers[(size_t)layer*s->options.planes+plane];return LIE_OK;
}
lie_status lie_cache_storage_hold(lie_cache_storage *s,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;if(s->status.phase!=LIE_CACHE_STORAGE_READY || s->status.holds==UINT32_MAX)return fail(e,LIE_INVALID,"Cache storage cannot acquire a hold");++s->status.holds;return LIE_OK;
}
lie_status lie_cache_storage_release(lie_cache_storage *s,lie_error *e) {
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;if(!s->status.holds)return fail(e,LIE_INVALID,"Cache storage has no hold");--s->status.holds;return LIE_OK;
}
lie_status lie_cache_storage_cancel(lie_cache_storage *s,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;if(s->status.phase!=LIE_CACHE_STORAGE_INITIALIZING && s->status.phase!=LIE_CACHE_STORAGE_RESIZING)return fail(e,LIE_INVALID,"Cache storage has no pending resize");s->status.phase=LIE_CACHE_STORAGE_FAILED;return LIE_OK;
}
lie_status lie_cache_storage_close(lie_cache_storage **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing cache storage retirement handle");
    lie_cache_storage *s=*out;if(!s)return LIE_OK;
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;
    if(s->status.holds || (s->status.phase!=LIE_CACHE_STORAGE_READY && s->status.phase!=LIE_CACHE_STORAGE_FAILED))return fail(e,LIE_INVALID,"Cache storage still has live loans or work");
    s->status.phase=LIE_CACHE_STORAGE_FAILED;r=s->ops.drain(s->context,e);if(r!=LIE_OK)return poison(s,e);
    for(uint32_t i=0;i<s->options.planes;++i)if(s->next[i].data) { r=s->ops.release(s->context,s->next[i],e);if(r!=LIE_OK)return poison(s,e);s->status.live_bytes-=s->next[i].bytes;s->next[i]=(lie_cache_buffer){0}; }
    for(size_t i=0;i<(size_t)s->options.layers*s->options.planes;++i)if(s->buffers[i].data) { r=s->ops.release(s->context,s->buffers[i],e);if(r!=LIE_OK)return poison(s,e);s->status.live_bytes-=s->buffers[i].bytes;s->buffers[i]=(lie_cache_buffer){0}; }
    if(s->ordered) { r=s->ops.drain(s->context,e);if(r!=LIE_OK)return poison(s,e); }
    free(s);*out=NULL;return LIE_OK;
}
