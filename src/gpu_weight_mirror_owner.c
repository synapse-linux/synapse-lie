/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/gpu_weight_mirror_owner.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct {
    lie_gpu_weight_mirror_view view;
} panel_slot;
struct lie_gpu_weight_mirror_owner {
    lie_gpu_resources *source_root, *mirror_root;
    lie_host_allocator allocator;
    pthread_t creator;
    lie_gpu_weight_mirror_info info;
    panel_slot slots[LIE_GPU_WEIGHT_MIRROR_MAX_SLOTS];
    uint32_t source_order[LIE_GPU_WEIGHT_MIRROR_MAX_SLOTS];
    uint64_t tickets[LIE_GPU_WEIGHT_MIRROR_MAX_BORROWS], next_ticket;
    bool busy, source_pinned;
};
static lie_status fail(lie_error *e, lie_status rc, const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return rc;
}
static lie_status enter(lie_gpu_weight_mirror_owner *o,lie_error *e) {
    if(!o)return fail(e,LIE_INVALID,"Missing Weight mirror owner");
    if(!pthread_equal(o->creator,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Weight mirrors belong to another owner");
    if(o->busy)return fail(e,LIE_BACKEND_FAILED,"Weight mirror callback reentry");
    o->busy=true;return LIE_OK;
}
static lie_status active(lie_gpu_weight_mirror_owner *o,lie_error *e) {
    if(o->info.failed||o->info.closing)
        return fail(e,LIE_BACKEND_FAILED,"Weight mirror owner cannot accept work");
    lie_gpu_resource_info source,mirror;
    lie_status rc=lie_gpu_resources_inspect(o->source_root,&source,e);
    if(!rc)rc=lie_gpu_resources_inspect(o->mirror_root,&mirror,e);
    if(rc)return rc;
    if(source.failed||source.closing||mirror.failed||mirror.closing||
       source.device!=mirror.device||source.stream!=mirror.stream) {
        o->info.failed=true;
        return fail(e,LIE_BACKEND_FAILED,"Weight mirror resource root is unavailable");
    }
    return LIE_OK;
}
static void deallocate(lie_host_allocator a,void *p) {
    if(a.release)a.release(a.context,p);else free(p);
}
lie_status lie_gpu_weight_mirror_owner_open(lie_gpu_resources *parent,
    lie_gpu_resources **child,const lie_gpu_weight_mirror_options *q,
    lie_gpu_weight_mirror_owner **out,lie_error *e) {
    if(!parent||!child||!*child||parent==*child||!q||!out||*out||
       q->abi_version!=LIE_GPU_WEIGHT_MIRROR_OWNER_ABI||q->struct_bytes!=sizeof(*q)||
       !q->generation||!q->slots||q->slots>LIE_GPU_WEIGHT_MIRROR_MAX_SLOTS||
       !q->mirror_budget||!!q->allocator.allocate!=!!q->allocator.release)
        return fail(e,LIE_INVALID,"Invalid Weight mirror owner options");
    lie_gpu_resource_info p,c;
    lie_status rc=lie_gpu_resources_inspect(parent,&p,e);
    if(!rc)rc=lie_gpu_resources_inspect(*child,&c,e);
    if(rc)return rc;
    if(p.failed||p.closing||c.failed||c.closing||c.resources||
       p.device!=c.device||p.stream!=c.stream)
        return fail(e,LIE_INVALID,"Weight mirror roots are not empty and compatible");
    lie_gpu_weight_mirror_owner *o=q->allocator.allocate?
        q->allocator.allocate(q->allocator.context,sizeof(*o)):malloc(sizeof(*o));
    if(!o)return fail(e,LIE_RESOURCE_LIMIT,"Weight mirror metadata allocation failed");
    memset(o,0,sizeof(*o));
    rc=lie_gpu_resources_begin_scope(parent,e);
    if(rc){deallocate(q->allocator,o);return rc;}
    o->source_root=parent;o->mirror_root=*child;o->source_pinned=true;
    o->allocator=q->allocator;o->creator=pthread_self();o->next_ticket=1;
    o->info.generation=q->generation;o->info.slots=q->slots;
    o->info.mirror_budget=q->mirror_budget;
    o->info.preparation_time_valid=true;
    *child=NULL;*out=o;return LIE_OK;
}
static bool span(const void *p,size_t bytes,uint32_t alignment) {
    const uintptr_t a=(uintptr_t)p;
    return a&&alignment>=4&&!(alignment&(alignment-1))&&!(a&(alignment-1))&&
        bytes&&a<=UINTPTR_MAX-bytes;
}
static bool disjoint(const void *a,size_t an,const void *b,size_t bn) {
    return (uintptr_t)a+an<=(uintptr_t)b||(uintptr_t)b+bn<=(uintptr_t)a;
}
static uint64_t monotonic_ns(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void elapsed(lie_gpu_weight_mirror_owner *o,uint64_t start) {
    const uint64_t end=monotonic_ns();
    if(!start||!end||end<start){o->info.preparation_time_valid=false;return;}
    const uint64_t n=end-start;
    o->info.preparation_ns=n>UINT64_MAX-o->info.preparation_ns?
        UINT64_MAX:o->info.preparation_ns+n;
}
lie_status lie_gpu_weight_mirror_prepare(lie_gpu_weight_mirror_owner *o,uint32_t slot,
    const lie_gpu_weight_mirror_source *s,lie_gpu_weight_mirror_enqueue pack,void *ctx,
    lie_gpu_weight_mirror_view *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);if(rc)goto done;
    if(o->info.sealed||!s||!pack||!out||slot>=o->info.slots||
       s->generation!=o->info.generation) {
        rc=fail(e,LIE_INVALID,"Invalid or sealed weight mirror preparation");goto done;
    }
    if(!s->layout||!s->mirror_bytes||
       !span(s->source,s->source_bytes,s->alignment)) {
        rc=fail(e,LIE_INVALID,"Invalid weight mirror source descriptor");goto done;
    }
    rc=lie_gpu_resources_validate_span(o->source_root,LIE_GPU_DEVICE,
        s->source,s->source_bytes,e);
    if(rc)goto done;
    panel_slot *entry=&o->slots[slot];
    if(entry->view.mirror) {
        if(entry->view.source!=s->source||entry->view.source_bytes!=s->source_bytes||
           entry->view.mirror_bytes!=s->mirror_bytes||entry->view.layout!=s->layout||
           entry->view.alignment!=s->alignment) {
            rc=fail(e,LIE_INVALID,"Weight mirror slot already binds another source");goto done;
        }
        if(o->info.reuse_hits!=UINT64_MAX)++o->info.reuse_hits;
        *out=entry->view;goto done;
    }
    for(uint32_t i=0;i<o->info.slots;++i)if(o->slots[i].view.source==s->source) {
        rc=fail(e,LIE_INVALID,"Weight mirror source already binds another slot");goto done;
    }
    if(o->info.allocated_bytes>o->info.mirror_budget||
       s->mirror_bytes>o->info.mirror_budget-o->info.allocated_bytes) {
        rc=fail(e,LIE_RESOURCE_LIMIT,"Weight mirror budget is insufficient");goto done;
    }
    const uint64_t start=monotonic_ns();
    const lie_gpu_resource_request request={.kind=LIE_GPU_DEVICE,
        .bytes=s->mirror_bytes,.release_order=100,.zero=false};
    void *mirror=NULL;
    rc=lie_gpu_resources_take(o->mirror_root,&request,&mirror,e);
    lie_gpu_resource_info info;
    const lie_status inspected=lie_gpu_resources_inspect(o->mirror_root,&info,e);
    if(!inspected)o->info.allocated_bytes=info.device_bytes;
    if(!rc&&inspected)rc=inspected;
    if(!rc&&(!span(mirror,s->mirror_bytes,s->alignment)||
       !disjoint(s->source,s->source_bytes,mirror,s->mirror_bytes)))
        rc=fail(e,LIE_BACKEND_FAILED,"Invalid or overlapping weight mirror allocation");
    for(uint32_t i=0;!rc&&i<o->info.slots;++i) {
        const lie_gpu_weight_mirror_view *v=&o->slots[i].view;
        if(v->mirror&&(!disjoint(mirror,s->mirror_bytes,v->source,v->source_bytes)||
           !disjoint(mirror,s->mirror_bytes,v->mirror,v->mirror_bytes)||
           !disjoint(s->source,s->source_bytes,v->mirror,v->mirror_bytes)))
            rc=fail(e,LIE_BACKEND_FAILED,"Weight mirror allocation overlaps another slot");
    }
    if(!rc) {
        if(o->info.pack_calls!=UINT64_MAX)++o->info.pack_calls;
        rc=pack(ctx,s,mirror,info.stream,e);
    }
    if(!rc)rc=lie_gpu_resources_synchronize(o->mirror_root,e);
    elapsed(o,start);
    if(rc){o->info.failed=true;goto done;}
    entry->view=(lie_gpu_weight_mirror_view){.source=s->source,.mirror=mirror,
        .source_bytes=s->source_bytes,.mirror_bytes=s->mirror_bytes,
        .generation=s->generation,.layout=s->layout,.alignment=s->alignment};
    ++o->info.ready_slots;o->info.ready_bytes+=s->mirror_bytes;
    *out=entry->view;
done:
    o->busy=false;return rc;
}
lie_status lie_gpu_weight_mirror_seal(lie_gpu_weight_mirror_owner *o,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);
    if(!rc) {
        uint32_t count=0;
        for(uint32_t slot=0;slot<o->info.slots;++slot) {
            if(!o->slots[slot].view.mirror)continue;
            uint32_t at=count;
            while(at&&(uintptr_t)o->slots[o->source_order[at-1]].view.source>
                       (uintptr_t)o->slots[slot].view.source) {
                o->source_order[at]=o->source_order[at-1];--at;
            }
            o->source_order[at]=slot;++count;
        }
        o->info.sealed=true;
    }
    o->busy=false;return rc;
}
static int ticket_index(lie_gpu_weight_mirror_owner *o,const lie_gpu_weight_mirror_borrow *b) {
    if(!b||b->owner!=o||!b->ticket||b->generation!=o->info.generation)return -1;
    for(unsigned i=0;i<LIE_GPU_WEIGHT_MIRROR_MAX_BORROWS;++i)
        if(o->tickets[i]==b->ticket)return (int)i;
    return -1;
}
lie_status lie_gpu_weight_mirror_acquire(lie_gpu_weight_mirror_owner *o,
    lie_gpu_weight_mirror_borrow *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);if(rc)goto done;
    if(!out||out->owner||out->ticket||out->generation||!o->info.sealed) {
        rc=fail(e,LIE_INVALID,"Invalid or unsealed Weight mirror borrow");goto done;
    }
    if(o->info.borrowers==LIE_GPU_WEIGHT_MIRROR_MAX_BORROWS||o->next_ticket==UINT64_MAX) {
        rc=fail(e,LIE_RESOURCE_LIMIT,"Weight mirror borrow capacity exceeded");goto done;
    }
    rc=lie_gpu_resources_begin_scope(o->mirror_root,e);if(rc)goto done;
    for(unsigned i=0;i<LIE_GPU_WEIGHT_MIRROR_MAX_BORROWS;++i)if(!o->tickets[i]) {
        const uint64_t ticket=o->next_ticket++;
        o->tickets[i]=ticket;++o->info.borrowers;
        *out=(lie_gpu_weight_mirror_borrow){.generation=o->info.generation,
            .ticket=ticket,.owner=o};break;
    }
done:
    o->busy=false;return rc;
}
lie_status lie_gpu_weight_mirror_drop(lie_gpu_weight_mirror_owner *o,
    lie_gpu_weight_mirror_borrow *b,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    const int at=ticket_index(o,b);
    if(at<0)rc=fail(e,LIE_INVALID,"Weight mirror borrow is not active");
    else {
        rc=lie_gpu_resources_end_scope(o->mirror_root,e);
        if(!rc){o->tickets[at]=0;--o->info.borrowers;*b=(lie_gpu_weight_mirror_borrow){0};}
    }
    o->busy=false;return rc;
}
lie_status lie_gpu_weight_mirror_lookup(lie_gpu_weight_mirror_owner *o,
    const lie_gpu_weight_mirror_borrow *b,uint32_t slot,const void *source,
    lie_gpu_weight_mirror_view *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);if(rc)goto done;
    if(!out||slot>=o->info.slots||!source||!o->info.sealed||ticket_index(o,b)<0) {
        rc=fail(e,LIE_INVALID,"Invalid Weight mirror borrowed view");goto done;
    }
    if(!o->slots[slot].view.mirror) {
        rc=fail(e,LIE_UNSUPPORTED,"Weight mirror view is unavailable for this forward");goto done;
    }
    if(source!=o->slots[slot].view.source) {
        rc=fail(e,LIE_INVALID,"Weight mirror source identity differs");goto done;
    }
    *out=o->slots[slot].view;
done:
    o->busy=false;return rc;
}
lie_status lie_gpu_weight_mirror_find(lie_gpu_weight_mirror_owner *o,
    const lie_gpu_weight_mirror_borrow *b,const void *source,
    lie_gpu_weight_mirror_view *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);if(rc)goto done;
    if(!out||!source||!o->info.sealed||ticket_index(o,b)<0) {
        rc=fail(e,LIE_INVALID,"Invalid weight mirror source lookup");goto done;
    }
    uint32_t low=0,high=o->info.ready_slots;
    while(low<high) {
        const uint32_t mid=low+(high-low)/2;
        const lie_gpu_weight_mirror_view *v=&o->slots[o->source_order[mid]].view;
        if((uintptr_t)v->source<(uintptr_t)source)low=mid+1;else high=mid;
    }
    if(low==o->info.ready_slots||o->slots[o->source_order[low]].view.source!=source)
        rc=fail(e,LIE_UNSUPPORTED,"No immutable mirror for this original source");
    else *out=o->slots[o->source_order[low]].view;
done:
    o->busy=false;return rc;
}
lie_status lie_gpu_weight_mirror_inspect(lie_gpu_weight_mirror_owner *o,
    lie_gpu_weight_mirror_info *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    if(!out)rc=fail(e,LIE_INVALID,"Missing Weight mirror status output");
    else {
        if(o->mirror_root) {
            lie_gpu_resource_info info;
            rc=lie_gpu_resources_inspect(o->mirror_root,&info,e);
            if(!rc)o->info.allocated_bytes=info.device_bytes;
        } else o->info.allocated_bytes=0;
        if(!rc)*out=o->info;
    }
    o->busy=false;return rc;
}
lie_status lie_gpu_weight_mirror_close(lie_gpu_weight_mirror_owner **out,lie_error *e) {
    if(!out||!*out)return fail(e,LIE_INVALID,"Missing Weight mirror close owner");
    lie_gpu_weight_mirror_owner *o=*out;
    lie_status rc=enter(o,e);if(rc)return rc;
    if(o->info.borrowers) {
        rc=fail(e,LIE_INVALID,"Weight mirrors are still borrowed by executors or graphs");goto done;
    }
    o->info.closing=true;
    if(o->mirror_root) {
        rc=lie_gpu_resources_close(&o->mirror_root,e);
        if(rc){o->info.failed=true;goto done;}
    }
    if(o->source_pinned) {
        rc=lie_gpu_resources_end_scope(o->source_root,e);if(rc)goto done;
        o->source_pinned=false;
    }
    deallocate(o->allocator,o);*out=NULL;return LIE_OK;
done:
    o->busy=false;return rc;
}
