/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/qwen_q2_panel_owner.h"
#include "lie/qwen_matrix.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct {
    lie_qwen_q2_panel_view view;
    size_t source_extent;
} panel_slot;
struct lie_qwen_q2_panel_owner {
    lie_gpu_resources *source_root, *mirror_root;
    lie_host_allocator allocator;
    pthread_t creator;
    lie_qwen_q2_panel_info info;
    panel_slot slots[LIE_QWEN_Q2_PANEL_MAX_SLOTS];
    uint64_t tickets[LIE_QWEN_Q2_PANEL_MAX_BORROWS], next_ticket;
    bool busy, source_pinned;
};
static lie_status fail(lie_error *e, lie_status rc, const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return rc;
}
bool lie_qwen_q2_panel_plan_make(uint32_t type,size_t m,size_t k,
    uint32_t experts,lie_qwen_q2_panel_plan *out) {
    if(!out||type!=LIE_GGUF_Q2_K||m!=2560||k!=640||experts!=512)return false;
    const size_t source_bytes=m*((k+255)/256)*84*experts;
    const lie_qwen_q2_panel_plan p={.abi_version=1,.storage_type=type,
      .m=2560,.logical_k=640,.physical_k=768,.experts=512,
      .panel_rows=128,.panel_bytes=32256,.pack_grid=10240,.pack_threads=256,
      .source_bytes=source_bytes,.mirror_bytes=source_bytes};
    *out=p;return true;
}
bool lie_qwen_q2_panel_plan_valid(const lie_qwen_q2_panel_plan *p) {
    lie_qwen_q2_panel_plan e;
    return p&&lie_qwen_q2_panel_plan_make(p->storage_type,p->m,p->logical_k,p->experts,&e)&&
      p->abi_version==e.abi_version&&p->physical_k==e.physical_k&&
      p->panel_rows==e.panel_rows&&p->panel_bytes==e.panel_bytes&&
      p->pack_grid==e.pack_grid&&p->pack_threads==e.pack_threads&&
      p->source_bytes==e.source_bytes&&p->mirror_bytes==e.mirror_bytes;
}
static lie_status enter(lie_qwen_q2_panel_owner *o,lie_error *e) {
    if(!o)return fail(e,LIE_INVALID,"Missing Q2 panel owner");
    if(!pthread_equal(o->creator,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Q2 panels belong to another owner");
    if(o->busy)return fail(e,LIE_BACKEND_FAILED,"Q2 panel callback reentry");
    o->busy=true;return LIE_OK;
}
static lie_status active(lie_qwen_q2_panel_owner *o,lie_error *e) {
    if(o->info.failed||o->info.closing)
        return fail(e,LIE_BACKEND_FAILED,"Q2 panel owner cannot accept work");
    lie_gpu_resource_info source,mirror;
    lie_status rc=lie_gpu_resources_inspect(o->source_root,&source,e);
    if(!rc)rc=lie_gpu_resources_inspect(o->mirror_root,&mirror,e);
    if(rc)return rc;
    if(source.failed||source.closing||mirror.failed||mirror.closing||
       source.device!=mirror.device||source.stream!=mirror.stream) {
        o->info.failed=true;
        return fail(e,LIE_BACKEND_FAILED,"Q2 panel resource root is unavailable");
    }
    return LIE_OK;
}
static void deallocate(lie_host_allocator a,void *p) {
    if(a.release)a.release(a.context,p);else free(p);
}
lie_status lie_qwen_q2_panel_owner_open(lie_gpu_resources *parent,
    lie_gpu_resources **child,const lie_qwen_q2_panel_options *q,
    lie_qwen_q2_panel_owner **out,lie_error *e) {
    if(!parent||!child||!*child||parent==*child||!q||!out||*out||
       q->abi_version!=LIE_QWEN_Q2_PANEL_OWNER_ABI||q->struct_bytes!=sizeof(*q)||
       !q->generation||!q->slots||q->slots>LIE_QWEN_Q2_PANEL_MAX_SLOTS||
       !q->mirror_budget||!!q->allocator.allocate!=!!q->allocator.release)
        return fail(e,LIE_INVALID,"Invalid Q2 panel owner options");
    lie_gpu_resource_info p,c;
    lie_status rc=lie_gpu_resources_inspect(parent,&p,e);
    if(!rc)rc=lie_gpu_resources_inspect(*child,&c,e);
    if(rc)return rc;
    if(p.failed||p.closing||c.failed||c.closing||c.resources||
       p.device!=c.device||p.stream!=c.stream)
        return fail(e,LIE_INVALID,"Q2 panel roots are not empty and compatible");
    lie_qwen_q2_panel_owner *o=q->allocator.allocate?
        q->allocator.allocate(q->allocator.context,sizeof(*o)):malloc(sizeof(*o));
    if(!o)return fail(e,LIE_RESOURCE_LIMIT,"Q2 panel metadata allocation failed");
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
static bool span(const void *p,size_t bytes) {
    const uintptr_t a=(uintptr_t)p;
    return a&&!(a&3)&&bytes&&a<=UINTPTR_MAX-bytes;
}
static bool disjoint(const void *a,size_t an,const void *b,size_t bn) {
    return (uintptr_t)a+an<=(uintptr_t)b||(uintptr_t)b+bn<=(uintptr_t)a;
}
static uint64_t monotonic_ns(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;
    return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void elapsed(lie_qwen_q2_panel_owner *o,uint64_t start) {
    const uint64_t end=monotonic_ns();
    if(!start||!end||end<start){o->info.preparation_time_valid=false;return;}
    const uint64_t n=end-start;
    o->info.preparation_ns=n>UINT64_MAX-o->info.preparation_ns?
        UINT64_MAX:o->info.preparation_ns+n;
}
lie_status lie_qwen_q2_panel_prepare(lie_qwen_q2_panel_owner *o,uint32_t slot,
    const lie_qwen_q2_panel_source *s,lie_qwen_q2_panel_enqueue pack,void *ctx,
    lie_qwen_q2_panel_view *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);if(rc)goto done;
    if(o->info.sealed||!s||!pack||!out||slot>=o->info.slots||
       s->generation!=o->info.generation) {
        rc=fail(e,LIE_INVALID,"Invalid or sealed Q2 panel preparation");goto done;
    }
    lie_qwen_q2_panel_plan plan;
    if(!lie_qwen_q2_panel_plan_make(s->storage_type,s->m,s->k,s->experts,&plan)) {
        rc=fail(e,LIE_UNSUPPORTED,"Q2 panel source shape is unsupported");goto done;
    }
    if(s->source_bytes<plan.source_bytes||!span(s->source,s->source_bytes)) {
        rc=fail(e,LIE_INVALID,"Invalid Q2 panel source span");goto done;
    }
    rc=lie_gpu_resources_validate_span(o->source_root,LIE_GPU_DEVICE,
        s->source,s->source_bytes,e);
    if(rc)goto done;
    panel_slot *entry=&o->slots[slot];
    if(entry->view.mirror) {
        if(entry->view.source!=s->source||entry->source_extent!=s->source_bytes) {
            rc=fail(e,LIE_INVALID,"Q2 panel slot already binds another source");goto done;
        }
        if(o->info.reuse_hits!=UINT64_MAX)++o->info.reuse_hits;
        *out=entry->view;goto done;
    }
    for(uint32_t i=0;i<o->info.slots;++i)if(o->slots[i].view.source==s->source) {
        rc=fail(e,LIE_INVALID,"Q2 panel source already binds another slot");goto done;
    }
    if(o->info.allocated_bytes>o->info.mirror_budget||
       plan.mirror_bytes>o->info.mirror_budget-o->info.allocated_bytes) {
        rc=fail(e,LIE_RESOURCE_LIMIT,"Q2 panel mirror budget is insufficient");goto done;
    }
    const uint64_t start=monotonic_ns();
    const lie_gpu_resource_request request={.kind=LIE_GPU_DEVICE,
        .bytes=plan.mirror_bytes,.release_order=100,.zero=false};
    void *mirror=NULL;
    rc=lie_gpu_resources_take(o->mirror_root,&request,&mirror,e);
    lie_gpu_resource_info info;
    const lie_status inspected=lie_gpu_resources_inspect(o->mirror_root,&info,e);
    if(!inspected)o->info.allocated_bytes=info.device_bytes;
    if(!rc&&inspected)rc=inspected;
    if(!rc&&(!span(mirror,plan.mirror_bytes)||
       !disjoint(s->source,s->source_bytes,mirror,plan.mirror_bytes)))
        rc=fail(e,LIE_BACKEND_FAILED,"Invalid or overlapping Q2 panel allocation");
    if(!rc) {
        if(o->info.pack_calls!=UINT64_MAX)++o->info.pack_calls;
        rc=pack(ctx,s,mirror,&plan,info.stream,e);
    }
    if(!rc)rc=lie_gpu_resources_synchronize(o->mirror_root,e);
    elapsed(o,start);
    if(rc){o->info.failed=true;goto done;}
    entry->view=(lie_qwen_q2_panel_view){s->source,mirror,plan,s->generation};
    entry->source_extent=s->source_bytes;
    ++o->info.ready_slots;o->info.ready_bytes+=plan.mirror_bytes;
    *out=entry->view;
done:
    o->busy=false;return rc;
}
lie_status lie_qwen_q2_panel_seal(lie_qwen_q2_panel_owner *o,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);if(!rc)o->info.sealed=true;
    o->busy=false;return rc;
}
static int ticket_index(lie_qwen_q2_panel_owner *o,const lie_qwen_q2_panel_borrow *b) {
    if(!b||b->owner!=o||!b->ticket||b->generation!=o->info.generation)return -1;
    for(unsigned i=0;i<LIE_QWEN_Q2_PANEL_MAX_BORROWS;++i)
        if(o->tickets[i]==b->ticket)return (int)i;
    return -1;
}
lie_status lie_qwen_q2_panel_acquire(lie_qwen_q2_panel_owner *o,
    lie_qwen_q2_panel_borrow *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);if(rc)goto done;
    if(!out||out->owner||out->ticket||out->generation||!o->info.sealed) {
        rc=fail(e,LIE_INVALID,"Invalid or unsealed Q2 panel borrow");goto done;
    }
    if(o->info.borrowers==LIE_QWEN_Q2_PANEL_MAX_BORROWS||o->next_ticket==UINT64_MAX) {
        rc=fail(e,LIE_RESOURCE_LIMIT,"Q2 panel borrow capacity exceeded");goto done;
    }
    rc=lie_gpu_resources_begin_scope(o->mirror_root,e);if(rc)goto done;
    for(unsigned i=0;i<LIE_QWEN_Q2_PANEL_MAX_BORROWS;++i)if(!o->tickets[i]) {
        const uint64_t ticket=o->next_ticket++;
        o->tickets[i]=ticket;++o->info.borrowers;
        *out=(lie_qwen_q2_panel_borrow){.generation=o->info.generation,
            .ticket=ticket,.owner=o};break;
    }
done:
    o->busy=false;return rc;
}
lie_status lie_qwen_q2_panel_drop(lie_qwen_q2_panel_owner *o,
    lie_qwen_q2_panel_borrow *b,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    const int at=ticket_index(o,b);
    if(at<0)rc=fail(e,LIE_INVALID,"Q2 panel borrow is not active");
    else {
        rc=lie_gpu_resources_end_scope(o->mirror_root,e);
        if(!rc){o->tickets[at]=0;--o->info.borrowers;*b=(lie_qwen_q2_panel_borrow){0};}
    }
    o->busy=false;return rc;
}
lie_status lie_qwen_q2_panel_lookup(lie_qwen_q2_panel_owner *o,
    const lie_qwen_q2_panel_borrow *b,uint32_t slot,const void *source,
    const lie_qwen_routed_request *r,uint32_t rows,bool ordinary,bool target,
    lie_qwen_q2_panel_view *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    rc=active(o,e);if(rc)goto done;
    if(!out||slot>=o->info.slots||!source||!o->info.sealed||ticket_index(o,b)<0) {
        rc=fail(e,LIE_INVALID,"Invalid Q2 panel borrowed view");goto done;
    }
    if(!target||!ordinary||rows!=2048||
       !lie_qwen_routed_q2_down_diagnostic_eligible(r)||
       !o->slots[slot].view.mirror) {
        rc=fail(e,LIE_UNSUPPORTED,"Q2 panel view is unavailable for this forward");goto done;
    }
    if(source!=o->slots[slot].view.source) {
        rc=fail(e,LIE_INVALID,"Q2 panel source identity differs");goto done;
    }
    *out=o->slots[slot].view;
done:
    o->busy=false;return rc;
}
lie_status lie_qwen_q2_panel_inspect(lie_qwen_q2_panel_owner *o,
    lie_qwen_q2_panel_info *out,lie_error *e) {
    lie_status rc=enter(o,e);if(rc)return rc;
    if(!out)rc=fail(e,LIE_INVALID,"Missing Q2 panel status output");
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
lie_status lie_qwen_q2_panel_close(lie_qwen_q2_panel_owner **out,lie_error *e) {
    if(!out||!*out)return fail(e,LIE_INVALID,"Missing Q2 panel close owner");
    lie_qwen_q2_panel_owner *o=*out;
    lie_status rc=enter(o,e);if(rc)return rc;
    if(o->info.borrowers) {
        rc=fail(e,LIE_INVALID,"Q2 panels are still borrowed by executors or graphs");goto done;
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
