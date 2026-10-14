/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_workspace.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_qwen4exp_workspace {
    lie_cuda_memory *memory;
    lie_cuda_qwen4exp_workspace_layout layout;
    void *base,*stream;
    uint32_t pinned,retired;
};

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int power_of_two(uint32_t x) { return x && !(x&(x-1u)); }
static int add_u64(uint64_t a,uint64_t b,uint64_t *out) {
    if(b>UINT64_MAX-a)return 0;
    *out=a+b;return 1;
}
static int align_u64(uint64_t value,uint32_t alignment,uint64_t *out) {
    uint64_t mask=(uint64_t)alignment-1u;
    if(value>UINT64_MAX-mask)return 0;
    *out=(value+mask)&~mask;return 1;
}
static int live_overlap(const lie_cuda_qwen4exp_workspace_request *a,
                       const lie_cuda_qwen4exp_workspace_request *b) {
    return a->first_use<=b->last_use&&b->first_use<=a->last_use;
}
static int byte_overlap(uint64_t a,uint64_t an,uint64_t b,uint64_t bn) {
    return an&&bn&&(a<b?b-a<an:a-b<bn);
}

lie_status lie_cuda_qwen4exp_workspace_layout_make(
    const lie_cuda_qwen4exp_workspace_request *requests,uint32_t count,
    lie_cuda_qwen4exp_workspace_layout *out,lie_error *e) {
    if(!out||count>LIE_CUDA_QWEN4EXP_WORKSPACE_LIMIT||(count&&!requests))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp workspace layout input");
    lie_cuda_qwen4exp_workspace_layout p={
        .abi_version=LIE_CUDA_QWEN4EXP_WORKSPACE_ABI,
        .struct_bytes=sizeof(p),.entry_count=count};
    for(uint32_t i=0;i<count;++i) {
        const lie_cuda_qwen4exp_workspace_request *r=&requests[i];
        if(!r->bytes||r->first_use>r->last_use||!power_of_two(r->alignment)||
           r->alignment>4096u)
            return fail(e,LIE_INVALID,"Invalid Qwen4Exp workspace extent, lifetime, or alignment");
        for(uint32_t j=0;j<i;++j)if(requests[j].id==r->id)
            return fail(e,LIE_INVALID,"Qwen4Exp workspace request IDs must be unique");
        uint64_t candidate=0,offset=0,end=0;
        for(;;) {
            if(!align_u64(candidate,r->alignment,&offset)||
               !add_u64(offset,r->bytes,&end))
                return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp workspace extent overflows");
            uint64_t next=candidate;int collision=0;
            for(uint32_t j=0;j<i;++j) {
                const lie_cuda_qwen4exp_workspace_entry *placed=&p.entries[j];
                uint64_t placed_end;
                if(!live_overlap(r,&placed->request))continue;
                if(!add_u64(placed->offset,placed->request.bytes,&placed_end))
                    return fail(e,LIE_INVALID,"Corrupt Qwen4Exp workspace placement");
                if(byte_overlap(offset,r->bytes,placed->offset,placed->request.bytes)) {
                    if(placed_end>next)next=placed_end;
                    collision=1;
                }
            }
            if(!collision)break;
            if(next<=candidate)
                return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp workspace placement cannot advance");
            candidate=next;
        }
        p.entries[i]=(lie_cuda_qwen4exp_workspace_entry){.request=*r,.offset=offset};
        if(end>p.total_bytes)p.total_bytes=end;
    }
    *out=p;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_workspace_layout_validate(
    const lie_cuda_qwen4exp_workspace_layout *p,lie_error *e) {
    if(!p||p->abi_version!=LIE_CUDA_QWEN4EXP_WORKSPACE_ABI||
       p->struct_bytes!=sizeof(*p)||p->entry_count>LIE_CUDA_QWEN4EXP_WORKSPACE_LIMIT||
       p->reserved)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp workspace layout ABI");
    uint64_t extent=0;
    for(uint32_t i=0;i<p->entry_count;++i) {
        const lie_cuda_qwen4exp_workspace_entry *a=&p->entries[i];
        const lie_cuda_qwen4exp_workspace_request *r=&a->request;
        uint64_t end;
        if(!r->bytes||r->first_use>r->last_use||!power_of_two(r->alignment)||
           r->alignment>4096u||a->offset%r->alignment||
           !add_u64(a->offset,r->bytes,&end)||end>p->total_bytes)
            return fail(e,LIE_INVALID,"Corrupt Qwen4Exp workspace entry");
        if(end>extent)extent=end;
        for(uint32_t j=0;j<i;++j) {
            const lie_cuda_qwen4exp_workspace_entry *b=&p->entries[j];
            if(r->id==b->request.id)
                return fail(e,LIE_INVALID,"Duplicate Qwen4Exp workspace layout ID");
            if(live_overlap(r,&b->request)&&byte_overlap(a->offset,r->bytes,
                    b->offset,b->request.bytes))
                return fail(e,LIE_INVALID,"Live Qwen4Exp workspace requests overlap");
        }
    }
    if(extent!=p->total_bytes)
        return fail(e,LIE_INVALID,"Qwen4Exp workspace total does not match its placements");
    return LIE_OK;
}

/* The public layout API accepts caller-owned mutable plans and validates
 * them on every call. A workspace owns a private copy validated at creation;
 * its thousands of per-window borrows need only this checked lookup. */
static lie_status validated_layout_view(
    const lie_cuda_qwen4exp_workspace_layout *p,lie_cuda_span arena,
    uint32_t id,lie_cuda_span *out,lie_error *e) {
    if(!out||!arena.data||arena.bytes<p->total_bytes||
       p->total_bytes>UINTPTR_MAX-(uintptr_t)arena.data)
        return fail(e,LIE_INVALID,"Qwen4Exp workspace arena is smaller than its plan");
    for(uint32_t i=0;i<p->entry_count;++i)if(p->entries[i].request.id==id) {
        const lie_cuda_qwen4exp_workspace_entry *entry=&p->entries[i];
        uintptr_t base=(uintptr_t)arena.data;
        if(base%entry->request.alignment)
            return fail(e,LIE_INVALID,"Qwen4Exp workspace arena base is under-aligned");
        if(entry->offset>UINTPTR_MAX-base)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp workspace pointer overflows");
        *out=(lie_cuda_span){(void *)(base+(uintptr_t)entry->offset),entry->request.bytes};
        return LIE_OK;
    }
    return fail(e,LIE_INVALID,"Unknown Qwen4Exp workspace request ID");
}

lie_status lie_cuda_qwen4exp_workspace_layout_view(
    const lie_cuda_qwen4exp_workspace_layout *p,lie_cuda_span arena,
    uint32_t id,lie_cuda_span *out,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_workspace_layout_validate(p,e);
    return s==LIE_OK?validated_layout_view(p,arena,id,out,e):s;
}

lie_status lie_cuda_qwen4exp_workspace_create(
    lie_cuda_memory *memory,const lie_cuda_qwen4exp_workspace_layout *layout,
    lie_cuda_qwen4exp_workspace **out,lie_error *e) {
    if(!memory||!out||*out)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp workspace owner destination");
    *out=NULL;
    lie_status s=lie_cuda_qwen4exp_workspace_layout_validate(layout,e);
    if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_workspace *w=calloc(1,sizeof(*w));
    if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp workspace metadata");
    w->memory=memory;w->layout=*layout;
    s=lie_cuda_memory_pin(memory,&w->stream,e);
    if(s!=LIE_OK)goto failed;
    w->pinned=1;
    if(layout->total_bytes) {
        s=lie_cuda_memory_allocate(memory,layout->total_bytes,&w->base,e);
        if(s!=LIE_OK)goto failed;
        if(!w->base) {s=fail(e,LIE_BACKEND_FAILED,"CUDA memory returned an empty Qwen4Exp workspace");goto failed;}
    }
    *out=w;return LIE_OK;
failed:
    if(w->base) {
        lie_error ignored={0};
        if(lie_cuda_memory_retire(memory,(lie_cache_buffer){w->base,layout->total_bytes},&ignored)==LIE_OK)
            {w->retired=1;w->base=NULL;}
    }
    if(w->pinned&&(!w->base||w->retired)) {
        lie_error ignored={0};
        if(lie_cuda_memory_unpin(memory,&ignored)==LIE_OK)w->pinned=0;
    }
    if(w->base||w->pinned) *out=w;
    else free(w);
    return s;
}

lie_status lie_cuda_qwen4exp_workspace_stream(
    const lie_cuda_qwen4exp_workspace *w,void **out,lie_error *e) {
    if(!w||!out||!w->pinned||w->retired)
        return fail(e,LIE_INVALID,"Qwen4Exp workspace owner is not active");
    *out=w->stream;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_workspace_view(
    const lie_cuda_qwen4exp_workspace *w,uint32_t id,lie_cuda_span *out,lie_error *e) {
    if(!w||!w->pinned||w->retired||!out)
        return fail(e,LIE_INVALID,"Qwen4Exp workspace owner is not active");
    if(!w->layout.total_bytes) {
        for(uint32_t i=0;i<w->layout.entry_count;++i)if(w->layout.entries[i].request.id==id)
            return fail(e,LIE_INVALID,"Empty Qwen4Exp workspace has no nonempty request view");
    }
    return validated_layout_view(&w->layout,
        (lie_cuda_span){w->base,w->layout.total_bytes},id,out,e);
}

lie_status lie_cuda_qwen4exp_workspace_require_layout(
    const lie_cuda_qwen4exp_workspace *w,
    const lie_cuda_qwen4exp_workspace_layout *expected,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_workspace_layout_validate(expected,e);
    if(s!=LIE_OK)return s;
    if(!w||!w->pinned||w->retired)
        return fail(e,LIE_INVALID,"Qwen4Exp workspace owner is not active");
    for(uint32_t i=0;i<expected->entry_count;++i) {
        const lie_cuda_qwen4exp_workspace_entry *b=&expected->entries[i];
        const lie_cuda_qwen4exp_workspace_entry *a=NULL;
        for(uint32_t j=0;j<w->layout.entry_count;++j)
            if(w->layout.entries[j].request.id==b->request.id) {
                a=&w->layout.entries[j];break;
            }
        if(!a||a->request.bytes<b->request.bytes||
           a->request.alignment<b->request.alignment||
           a->offset%b->request.alignment||
           a->request.first_use>b->request.first_use||
           a->request.last_use<b->request.last_use)
            return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp workspace capacity does not cover a forward request");
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_workspace_close(
    lie_cuda_qwen4exp_workspace **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing Qwen4Exp workspace owner handle");
    lie_cuda_qwen4exp_workspace *w=*handle;if(!w)return LIE_OK;
    if(w->base&&!w->retired) {
        lie_status s=lie_cuda_memory_retire(w->memory,
            (lie_cache_buffer){w->base,w->layout.total_bytes},e);
        if(s!=LIE_OK)return s;
        w->retired=1;w->base=NULL;
    }
    if(w->pinned) {
        lie_status s=lie_cuda_memory_unpin(w->memory,e);if(s!=LIE_OK)return s;
        w->pinned=0;w->stream=NULL;
    }
    free(w);*handle=NULL;return LIE_OK;
}
