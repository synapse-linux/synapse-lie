/* SPDX-License-Identifier: MIT */
/* Original TensorFold17c73e18 nucleus_rows control over shared C17 components. */
#include "cuda_nucleus_flow_internal.h"
#include "cuda_topk_internal.h"
#include "cuda_sort_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status owner(lie_cuda_nucleus_flow *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original nucleus flow owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Nucleus flow belongs to another thread");
    int device;cudaError_t status=cudaGetDevice(&device);
    if(status!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine nucleus flow device");
    if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Nucleus flow belongs to another device");
    return LIE_OK;
}
static lie_status sdk(const lie_cuda_nucleus_flow_options *o,const lie_cuda_nucleus_flow_sizes *z,lie_error *e) {
    const lie_cuda_nucleus_shares_args *frames[]={&o->shortlist,&o->whole_shard};
    for(uint32_t f=0;f<2;++f) {
        if(z->shares[f].ordered.selection.multiblock)TRY(lie_cuda_topk_scan_check(&frames[f]->ordered.selection.scan,e));
        if(z->shares[f].ordered.sort.kind!=LIE_CUDA_SORT_IDENTITY)TRY(lie_cuda_sort_sdk_check(&frames[f]->ordered.sort.sdk,e));
    }
    return LIE_OK;
}
static lie_status idle_bridge(lie_cuda_nucleus_flow *p,lie_error *e) {
    lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(p->options.completion,&state,e));
    if(state.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Nucleus requires the idle borrowed completion");
    void *stream=NULL;TRY(lie_cuda_completion_stream(p->options.completion,&stream,e));
    return stream==p->options.mass.stream?LIE_OK:fail(e,LIE_INVALID,"Nucleus completion uses a different queue");
}
lie_status lie_cuda_nucleus_flow_create(const lie_cuda_nucleus_flow_options *o,lie_cuda_nucleus_flow **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid nucleus flow destination");
    lie_cuda_nucleus_flow_sizes z;TRY(lie_cuda_nucleus_flow_plan(o,&z,e));
    void *stream=NULL;TRY(lie_cuda_completion_stream(o->completion,&stream,e));
    if(stream!=o->mass.stream)return fail(e,LIE_INVALID,"Nucleus completion uses a different queue");
    lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(o->completion,&state,e));
    if(state.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Nucleus requires the idle borrowed completion");
    TRY(sdk(o,&z,e));int device;
    if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine nucleus flow device");
    lie_cuda_nucleus_flow *p=calloc(1,z.owner_bytes);
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate nucleus flow owner");
    if(lie_nucleus_flow_aliases(o,&z,p,z.owner_bytes)) {free(p);return fail(e,LIE_INVALID,"Nucleus operands alias owned control storage");}
    p->options=*o;p->sizes=z;p->admitted=z;p->owner=pthread_self();p->device=device;p->picks=(lie_nucleus_pick *)(p+1);
    p->status=(lie_cuda_nucleus_flow_status){.phase=LIE_NUCLEUS_FLOW_IDLE,.rows=o->mass.rows,.width=o->mass.columns};
    lie_status r=lie_nucleus_create(&z.draw,&p->draw,e);if(r!=LIE_OK){free(p);return r;}
    *out=p;return LIE_OK;
}
lie_status lie_cuda_nucleus_flow_bind_idle(lie_cuda_nucleus_flow *p,const lie_cuda_nucleus_flow_options *o,lie_error *e) {
    TRY(owner(p,e));
    if(!o || p->status.phase!=LIE_NUCLEUS_FLOW_IDLE || p->status.needs_drain ||
       o->completion!=p->options.completion || o->mass.stream!=p->options.mass.stream)
        return fail(e,LIE_INVALID,"Nucleus rebind requires the retired original queue and completion");
    lie_cuda_nucleus_flow_sizes z;TRY(lie_cuda_nucleus_flow_plan(o,&z,e));
    if(z.draw.max_rows>p->admitted.draw.max_rows || z.draw.max_candidates>p->admitted.draw.max_candidates ||
       z.draw.physical_vocabulary!=p->admitted.draw.physical_vocabulary ||
       lie_nucleus_flow_aliases(o,&z,p,p->admitted.owner_bytes))
        return fail(e,LIE_INVALID,"Nucleus rebind exceeds or aliases admitted HOST storage");
    TRY(idle_bridge(p,e));TRY(sdk(o,&z,e));
    /* Address checks retain the actual allocation extent after a smaller
     * shape rebind. The draw owner itself retains its creation capacities. */
    z.owner_bytes=p->admitted.owner_bytes;z.metadata_bytes=p->admitted.metadata_bytes;
    p->options=*o;p->sizes=z;p->status.rows=o->mass.rows;p->status.width=o->mass.columns;
    p->positions=NULL;return LIE_OK;
}
static int matches(lie_cuda_nucleus_flow *p,lie_cuda_nucleus_flow_ticket t) {
    return t.owner==p && t.generation && t.generation==p->status.generation;
}
static int metadata(lie_cuda_nucleus_flow *p,const void *address,uint64_t bytes,uint32_t align) {
    uintptr_t at=(uintptr_t)address;
    return at && at%align==0 && bytes<=UINTPTR_MAX-at &&
        !lie_nucleus_flow_aliases(&p->options,&p->sizes,address,bytes) &&
        !lie_nucleus_flow_overlap((lie_cuda_span){(void *)address,0},bytes,(lie_cuda_span){p,0},p->sizes.owner_bytes) &&
        (!p->positions || !lie_nucleus_flow_overlap((lie_cuda_span){(void *)address,0},bytes,
            (lie_cuda_span){(void *)p->positions,0},(uint64_t)p->status.rows*8));
}
static const lie_cuda_nucleus_shares_args *frame(lie_cuda_nucleus_flow *p) {
    return p->status.retries?&p->options.whole_shard:&p->options.shortlist;
}
static lie_status arm(lie_cuda_nucleus_flow *p,lie_error *e) {
    cudaError_t status=cudaMemcpyAsync(p->options.host_status.data,p->options.mass.guard.data,4,
        cudaMemcpyDeviceToHost,p->options.mass.stream);
    if(status!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(status));
    return lie_cuda_completion_arm(p->options.completion,&p->completion_ticket,e);
}
static lie_status failed(lie_cuda_nucleus_flow *p,lie_status status) {
    p->status.phase=LIE_NUCLEUS_FLOW_FAILED;return status;
}
lie_status lie_cuda_nucleus_flow_begin(lie_cuda_nucleus_flow *p,const uint64_t *positions,
    const lie_sampling *sampling,double min_p,lie_cuda_nucleus_flow_ticket *out,lie_error *e) {
    TRY(owner(p,e));uintptr_t pos=(uintptr_t)positions;
    if(!metadata(p,out,sizeof(*out),_Alignof(lie_cuda_nucleus_flow_ticket)) ||
        p->status.phase!=LIE_NUCLEUS_FLOW_IDLE || p->status.generation==UINT64_MAX ||
        !positions || pos%_Alignof(uint64_t) || (uint64_t)p->status.rows*8>UINTPTR_MAX-pos ||
        !sampling || !isfinite(sampling->temperature) || sampling->temperature<=0.0 || sampling->top_k ||
        !isfinite(sampling->top_p) || sampling->top_p<0.0 || sampling->top_p>1.0 ||
        !isfinite(min_p) || min_p<0.0 ||
        lie_nucleus_flow_aliases(&p->options,&p->sizes,positions,(uint64_t)p->status.rows*8) ||
        lie_nucleus_flow_overlap((lie_cuda_span){(void *)positions,0},(uint64_t)p->status.rows*8,(lie_cuda_span){p,0},p->sizes.owner_bytes) ||
        lie_nucleus_flow_overlap((lie_cuda_span){out,0},sizeof(*out),(lie_cuda_span){(void *)positions,0},(uint64_t)p->status.rows*8))
        return fail(e,LIE_INVALID,"Invalid nucleus flow start, positions or sampling");
    TRY(idle_bridge(p,e));TRY(sdk(&p->options,&p->sizes,e));
    lie_cuda_nucleus_mass_args mass=p->options.mass;mass.temperature=sampling->temperature;
    lie_cuda_nucleus_mass_sizes z;TRY(lie_cuda_nucleus_mass_validate(&mass,&z,e));
    p->positions=positions;p->sampling=*sampling;p->min_p=min_p;
    p->status.retries=0;p->status.count=1024;p->status.needs_drain=1;
    ++p->status.generation;p->status.phase=LIE_NUCLEUS_FLOW_FAILED;
    lie_status r=lie_cuda_nucleus_mass_enqueue(&mass,e);if(r!=LIE_OK)return r;
    r=lie_cuda_nucleus_shares_begin(frame(p),e);if(r!=LIE_OK)return r;
    r=arm(p,e);if(r!=LIE_OK)return r;
    p->status.phase=LIE_NUCLEUS_FLOW_SHARD;*out=(lie_cuda_nucleus_flow_ticket){p,p->status.generation};return LIE_OK;
}
lie_status lie_cuda_nucleus_flow_observe(lie_cuda_nucleus_flow *p,lie_cuda_nucleus_flow_ticket t,uint32_t *ready,lie_error *e) {
    TRY(owner(p,e));
    if(!metadata(p,ready,sizeof(*ready),_Alignof(uint32_t)) || !matches(p,t) ||
        (p->status.phase!=LIE_NUCLEUS_FLOW_SHARD && p->status.phase!=LIE_NUCLEUS_FLOW_PACKET &&
        p->status.phase!=LIE_NUCLEUS_FLOW_READY))return fail(e,LIE_INVALID,"Inactive nucleus flow ticket");
    if(p->status.phase==LIE_NUCLEUS_FLOW_READY){*ready=1;return LIE_OK;}
    uint32_t done=0;lie_status r=lie_cuda_completion_observe(p->options.completion,p->completion_ticket,&done,e);
    if(r!=LIE_OK)return failed(p,r);
    if(!done){*ready=0;return LIE_OK;}
    uint32_t guard;memcpy(&guard,p->options.host_status.data,4);
    r=lie_cuda_completion_retire(p->options.completion,p->completion_ticket,e);if(r!=LIE_OK)return failed(p,r);
    p->completion_ticket=(lie_cuda_completion_ticket){0};p->status.needs_drain=0;++p->status.frontiers;
    if(guard)return failed(p,fail(e,LIE_BACKEND_FAILED,"Original nucleus GPU producer guard failed"));
    if(p->status.phase==LIE_NUCLEUS_FLOW_SHARD) {
        p->status.needs_drain=1;r=lie_cuda_nucleus_shares_after_shard_retired(frame(p),e);
        if(r!=LIE_OK)return failed(p,r);
        r=arm(p,e);if(r!=LIE_OK)return failed(p,r);
        p->status.phase=LIE_NUCLEUS_FLOW_PACKET;*ready=0;return LIE_OK;
    }
    lie_nucleus_args packet;r=lie_cuda_nucleus_shares_view_retired(frame(p),p->positions,&p->sampling,p->min_p,&packet,e);
    if(r!=LIE_OK)return failed(p,r);
    uint32_t drawn=0;++p->status.draws;r=lie_nucleus_draw(p->draw,&packet,p->picks,&drawn,e);if(r!=LIE_OK)return failed(p,r);
    if(drawn){p->status.phase=LIE_NUCLEUS_FLOW_READY;++p->status.samples;*ready=1;return LIE_OK;}
    if(p->status.retries)return failed(p,fail(e,LIE_BACKEND_FAILED,"Whole-shard nucleus remains uncovered"));
    /* Original int(got[4].max()), over completed one-rank HOST widths. */
    int64_t width=packet.widths[0];
    for(uint32_t row=1;row<packet.rows;++row)if(packet.widths[(uint64_t)row*packet.integer_row_stride]>width)
        width=packet.widths[(uint64_t)row*packet.integer_row_stride];
    if(width!=(int64_t)p->options.whole_shard.count)return failed(p,fail(e,LIE_BACKEND_FAILED,"Nucleus retry width differs from admitted shard"));
    p->status.retries=1;p->status.count=(uint32_t)width;p->status.needs_drain=1;
    r=lie_cuda_nucleus_shares_begin(frame(p),e);if(r!=LIE_OK)return failed(p,r);
    r=arm(p,e);if(r!=LIE_OK)return failed(p,r);
    p->status.phase=LIE_NUCLEUS_FLOW_SHARD;*ready=0;return LIE_OK;
}
lie_status lie_cuda_nucleus_flow_take(lie_cuda_nucleus_flow *p,lie_cuda_nucleus_flow_ticket t,
    lie_nucleus_pick *out,uint32_t count,lie_error *e) {
    TRY(owner(p,e));uint64_t n=(uint64_t)count*sizeof(*out);uintptr_t address=(uintptr_t)out;
    if(!matches(p,t) || p->status.phase!=LIE_NUCLEUS_FLOW_READY || count!=p->status.rows || !out ||
        address%_Alignof(lie_nucleus_pick) || n>UINTPTR_MAX-address ||
        lie_nucleus_flow_aliases(&p->options,&p->sizes,out,n) ||
        lie_nucleus_flow_overlap((lie_cuda_span){out,0},n,(lie_cuda_span){p,0},p->sizes.owner_bytes) ||
        lie_nucleus_flow_overlap((lie_cuda_span){out,0},n,(lie_cuda_span){(void *)p->positions,0},(uint64_t)p->status.rows*8))
        return fail(e,LIE_INVALID,"Invalid, stale or aliased nucleus result loan");
    memcpy(out,p->picks,(size_t)n);p->positions=NULL;p->status.phase=LIE_NUCLEUS_FLOW_IDLE;return LIE_OK;
}
lie_status lie_cuda_nucleus_flow_snapshot(lie_cuda_nucleus_flow *p,lie_cuda_nucleus_flow_status *out,lie_error *e) {
    TRY(owner(p,e));if(!metadata(p,out,sizeof(*out),_Alignof(lie_cuda_nucleus_flow_status)))
        return fail(e,LIE_INVALID,"Invalid nucleus flow snapshot loan");
    *out=p->status;return LIE_OK;
}
int lie_cuda_nucleus_flow_fd(const lie_cuda_nucleus_flow *p,unsigned kind) {
    return p?lie_cuda_completion_fd(p->options.completion,kind):-1;
}
lie_status lie_cuda_nucleus_flow_abort(lie_cuda_nucleus_flow *p,lie_error *e) {
    TRY(owner(p,e));if(p->status.phase==LIE_NUCLEUS_FLOW_IDLE)return LIE_OK;
    if(p->status.needs_drain) {
        cudaError_t status=cudaStreamSynchronize(p->options.mass.stream);
        if(status!=cudaSuccess)return failed(p,fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(status)));
        lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(p->options.completion,&state,e));
        if(p->completion_ticket.owner && state.phase!=LIE_CUDA_COMPLETION_FAILED) {
            uint32_t done=0;TRY(lie_cuda_completion_observe(p->options.completion,p->completion_ticket,&done,e));
            if(!done)return fail(e,LIE_BACKEND_FAILED,"Drained nucleus completion is not ready");
            TRY(lie_cuda_completion_retire(p->options.completion,p->completion_ticket,e));
        }
    }
    p->completion_ticket=(lie_cuda_completion_ticket){0};p->status.needs_drain=0;p->status.phase=LIE_NUCLEUS_FLOW_FAILED;
    p->positions=NULL;return LIE_OK;
}
lie_status lie_cuda_nucleus_flow_close(lie_cuda_nucleus_flow **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing nucleus flow handle");
    lie_cuda_nucleus_flow *p=*out;if(!p)return LIE_OK;TRY(owner(p,e));
    if(p->status.needs_drain || p->status.phase==LIE_NUCLEUS_FLOW_SHARD || p->status.phase==LIE_NUCLEUS_FLOW_PACKET)
        return fail(e,LIE_INVALID,"Nucleus flow still owns queued work");
    lie_nucleus_close(&p->draw);free(p);*out=NULL;return LIE_OK;
}
