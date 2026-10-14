/* SPDX-License-Identifier: MIT */
/* Frozen TensorFold17c73e18 sample_streams, actual shared C17 GPU/HOST flow. */
#include "cuda_sampling_streams_internal.h"
#include "cuda_topk_internal.h"
#include "cuda_sort_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static int span(const void *v,uint64_t n,uint32_t align) {uintptr_t at=(uintptr_t)v;return !n || (v && at%align==0 && n<=SIZE_MAX && n<=UINTPTR_MAX-at);}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
static int private_alias(lie_cuda_sampling_streams *p,const void *v,uint64_t n) {
    /* metadata_bytes also includes separate choose/nucleus/HOST allocations;
     * the contiguous owner allocation ends just after the admitted picks. */
    uint64_t owner_bytes=(uint64_t)((char *)(p->picks+p->options.max_rows)-(char *)p);
    return overlap(v,n,p,owner_bytes) || overlap(v,n,p->arena.data,p->arena.bytes) ||
        overlap(v,n,p->host.data,p->host.bytes) || overlap(v,n,p->host_values,p->host_value_bytes);
}
static int result_loan(lie_cuda_sampling_streams *p,void *v,uint64_t n,uint32_t align) {
    return span(v,n,align) && !private_alias(p,v,n) && !overlap(v,n,p->logits.data,p->logits.bytes) && !overlap(v,n,p->guard.data,p->guard.bytes);
}
static lie_status idle_bridge(lie_cuda_sampling_streams *p,lie_error *e) {
    lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(p->completion,&state,e));
    if(state.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Stream sampling requires the idle borrowed completion");
    void *stream=NULL;TRY(lie_cuda_completion_stream(p->completion,&stream,e));
    return stream==p->stream?LIE_OK:fail(e,LIE_INVALID,"Stream sampling completion uses a different queue");
}
static lie_status failed(lie_cuda_sampling_streams *p,lie_status r) {p->status.phase=LIE_SAMPLE_STREAMS_FAILED;return r;}
static lie_status copy(lie_cuda_sampling_streams *p,lie_cuda_span dst,lie_cuda_span src,uint64_t n,lie_error *e) {
    cudaError_t r=cudaMemcpyAsync(dst.data,src.data,(size_t)n,cudaMemcpyDeviceToHost,p->stream);
    return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));
}
static lie_status group_frame(lie_cuda_sampling_streams *p,uint32_t group,lie_error *e) {
    const lie_sampling_group *g=p->groups.group+group;lie_ss_group_frame *f=p->frames+group;
    memset(f,0,sizeof(*f));uint32_t storage=0,width=p->options.vocabulary;
    while(storage<p->sizes.groups && p->storage[storage].candidates!=g->candidates)++storage;
    if(storage==p->sizes.groups || g->rows>p->storage[storage].max_rows)return fail(e,LIE_INVALID,"Sampling group exceeds its admitted candidate/row shape");
    f->storage=storage;if(!g->rows)return LIE_OK;
    for(uint32_t j=0;j<g->count;++j) {
        uint32_t s=g->members[j],at=p->groups.starts[s],rows=p->groups.starts[s+1]-at;
        f->inputs[j]=(lie_cuda_cat_input){.rows=rows,.columns=width,
            .data=rows?(lie_cuda_span){(char *)p->logits.data+(uint64_t)at*width*2,(uint64_t)rows*width*2}:(lie_cuda_span){0}};
    }
    lie_cuda_span rows=g->count==1?f->inputs[0].data:lie_ss_device(p,LIE_SS_CAT,(uint64_t)g->rows*width*2);
    if(g->count>1) {
        f->cat=(lie_cuda_cat_args){1,sizeof(f->cat),2,0,g->count,p->topk_device.multiprocessors,f->inputs,p->stream,rows,p->guard};
        lie_cuda_cat_sizes z;TRY(lie_cuda_cat_validate(&f->cat,&z,e));
    }
    if(!g->candidates) {
        f->ids=lie_ss_device(p,LIE_SS_IDS+storage,(uint64_t)g->rows*8);
        if(width==1) {
            /* Original argmax's singleton fill_(0), not a fake reduction. */
            f->fill=(lie_cuda_pointwise_args){.abi_version=1,.struct_bytes=sizeof(f->fill),.op=LIE_POINT_FILL_I64,.rows=g->rows,.columns=1,
                .stream=p->stream,.output=f->ids,.guard=p->guard};
            lie_cuda_pointwise_sizes z;TRY(lie_cuda_pointwise_validate(&f->fill,&z,e));
        } else {
            lie_cuda_reduce_sizes z;TRY(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_ARGMAX_BF16,g->rows,width,&p->reduce_device,&z,e));
            f->reduce=(lie_cuda_reduce_args){.abi_version=1,.struct_bytes=sizeof(f->reduce),.op=LIE_CUDA_REDUCE_ARGMAX_BF16,.rows=g->rows,.columns=width,
                .device=p->reduce_device,.stream=p->stream,.input=rows,.indices=f->ids,.scratch=lie_ss_device(p,LIE_SS_REDUCE,z.scratch_bytes),.guard=p->guard};
            TRY(lie_cuda_reduce_validate(&f->reduce,&z,e));
        }
    } else {
        f->values=lie_ss_device(p,LIE_SS_VALUES+storage,(uint64_t)g->rows*g->candidates*4);
        lie_cuda_span converted=g->candidates==width?f->values:lie_ss_device(p,LIE_SS_F32,(uint64_t)g->rows*width*4);
        f->cast=(lie_cuda_pointwise_args){.abi_version=1,.struct_bytes=sizeof(f->cast),.op=LIE_POINT_BF16_F32,.rows=g->rows,.columns=width,
            .stream=p->stream,.input=rows,.output=converted,.guard=p->guard};
        lie_cuda_pointwise_sizes cast;TRY(lie_cuda_pointwise_validate(&f->cast,&cast,e));
        if(g->candidates<width) {
            lie_cuda_topk_sizes z;TRY(lie_cuda_topk_plan(g->rows,width,g->candidates,1,&p->topk_device,&z,e));
            lie_cuda_topk_scan_plan scan=p->storage[storage].scan[g->rows-1];
            f->ids=lie_ss_device(p,LIE_SS_IDS+storage,(uint64_t)g->rows*g->candidates*8);
            f->topk=(lie_cuda_topk_args){.abi_version=1,.struct_bytes=sizeof(f->topk),.rows=g->rows,.columns=width,.k=g->candidates,.largest=1,
                .device=p->topk_device,.stream=p->stream,.input=converted,.values=f->values,.indices=f->ids,
                .scratch=lie_ss_device(p,LIE_SS_TOPK,z.scratch_bytes),.scan_scratch=lie_ss_device(p,LIE_SS_SCAN,z.multiblock?(scan.bytes?scan.bytes:1):0),
                .guard=p->guard,.scan=scan};
            TRY(lie_cuda_topk_validate(&f->topk,&z,e));if(z.multiblock)TRY(lie_cuda_topk_scan_check(&scan,e));
        }
    }
    return LIE_OK;
}
static lie_status nucleus_frame(lie_cuda_sampling_streams *p,uint32_t s,lie_cuda_nucleus_flow_options *o,lie_error *e) {
    uint32_t at=p->groups.starts[s],rows=p->groups.starts[s+1]-at;
    lie_cuda_span logits={(char *)p->logits.data+(uint64_t)at*p->options.vocabulary*2,(uint64_t)rows*p->options.vocabulary*2};
    TRY(lie_ss_nucleus_options(p,rows,logits,p->guard,o,e));
    lie_cuda_nucleus_flow_sizes z;TRY(lie_cuda_nucleus_flow_plan(o,&z,e));
    const lie_cuda_nucleus_shares_args *frames[]={&o->shortlist,&o->whole_shard};
    for(uint32_t f=0;f<2;++f) {
        if(z.shares[f].ordered.selection.multiblock)TRY(lie_cuda_topk_scan_check(&frames[f]->ordered.selection.scan,e));
        if(z.shares[f].ordered.sort.kind!=LIE_CUDA_SORT_IDENTITY)TRY(lie_cuda_sort_sdk_check(&frames[f]->ordered.sort.sdk,e));
    }
    return LIE_OK;
}
static lie_status arm(lie_cuda_sampling_streams *p,lie_error *e) {
    TRY(copy(p,lie_ss_host(p,LIE_SS_HSTATUS,4),p->guard,4,e));
    return lie_cuda_completion_arm(p->completion,&p->completion_ticket,e);
}
static lie_status read_group(lie_cuda_sampling_streams *p,lie_error *e) {
    while(p->status.group_index<p->groups.groups && !p->groups.group[p->status.group_index].rows)++p->status.group_index;
    if(p->status.group_index==p->groups.groups){p->status.phase=LIE_SAMPLE_STREAMS_READY;p->status.needs_drain=0;return LIE_OK;}
    lie_ss_group_frame *f=p->frames+p->status.group_index;
    p->ids_retired=p->values_retired=0;
    p->status.needs_drain=1;
    if(f->ids.data && (!p->single || !f->values.data)) {
        TRY(copy(p,lie_ss_host(p,LIE_SS_HIDS,f->ids.bytes),f->ids,f->ids.bytes,e));
        TRY(arm(p,e));p->status.phase=LIE_SAMPLE_STREAMS_IDS;
    } else {
        TRY(copy(p,lie_ss_host(p,LIE_SS_HVALUES,f->values.bytes),f->values,f->values.bytes,e));
        TRY(arm(p,e));p->status.phase=LIE_SAMPLE_STREAMS_VALUES;
    }
    return LIE_OK;
}
static lie_status launch_groups(lie_cuda_sampling_streams *p,lie_error *e) {
    for(uint32_t i=0;i<p->groups.groups;++i) {
        const lie_sampling_group *g=p->groups.group+i;const lie_ss_group_frame *f=p->frames+i;
        if(!g->rows)continue;
        p->status.needs_drain=1;
        if(g->count>1)TRY(lie_cuda_cat_enqueue(&f->cat,e));
        if(!g->candidates) {
            if(p->options.vocabulary==1)TRY(lie_cuda_pointwise_enqueue(&f->fill,e));
            else TRY(lie_cuda_reduce_enqueue(&f->reduce,e));
        } else {
            TRY(lie_cuda_pointwise_enqueue(&f->cast,e));
            if(g->candidates<p->options.vocabulary)TRY(lie_cuda_topk_enqueue(&f->topk,e));
        }
    }
    /* The first DMA is reached only AFTER the complete launch loop. */
    p->status.group_index=0;return read_group(p,e);
}
static lie_status next_nucleus(lie_cuda_sampling_streams *p,lie_error *e) {
    while(p->status.nucleus_index<p->groups.nucleus_count) {
        uint32_t s=p->groups.nucleus[p->status.nucleus_index],at=p->groups.starts[s],rows=p->groups.starts[s+1]-at;
        if(!rows){++p->status.nucleus_index;continue;}
        lie_cuda_nucleus_flow_options o;TRY(nucleus_frame(p,s,&o,e));
        TRY(lie_cuda_nucleus_flow_bind_idle(p->nucleus,&o,e));
        p->status.needs_drain=1;
        TRY(lie_cuda_nucleus_flow_begin(p->nucleus,p->positions+at,&p->selected[s].options,p->selected[s].min_p,&p->nucleus_ticket,e));
        p->status.phase=LIE_SAMPLE_STREAMS_NUCLEUS;return LIE_OK;
    }
    return launch_groups(p,e);
}
lie_status lie_cuda_sampling_streams_begin(lie_cuda_sampling_streams *p,const lie_cuda_sampling_streams_args *a,
    lie_cuda_sampling_streams_ticket *out,lie_error *e) {
    TRY(lie_ss_check(p,0,e));
    if(!a || !span(a,sizeof(*a),_Alignof(lie_cuda_sampling_streams_args)) || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       p->status.phase!=LIE_SAMPLE_STREAMS_IDLE || p->status.generation==UINT64_MAX || !a->streams || a->streams>p->options.slots || a->source_rows>p->options.max_rows ||
       a->single>1 || (a->single && a->streams!=1) ||
       !span(a->starts,(uint64_t)(a->streams+1)*4,4) || !span(a->slots,(uint64_t)a->streams*4,4) || !span(a->positions,(uint64_t)a->source_rows*8,8) ||
       !span(a->logits.data,(uint64_t)a->source_rows*p->options.vocabulary*2,2) || (uint64_t)a->source_rows*p->options.vocabulary*2>a->logits.bytes ||
       !span(a->guard.data,4,4) || a->guard.bytes<4 || !result_loan(p,out,sizeof(*out),_Alignof(lie_cuda_sampling_streams_ticket)) ||
       private_alias(p,a,sizeof(*a)) || private_alias(p,a->starts,(uint64_t)(a->streams+1)*4) || private_alias(p,a->slots,(uint64_t)a->streams*4) ||
       private_alias(p,a->positions,(uint64_t)a->source_rows*8) || private_alias(p,a->logits.data,(uint64_t)a->source_rows*p->options.vocabulary*2) || private_alias(p,a->guard.data,4) ||
       overlap(out,sizeof(*out),a,sizeof(*a)) || overlap(out,sizeof(*out),a->starts,(uint64_t)(a->streams+1)*4) || overlap(out,sizeof(*out),a->slots,(uint64_t)a->streams*4) ||
       overlap(out,sizeof(*out),a->positions,(uint64_t)a->source_rows*8) || overlap(out,sizeof(*out),a->logits.data,(uint64_t)a->source_rows*p->options.vocabulary*2) || overlap(out,sizeof(*out),a->guard.data,4) ||
       overlap(a->logits.data,(uint64_t)a->source_rows*p->options.vocabulary*2,a->guard.data,4))return fail(e,LIE_INVALID,"Invalid original stream sampling cohort or loans");
    uint32_t seen=0;
    for(uint32_t s=0;s<a->streams;++s) {
        if(a->slots[s]>=p->options.slots || (seen&(1u<<a->slots[s])) || a->starts[s]<0 || a->starts[s+1]<a->starts[s] ||
           (uint32_t)a->starts[s+1]>a->source_rows || (uint32_t)(a->starts[s+1]-a->starts[s])>p->options.max_stream_rows)
            return fail(e,LIE_INVALID,"Invalid or repeated original sampling stream");
        seen|=1u<<a->slots[s];p->selected[s]=p->sampling[a->slots[s]];
    }
    lie_sampling_groups_args groups={1,sizeof(groups),a->streams,a->source_rows,p->options.vocabulary,a->starts,p->selected};
    TRY(lie_sampling_groups_plan(&groups,&p->groups,e));TRY(idle_bridge(p,e));
    p->logits=(lie_cuda_span){a->logits.data,(uint64_t)a->source_rows*p->options.vocabulary*2};p->guard=(lie_cuda_span){a->guard.data,4};
    for(uint32_t i=0;i<p->groups.groups;++i)TRY(group_frame(p,i,e));
    for(uint32_t i=0;i<p->groups.nucleus_count;++i) {
        uint32_t s=p->groups.nucleus[i];if(p->groups.starts[s+1]==p->groups.starts[s])continue;
        lie_cuda_nucleus_flow_options o;TRY(nucleus_frame(p,s,&o,e));
    }
    if(a->source_rows)memcpy(p->positions,a->positions,(size_t)a->source_rows*8);
    for(uint32_t row=0;row<a->source_rows;++row)p->picks[row]=-1;
    p->status.streams=a->streams;p->status.groups=p->groups.groups;p->status.rows=a->source_rows;
    p->single=a->single;
    p->status.nucleus_index=p->status.group_index=0;p->status.needs_drain=0;++p->status.generation;
    p->status.phase=LIE_SAMPLE_STREAMS_FAILED;
    lie_status r=next_nucleus(p,e);if(r!=LIE_OK)return failed(p,r);
    ++p->status.cohorts;*out=(lie_cuda_sampling_streams_ticket){p,p->status.generation};return LIE_OK;
}
static int matches(lie_cuda_sampling_streams *p,lie_cuda_sampling_streams_ticket t) {return t.owner==p && t.generation && t.generation==p->status.generation;}
static lie_status consume_group(lie_cuda_sampling_streams *p,lie_error *e) {
    const lie_sampling_group *g=p->groups.group+p->status.group_index;
    const int64_t *ids=p->frames[p->status.group_index].ids.data?lie_ss_host(p,LIE_SS_HIDS,p->frames[p->status.group_index].ids.bytes).data:NULL;
    const float *values=lie_ss_host(p,LIE_SS_HVALUES,p->frames[p->status.group_index].values.bytes).data;
    for(uint32_t j=0;j<g->count;++j) {
        uint32_t s=g->members[j],at=p->groups.starts[s],rows=p->groups.starts[s+1]-at,packed=g->row_offsets[j];
        if(!rows)continue;
        if(!g->candidates) {
            for(uint32_t row=0;row<rows;++row) {
                int64_t id=ids[packed+row];if(id<0 || (uint64_t)id>=p->options.vocabulary)return fail(e,LIE_BACKEND_FAILED,"Original greedy producer returned an invalid physical ID");
                p->picks[at+row]=(int32_t)id;
            }
        } else {
            lie_choose_rows_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.candidates=g->candidates,
                .values=values+(uint64_t)packed*g->candidates,.ids=ids?ids+(uint64_t)packed*g->candidates:NULL,
                .value_row_stride=g->candidates,.id_row_stride=g->candidates,.positions=p->positions+at,
                .sampling=p->selected[s].options,.min_p=p->selected[s].min_p};
            TRY(lie_choose_rows_draw(p->choose,&a,p->picks+at,e));
        }
    }
    ++p->status.group_index;return read_group(p,e);
}
lie_status lie_cuda_sampling_streams_observe(lie_cuda_sampling_streams *p,lie_cuda_sampling_streams_ticket t,uint32_t *ready,lie_error *e) {
    TRY(lie_ss_check(p,0,e));
    if(!matches(p,t) || !result_loan(p,ready,4,4) || p->status.phase==LIE_SAMPLE_STREAMS_IDLE)return fail(e,LIE_INVALID,"Inactive or aliased original sampling ticket");
    if(p->status.phase==LIE_SAMPLE_STREAMS_READY){*ready=1;return LIE_OK;}
    lie_status r;
    if(p->status.phase==LIE_SAMPLE_STREAMS_NUCLEUS) {
        uint32_t done=0;r=lie_cuda_nucleus_flow_observe(p->nucleus,p->nucleus_ticket,&done,e);if(r!=LIE_OK)return failed(p,r);
        lie_cuda_nucleus_flow_status ns;r=lie_cuda_nucleus_flow_snapshot(p->nucleus,&ns,e);if(r!=LIE_OK)return failed(p,r);
        p->status.frontiers+=ns.frontiers-p->nucleus_frontiers;p->nucleus_frontiers=ns.frontiers;
        if(!done){*ready=0;return LIE_OK;}
        uint32_t s=p->groups.nucleus[p->status.nucleus_index],at=p->groups.starts[s],rows=p->groups.starts[s+1]-at;
        r=lie_cuda_nucleus_flow_take(p->nucleus,p->nucleus_ticket,p->nucleus_picks,rows,e);if(r!=LIE_OK)return failed(p,r);
        for(uint32_t row=0;row<rows;++row)p->picks[at+row]=p->nucleus_picks[row].token;
        p->status.needs_drain=0;++p->status.nucleus_index;
        r=next_nucleus(p,e);if(r!=LIE_OK)return failed(p,r);
        *ready=p->status.phase==LIE_SAMPLE_STREAMS_READY;return LIE_OK;
    }
    if(p->status.phase!=LIE_SAMPLE_STREAMS_IDS && p->status.phase!=LIE_SAMPLE_STREAMS_VALUES)return fail(e,LIE_INVALID,"No sampling readback is active");
    uint32_t done=0;r=lie_cuda_completion_observe(p->completion,p->completion_ticket,&done,e);if(r!=LIE_OK)return failed(p,r);
    if(!done){*ready=0;return LIE_OK;}
    r=lie_cuda_completion_retire(p->completion,p->completion_ticket,e);if(r!=LIE_OK)return failed(p,r);
    p->completion_ticket=(lie_cuda_completion_ticket){0};p->status.needs_drain=0;++p->status.frontiers;
    uint32_t guard;memcpy(&guard,lie_ss_host(p,LIE_SS_HSTATUS,4).data,4);
    if(guard)return failed(p,fail(e,LIE_BACKEND_FAILED,"Original group sampling GPU guard failed"));
    if(p->status.phase==LIE_SAMPLE_STREAMS_IDS)p->ids_retired=1;else p->values_retired=1;
    if(p->status.phase==LIE_SAMPLE_STREAMS_IDS && p->frames[p->status.group_index].values.data && !p->values_retired) {
        lie_cuda_span values=p->frames[p->status.group_index].values;p->status.needs_drain=1;
        r=copy(p,lie_ss_host(p,LIE_SS_HVALUES,values.bytes),values,values.bytes,e);if(r!=LIE_OK)return failed(p,r);
        r=arm(p,e);if(r!=LIE_OK)return failed(p,r);p->status.phase=LIE_SAMPLE_STREAMS_VALUES;
    } else if(p->status.phase==LIE_SAMPLE_STREAMS_VALUES && p->frames[p->status.group_index].ids.data && !p->ids_retired) {
        lie_cuda_span ids=p->frames[p->status.group_index].ids;p->status.needs_drain=1;
        r=copy(p,lie_ss_host(p,LIE_SS_HIDS,ids.bytes),ids,ids.bytes,e);if(r!=LIE_OK)return failed(p,r);
        r=arm(p,e);if(r!=LIE_OK)return failed(p,r);p->status.phase=LIE_SAMPLE_STREAMS_IDS;
    } else {r=consume_group(p,e);if(r!=LIE_OK)return failed(p,r);}
    *ready=p->status.phase==LIE_SAMPLE_STREAMS_READY;return LIE_OK;
}
lie_status lie_cuda_sampling_streams_take(lie_cuda_sampling_streams *p,lie_cuda_sampling_streams_ticket t,int32_t *out,uint32_t count,lie_error *e) {
    TRY(lie_ss_check(p,0,e));
    if(!matches(p,t) || p->status.phase!=LIE_SAMPLE_STREAMS_READY || count!=p->status.rows || !result_loan(p,out,(uint64_t)count*4,4))
        return fail(e,LIE_INVALID,"Invalid, stale or aliased original sampling result");
    if(count)memcpy(out,p->picks,(size_t)count*4);
    p->logits=p->guard=(lie_cuda_span){0};p->status.phase=LIE_SAMPLE_STREAMS_IDLE;return LIE_OK;
}
lie_status lie_cuda_sampling_streams_snapshot(lie_cuda_sampling_streams *p,lie_cuda_sampling_streams_status *out,lie_error *e) {
    TRY(lie_ss_check(p,1,e));if(!result_loan(p,out,sizeof(*out),_Alignof(lie_cuda_sampling_streams_status)))return fail(e,LIE_INVALID,"Invalid sampling status loan");
    *out=p->status;return LIE_OK;
}
int lie_cuda_sampling_streams_fd(const lie_cuda_sampling_streams *p,unsigned kind) {return p?lie_cuda_completion_fd(p->completion,kind):-1;}
lie_status lie_cuda_sampling_streams_abort(lie_cuda_sampling_streams *p,lie_error *e) {
    TRY(lie_ss_check(p,1,e));if(p->status.phase==LIE_SAMPLE_STREAMS_IDLE)return LIE_OK;
    if(p->nucleus) {
        lie_cuda_nucleus_flow_status s;TRY(lie_cuda_nucleus_flow_snapshot(p->nucleus,&s,e));
        if(s.phase!=LIE_NUCLEUS_FLOW_IDLE)TRY(lie_cuda_nucleus_flow_abort(p->nucleus,e));
    }
    if(p->status.needs_drain) {
        cudaError_t code=cudaStreamSynchronize(p->stream);if(code!=cudaSuccess)return failed(p,fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code)));
        lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(p->completion,&state,e));
        if(p->completion_ticket.owner && state.phase!=LIE_CUDA_COMPLETION_FAILED) {
            uint32_t done=0;TRY(lie_cuda_completion_observe(p->completion,p->completion_ticket,&done,e));
            if(!done)return fail(e,LIE_BACKEND_FAILED,"Drained original group sampling is not ready");
            TRY(lie_cuda_completion_retire(p->completion,p->completion_ticket,e));
        }
    }
    p->completion_ticket=(lie_cuda_completion_ticket){0};p->status.needs_drain=0;p->status.phase=LIE_SAMPLE_STREAMS_FAILED;p->logits=p->guard=(lie_cuda_span){0};return LIE_OK;
}
