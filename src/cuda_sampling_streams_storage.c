/* SPDX-License-Identifier: MIT */
/* Shared admission/resources for original TensorFold17c73e18 sample_streams. */
#include "cuda_sampling_streams_internal.h"
#include "cuda_nucleus_flow_internal.h"
#include <cuda_runtime_api.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static void grow(uint64_t *v,uint64_t n) {if(*v<n)*v=n;}
static lie_status layout(const uint64_t *bytes,uint64_t *offsets,uint32_t count,uint64_t *total,lie_error *e) {
    uint64_t n=0;
    for(uint32_t i=0;i<count;++i) {
        if(n>UINT64_MAX-255 || bytes[i]>UINT64_MAX-((n+255)&~UINT64_C(255)))return fail(e,LIE_RESOURCE_LIMIT,"Sampling arena layout overflows");
        n=(n+255)&~UINT64_C(255);offsets[i]=n;n+=bytes[i];
    }
    if(n>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Sampling arena exceeds addressable storage");
    *total=n;return LIE_OK;
}
lie_cuda_span lie_ss_device(lie_cuda_sampling_streams *p,uint32_t role,uint64_t bytes) {
    if(!bytes || role>=LIE_SS_ROLES || bytes>p->bytes[role] || !p->arena.data)return (lie_cuda_span){0};
    return (lie_cuda_span){(char *)p->arena.data+p->offsets[role],bytes};
}
lie_cuda_span lie_ss_host(lie_cuda_sampling_streams *p,uint32_t role,uint64_t bytes) {
    if(!bytes || role>=LIE_SS_HOST_ROLES || bytes>p->host_bytes[role] || !p->host.data)return (lie_cuda_span){0};
    return (lie_cuda_span){(char *)p->host.data+p->host_offsets[role],bytes};
}
lie_status lie_ss_check(lie_cuda_sampling_streams *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original stream sampling owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Stream sampling belongs to another thread");
    int device;TRY(result(cudaGetDevice(&device),e));
    if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Stream sampling belongs to another device");
    if(!failed && p->status.phase==LIE_SAMPLE_STREAMS_FAILED)return fail(e,LIE_BACKEND_FAILED,"Stream sampling owner is poisoned");
    return LIE_OK;
}
static lie_status nucleus_admit(lie_cuda_sampling_streams *p,uint32_t rows,lie_error *e) {
    uint32_t width=p->options.vocabulary;uint64_t cells=(uint64_t)rows*width;
    grow(p->bytes+LIE_SS_CAT,cells*2);
    grow(p->bytes+LIE_SS_NSCALED,cells*8);grow(p->bytes+LIE_SS_NA,cells*8);grow(p->bytes+LIE_SS_NB,cells*8);
    grow(p->bytes+LIE_SS_NROWTOP,(uint64_t)rows*8);grow(p->bytes+LIE_SS_NTOP,(uint64_t)rows*8);grow(p->bytes+LIE_SS_NINDEX,(uint64_t)rows*8);
    const uint32_t ops[]={LIE_CUDA_REDUCE_MAX_F64,LIE_CUDA_REDUCE_MAX_F64,LIE_CUDA_REDUCE_SUM_I64};
    for(uint32_t i=0;i<3;++i) {lie_cuda_reduce_sizes z;TRY(lie_cuda_reduce_plan(ops[i],rows,i==1?1:width,&p->reduce_device,&z,e));grow(p->bytes+LIE_SS_NREDUCE,z.scratch_bytes);}
    for(uint32_t f=0;f<2;++f) {
        uint32_t count=f?width:1024,k=count<width?count:width,pad=count-k;
        lie_cuda_topk_sizes t;TRY(lie_cuda_topk_f64_plan(rows,width,k,1,&p->topk_device,&t,e));
        lie_ss_nucleus_sdk *sdk=p->nucleus_sdk+rows-1;
        TRY(lie_cuda_topk_scan_prepare(&t,p->stream,sdk->scan+f,e));
        TRY(lie_cuda_sort_prepare(rows,k,8,1,k>4096,p->stream,sdk->sort+f,e));
        lie_cuda_sort_sizes s;TRY(lie_cuda_sort_plan(rows,k,8,1,k>4096,sdk->sort[f].minimum_grid,&s,e));
        grow(p->bytes+LIE_SS_NVALUES,t.values_bytes);grow(p->bytes+LIE_SS_NINDICES,t.indices_bytes);
        grow(p->bytes+LIE_SS_NTOPK,t.scratch_bytes);
        grow(p->bytes+LIE_SS_NSCAN,t.multiblock?(sdk->scan[f].bytes?sdk->scan[f].bytes:1):0);
        if(k>4096) {
            grow(p->bytes+LIE_SS_NSORTVAL,s.values_bytes);grow(p->bytes+LIE_SS_NSORTID,s.indices_bytes);
            grow(p->bytes+LIE_SS_NPRIMARY,sdk->sort[f].primary_bytes?sdk->sort[f].primary_bytes:1);
            if(s.kind==LIE_CUDA_SORT_FULL_SEGMENTS)grow(p->bytes+LIE_SS_NSEGMENT,sdk->sort[f].segment_bytes?sdk->sort[f].segment_bytes:1);
            grow(p->bytes+LIE_SS_NGATHER,(uint64_t)rows*k*8);
        }
        grow(p->bytes+LIE_SS_NSORTSCR,s.scratch_bytes);
        grow(p->bytes+LIE_SS_NIDS,(uint64_t)rows*k*8);grow(p->bytes+LIE_SS_NKEPT,(uint64_t)rows*k*8);
        if(pad) {
            grow(p->bytes+LIE_SS_NPAD,(uint64_t)rows*pad*8);
            grow(p->bytes+LIE_SS_NPADVAL,(uint64_t)rows*count*8);grow(p->bytes+LIE_SS_NPADID,(uint64_t)rows*count*8);grow(p->bytes+LIE_SS_NPADKEPT,(uint64_t)rows*count*8);
        }
        grow(p->bytes+LIE_SS_NSUM,(uint64_t)rows*8);grow(p->bytes+LIE_SS_NSHARD,8);
        grow(p->bytes+LIE_SS_NPACKET,(uint64_t)rows*(count*3ull+2)*8);
        grow(p->host_bytes+LIE_SS_HSHARD,8);grow(p->host_bytes+LIE_SS_HPACKET,(uint64_t)rows*(count*3ull+2)*8);
        if(rows>1)grow(&p->host_value_bytes,(uint64_t)rows*count*8);
    }
    return LIE_OK;
}
lie_status lie_ss_nucleus_options(lie_cuda_sampling_streams *p,uint32_t rows,lie_cuda_span logits,lie_cuda_span guard,
    lie_cuda_nucleus_flow_options *out,lie_error *e) {
    uint32_t width=p->options.vocabulary;uint64_t cells=(uint64_t)rows*width;
    lie_cuda_nucleus_flow_options o={.abi_version=1,.struct_bytes=sizeof(o),.physical_vocabulary=width,
        .metadata_budget_bytes=p->nucleus_metadata?p->nucleus_metadata:SIZE_MAX,.completion=p->completion,.host_status=lie_ss_host(p,LIE_SS_HSTATUS,4)};
    lie_cuda_reduce_sizes r,w,sum;TRY(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MAX_F64,rows,width,&p->reduce_device,&r,e));
    TRY(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MAX_F64,rows,1,&p->reduce_device,&w,e));
    TRY(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_SUM_I64,rows,width,&p->reduce_device,&sum,e));
    o.mass=(lie_cuda_nucleus_mass_args){.abi_version=1,.struct_bytes=sizeof(o.mass),.rows=rows,.columns=width,.temperature=1,
        .device=p->reduce_device,.stream=p->stream,.logits=logits,.guard=guard,
        .scaled=lie_ss_device(p,LIE_SS_NSCALED,cells*8),.lane_a=lie_ss_device(p,LIE_SS_NA,cells*8),.lane_b=lie_ss_device(p,LIE_SS_NB,cells*8),
        .row_top=lie_ss_device(p,LIE_SS_NROWTOP,r.values_bytes),.top=lie_ss_device(p,LIE_SS_NTOP,w.values_bytes),
        .indices=lie_ss_device(p,LIE_SS_NINDEX,r.indices_bytes),.scratch=lie_ss_device(p,LIE_SS_NREDUCE,r.scratch_bytes>w.scratch_bytes?r.scratch_bytes:w.scratch_bytes)};
    o.mass.cast_f32=o.mass.lane_b;o.mass.mass=o.mass.lane_a;
    lie_cuda_nucleus_shares_args *frames[]={&o.shortlist,&o.whole_shard};
    for(uint32_t f=0;f<2;++f) {
        uint32_t count=f?width:1024,k=count<width?count:width,pad=count-k;lie_cuda_topk_sizes t;lie_cuda_sort_sizes s;
        const lie_ss_nucleus_sdk *sdk=p->nucleus_sdk+rows-1;
        TRY(lie_cuda_topk_f64_plan(rows,width,k,1,&p->topk_device,&t,e));
        TRY(lie_cuda_sort_plan(rows,k,8,1,k>4096,sdk->sort[f].minimum_grid,&s,e));
        lie_cuda_nucleus_shares_args *a=frames[f];
        *a=(lie_cuda_nucleus_shares_args){.abi_version=1,.struct_bytes=sizeof(*a),.count=count,.reduce_device=p->reduce_device,
            .mass=o.mass.mass,.ids=lie_ss_device(p,LIE_SS_NIDS,(uint64_t)rows*k*8),.kept=lie_ss_device(p,LIE_SS_NKEPT,(uint64_t)rows*k*8),
            .padding=lie_ss_device(p,LIE_SS_NPAD,(uint64_t)rows*pad*8),.padded_values=lie_ss_device(p,LIE_SS_NPADVAL,pad?(uint64_t)rows*count*8:0),
            .padded_ids=lie_ss_device(p,LIE_SS_NPADID,pad?(uint64_t)rows*count*8:0),.padded_kept=lie_ss_device(p,LIE_SS_NPADKEPT,pad?(uint64_t)rows*count*8:0),
            .sums=lie_ss_device(p,LIE_SS_NSUM,sum.values_bytes),.reduce_scratch=lie_ss_device(p,LIE_SS_NREDUCE,sum.scratch_bytes),
            .shard=lie_ss_device(p,LIE_SS_NSHARD,8),.host_shard=lie_ss_host(p,LIE_SS_HSHARD,8),
            .packet=lie_ss_device(p,LIE_SS_NPACKET,(uint64_t)rows*(count*3ull+2)*8),
            .host_packet=lie_ss_host(p,LIE_SS_HPACKET,(uint64_t)rows*(count*3ull+2)*8),
            .host_values=rows>1?(lie_cuda_span){p->host_values,(uint64_t)rows*count*8}:(lie_cuda_span){0}};
        a->ordered=(lie_cuda_topk_order_args){.abi_version=1,.struct_bytes=sizeof(a->ordered),.scalar_bytes=8};
        a->ordered.selection=(lie_cuda_topk_args){.abi_version=1,.struct_bytes=sizeof(a->ordered.selection),.rows=rows,.columns=width,.k=k,.largest=1,
            .device=p->topk_device,.stream=p->stream,.input=o.mass.scaled,.guard=guard,.scan=sdk->scan[f],
            .values=lie_ss_device(p,LIE_SS_NVALUES,t.values_bytes),.indices=lie_ss_device(p,LIE_SS_NINDICES,t.indices_bytes),
            .scratch=lie_ss_device(p,LIE_SS_NTOPK,t.scratch_bytes),.scan_scratch=lie_ss_device(p,LIE_SS_NSCAN,t.multiblock?(sdk->scan[f].bytes?sdk->scan[f].bytes:1):0)};
        a->ordered.sort=(lie_cuda_sort_args){.abi_version=1,.struct_bytes=sizeof(a->ordered.sort),.rows=rows,.columns=k,.scalar_bytes=8,.descending=1,.mode=k>4096,
            .stream=p->stream,.guard=guard,.sdk=sdk->sort[f],.input=k>4096?a->ordered.selection.values:(lie_cuda_span){0},
            .values=k>4096?lie_ss_device(p,LIE_SS_NSORTVAL,s.values_bytes):a->ordered.selection.values,
            .indices=k>4096?lie_ss_device(p,LIE_SS_NSORTID,s.indices_bytes):a->ordered.selection.indices,
            .scratch=lie_ss_device(p,LIE_SS_NSORTSCR,s.scratch_bytes),
            .primary_scratch=lie_ss_device(p,LIE_SS_NPRIMARY,k>4096?(sdk->sort[f].primary_bytes?sdk->sort[f].primary_bytes:1):0),
            .segment_scratch=lie_ss_device(p,LIE_SS_NSEGMENT,s.kind==LIE_CUDA_SORT_FULL_SEGMENTS?(sdk->sort[f].segment_bytes?sdk->sort[f].segment_bytes:1):0)};
        a->ordered.gathered_indices=lie_ss_device(p,LIE_SS_NGATHER,k>4096?(uint64_t)rows*k*8:0);
    }
    *out=o;return LIE_OK;
}
lie_status lie_ss_resources(lie_cuda_sampling_streams *p,lie_error *e) {
    p->bytes[LIE_SS_GUARD]=4;p->host_bytes[LIE_SS_HSTATUS]=4;
    uint32_t width=p->options.vocabulary,max_candidates=0;
    for(uint32_t g=0;g<p->sizes.groups;++g) {
        lie_ss_group_storage *s=p->storage+g;
        if(s->candidates>max_candidates)max_candidates=s->candidates;
        grow(p->bytes+LIE_SS_CAT,(uint64_t)s->max_rows*width*2);
        for(uint32_t rows=1;rows<=s->max_rows;++rows) {
            if(!s->candidates) {
                lie_cuda_reduce_sizes z={0};
                if(width>1)TRY(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_ARGMAX_BF16,rows,width,&p->reduce_device,&z,e));
                grow(p->bytes+LIE_SS_REDUCE,z.scratch_bytes);grow(p->bytes+LIE_SS_IDS+g,(uint64_t)rows*8);
            } else if(s->candidates<width) {
                lie_cuda_topk_sizes z;TRY(lie_cuda_topk_plan(rows,width,s->candidates,1,&p->topk_device,&z,e));
                TRY(lie_cuda_topk_scan_prepare(&z,p->stream,s->scan+rows-1,e));
                grow(p->bytes+LIE_SS_F32,z.input_bytes);grow(p->bytes+LIE_SS_VALUES+g,z.values_bytes);grow(p->bytes+LIE_SS_IDS+g,z.indices_bytes);
                grow(p->bytes+LIE_SS_TOPK,z.scratch_bytes);grow(p->bytes+LIE_SS_SCAN,z.multiblock?(s->scan[rows-1].bytes?s->scan[rows-1].bytes:1):0);
            } else grow(p->bytes+LIE_SS_VALUES+g,(uint64_t)rows*width*4);
        }
        grow(p->host_bytes+LIE_SS_HIDS,p->bytes[LIE_SS_IDS+g]);grow(p->host_bytes+LIE_SS_HVALUES,p->bytes[LIE_SS_VALUES+g]);
    }
    if(p->sizes.nucleus)for(uint32_t rows=1;rows<=p->options.max_stream_rows;++rows)TRY(nucleus_admit(p,rows,e));
    TRY(layout(p->bytes,p->offsets,LIE_SS_ROLES,&p->sizes.device_bytes,e));
    TRY(layout(p->host_bytes,p->host_offsets,LIE_SS_HOST_ROLES,&p->sizes.pinned_bytes,e));
    size_t choose_bytes=0;
    lie_choose_rows_options choose={1,sizeof(choose),p->options.max_stream_rows,max_candidates,width,SIZE_MAX};
    if(max_candidates)TRY(lie_choose_rows_plan(&choose,&choose_bytes,e));
    /* Draw/owner sizes use metadata only; real resources are allocated only
     * after every numerical plan/query and aggregate budget check succeeds. */
    if(p->sizes.device_bytes>p->options.device_budget_bytes || p->sizes.pinned_bytes>p->options.pinned_budget_bytes ||
       p->host_value_bytes>SIZE_MAX || p->sizes.metadata_bytes>UINT64_MAX-choose_bytes-p->host_value_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original stream sampling admission exceeds resource budgets");
    p->sizes.metadata_bytes+=choose_bytes+p->host_value_bytes;
    /* The nucleus metadata formula is independent of the bound spans. */
    if(p->sizes.nucleus) {
        lie_nucleus_options draw={1,sizeof(draw),p->options.max_stream_rows,1,width>1024?width:1024,width,SIZE_MAX};
        size_t n;TRY(lie_nucleus_plan(&draw,&n,e));
        p->nucleus_metadata=n+sizeof(lie_cuda_nucleus_flow)+(size_t)p->options.max_stream_rows*sizeof(lie_nucleus_pick);
        if(p->sizes.metadata_bytes>UINT64_MAX-p->nucleus_metadata)return fail(e,LIE_RESOURCE_LIMIT,"Sampling nucleus metadata overflows");
        p->sizes.metadata_bytes+=p->nucleus_metadata;
    }
    if(p->sizes.metadata_bytes>p->options.metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Sampling HOST metadata exceeds budget");
    void *device=NULL;lie_status r=lie_cuda_memory_allocate(p->memory,p->sizes.device_bytes,&device,e);
    p->arena=(lie_cuda_span){device,device?p->sizes.device_bytes:0};TRY(r);
    void *host=NULL;cudaError_t code=cudaMallocHost(&host,(size_t)p->sizes.pinned_bytes);
    p->host=(lie_cuda_span){host,host?p->sizes.pinned_bytes:0};TRY(result(code,e));
    if(p->host_value_bytes) {p->host_values=calloc(1,(size_t)p->host_value_bytes);if(!p->host_values)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original contiguous nucleus HOST values");}
    if(max_candidates)TRY(lie_choose_rows_create(&choose,&p->choose,e));
    if(p->sizes.nucleus) {
        lie_cuda_nucleus_flow_options o;
        /* Planning ignores metadata_budget only until exact owner bytes are
         * known. The dummy roles are actual owned loans, never fake addresses. */
        size_t admitted=p->nucleus_metadata;p->nucleus_metadata=0;
        TRY(lie_ss_nucleus_options(p,p->options.max_stream_rows,lie_ss_device(p,LIE_SS_CAT,(uint64_t)p->options.max_stream_rows*width*2),lie_ss_device(p,LIE_SS_GUARD,4),&o,e));
        lie_cuda_nucleus_flow_sizes z;TRY(lie_cuda_nucleus_flow_plan(&o,&z,e));
        if(z.metadata_bytes!=admitted)return fail(e,LIE_INVALID,"Sampling nucleus metadata differs from admission");
        p->nucleus_metadata=z.metadata_bytes;o.metadata_budget_bytes=z.metadata_bytes;
        TRY(lie_cuda_nucleus_flow_create(&o,&p->nucleus,e));
    }
    return LIE_OK;
}
lie_status lie_cuda_sampling_streams_create(lie_cuda_memory *memory,lie_cuda_completion *completion,
    const lie_cuda_sampling_streams_options *o,lie_cuda_sampling_streams **out,lie_error *e) {
    if(!memory || !completion || !o || !out || *out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->slots || o->slots>LIE_DRAFT_MAX_SLOTS || !o->sampling || (uintptr_t)o->sampling%_Alignof(lie_draft_sampling) ||
       !o->max_stream_rows || o->max_stream_rows>65535 || !o->max_rows || o->max_rows>65535 || o->max_stream_rows>o->max_rows ||
       !o->vocabulary || o->vocabulary>INT32_MAX || (uint64_t)o->slots*sizeof(*o->sampling)>UINTPTR_MAX-(uintptr_t)o->sampling)
        return fail(e,LIE_INVALID,"Invalid original stream sampling admission");
    lie_draft_sampling copied[LIE_DRAFT_MAX_SLOTS];uint32_t counts[LIE_DRAFT_MAX_SLOTS],caps[LIE_DRAFT_MAX_SLOTS]={0},groups=0,nucleus_streams=0;
    for(uint32_t i=0;i<o->slots;++i) {
        copied[i]=o->sampling[i];const lie_draft_sampling *s=copied+i;
        if(s->present>1 || (s->present && (!isfinite(s->options.temperature) || !isfinite(s->options.top_p) || s->options.top_p<0 || s->options.top_p>1 ||
           !isfinite(s->min_p) || s->min_p<0)))return fail(e,LIE_INVALID,"Invalid original stream sampling policy");
        int greedy=!s->present || s->options.temperature<=0;
        if(!greedy&&!s->options.top_k)++nucleus_streams;
        uint64_t k=greedy?0:(!s->options.top_k?o->vocabulary:(uint64_t)s->options.top_k+8);
        uint32_t count=k>o->vocabulary?o->vocabulary:(uint32_t)k,g=0;
        while(g<groups && counts[g]!=count)++g;
        if(g==groups)counts[groups++]=count;
        caps[g]+=o->max_stream_rows;if(caps[g]>o->max_rows)caps[g]=o->max_rows;
    }
    uint64_t metadata=sizeof(lie_cuda_sampling_streams)+(uint64_t)o->max_rows*12+
        (uint64_t)o->max_stream_rows*sizeof(lie_nucleus_pick);
    if(nucleus_streams)metadata+=(uint64_t)o->max_stream_rows*sizeof(lie_ss_nucleus_sdk);
    for(uint32_t g=0;g<groups;++g)if(counts[g] && counts[g]<o->vocabulary)metadata+=(uint64_t)caps[g]*sizeof(lie_cuda_topk_scan_plan);
    if(metadata>SIZE_MAX || metadata>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Sampling control metadata exceeds admission budget");
    int device;TRY(result(cudaGetDevice(&device),e));
    lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(completion,&state,e));
    if(state.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Sampling admission requires the idle borrowed completion");
    lie_cuda_sampling_streams *p=calloc(1,(size_t)metadata);
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original stream sampling owner");
    *out=p;p->owner=pthread_self();p->device=device;p->memory=memory;p->completion=completion;p->options=*o;p->options.sampling=p->sampling;
    memcpy(p->sampling,copied,(size_t)o->slots*sizeof(*copied));p->status.phase=LIE_SAMPLE_STREAMS_FAILED;
    p->sizes=(lie_cuda_sampling_streams_sizes){.metadata_bytes=metadata,.slots=o->slots,
        .max_stream_rows=o->max_stream_rows,.max_rows=o->max_rows,.vocabulary=o->vocabulary,
        .groups=groups,.nucleus=nucleus_streams};
    char *at=(char *)(p+1);p->positions=(uint64_t *)at;at+=(uint64_t)o->max_rows*8;
    /* Keep the following pointer-bearing SDK arrays naturally aligned. */
    p->nucleus_picks=(lie_nucleus_pick *)at;at+=(uint64_t)o->max_stream_rows*sizeof(lie_nucleus_pick);
    if(nucleus_streams) {
        p->nucleus_sdk=(lie_ss_nucleus_sdk *)at;
        at+=(uint64_t)o->max_stream_rows*sizeof(lie_ss_nucleus_sdk);
    }
    for(uint32_t g=0;g<groups;++g) {
        p->storage[g]=(lie_ss_group_storage){counts[g],caps[g],NULL};
        if(counts[g] && counts[g]<o->vocabulary){p->storage[g].scan=(lie_cuda_topk_scan_plan *)at;at+=(uint64_t)caps[g]*sizeof(lie_cuda_topk_scan_plan);}
    }
    p->picks=(int32_t *)at;
    TRY(lie_cuda_memory_pin(memory,&p->stream,e));p->pinned=1;void *queue=NULL;TRY(lie_cuda_completion_stream(completion,&queue,e));
    if(queue!=p->stream)return fail(e,LIE_INVALID,"Sampling memory and completion use different queues");
    int sm,threads,regs,blocks;
    TRY(result(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device),e));
    TRY(result(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,device),e));
    TRY(result(cudaDeviceGetAttribute(&regs,cudaDevAttrMaxRegistersPerMultiprocessor,device),e));
    TRY(result(cudaDeviceGetAttribute(&blocks,cudaDevAttrMaxBlocksPerMultiprocessor,device),e));
    if(sm<=0 || threads<=0 || regs<=0 || blocks<=0)return fail(e,LIE_BACKEND_FAILED,"Invalid original sampling device attributes");
    p->topk_device=(lie_cuda_topk_device){(uint32_t)sm,(uint32_t)regs,(uint32_t)blocks};p->reduce_device=(lie_cuda_row_reduce_device){(uint32_t)sm,(uint32_t)threads};
    TRY(lie_ss_resources(p,e));p->status.phase=LIE_SAMPLE_STREAMS_IDLE;return LIE_OK;
}
lie_status lie_cuda_sampling_streams_sizes_get(lie_cuda_sampling_streams *p,lie_cuda_sampling_streams_sizes *out,lie_error *e) {
    TRY(lie_ss_check(p,0,e));if(!out)return fail(e,LIE_INVALID,"Missing sampling resource output");*out=p->sizes;return LIE_OK;
}
lie_status lie_cuda_sampling_streams_close(lie_cuda_sampling_streams **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing stream sampling handle");
    lie_cuda_sampling_streams *p=*out;if(!p)return LIE_OK;TRY(lie_ss_check(p,1,e));
    if(p->status.needs_drain || (p->status.phase!=LIE_SAMPLE_STREAMS_IDLE && p->status.phase!=LIE_SAMPLE_STREAMS_READY && p->status.phase!=LIE_SAMPLE_STREAMS_FAILED))
        return fail(e,LIE_INVALID,"Stream sampling still owns queued operands");
    TRY(lie_cuda_nucleus_flow_close(&p->nucleus,e));
    if(p->arena.data){TRY(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){p->arena.data,p->arena.bytes},e));p->arena=(lie_cuda_span){0};}
    if(p->host.data){TRY(result(cudaFreeHost(p->host.data),e));p->host=(lie_cuda_span){0};}
    if(p->pinned){TRY(lie_cuda_memory_unpin(p->memory,e));p->pinned=0;}
    lie_choose_rows_close(&p->choose);free(p->host_values);free(p);*out=NULL;return LIE_OK;
}
