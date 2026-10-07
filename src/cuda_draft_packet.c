/* SPDX-License-Identifier: MIT */
/* TensorFold17c73e18 _picks tensor order and one packet readback. */
#include "cuda_draft_packet_internal.h"
#include <cuda_runtime_api.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static int span(lie_cuda_span s,uint64_t n,uint32_t alignment) {
    uintptr_t p=(uintptr_t)s.data;return p && !(p%alignment) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return n && m && (x<=y?y-x<n:x-y<m);
}
lie_status lie_cuda_draft_packet_submit(lie_cuda_draft_packet *p,lie_cuda_span source,uint32_t source_rows,
    const uint32_t *selected,const uint32_t *slots,const uint64_t *positions,uint32_t rows,lie_cuda_span guard,lie_error *e) {
    TRY(lie_cuda_draft_packet_check(p,0,e));
    if(p->busy || !selected || !positions || !slots || !rows || rows>source_rows || source_rows>p->sizes.max_rows)
        return fail(e,LIE_INVALID,"Invalid draft packet cohort or active frontier");
    uint32_t k;TRY(lie_draft_sampler_width(p->sampler,slots,rows,&k,e));
    lie_cuda_draft_packet_launch_args args={.source=source,.source_rows=source_rows,.arena=p->arena,.guard=guard,.stream=p->stream};
    args.serial_greedy=!p->sampling[slots[0]].present || p->sampling[slots[0]].options.temperature<=0;
    TRY(p->serial?lie_cuda_draft_initial_packet_plan(p->sizes.vocabulary,k,args.serial_greedy,&p->topk_device,&p->reduce_device,&args.layout,e):
        lie_cuda_draft_packet_plan(rows,p->sizes.vocabulary,k,&p->topk_device,&p->reduce_device,&args.layout,e));
    for(uint32_t i=0;i<rows;++i) {
        if(selected[i]>=source_rows || (i && selected[i]<=selected[i-1]))return fail(e,LIE_INVALID,"Draft selected rows must preserve original ordered filtering");
        args.selected[i]=selected[i];
    }
    uint64_t input=(uint64_t)source_rows*p->sizes.vocabulary*2;
    if(!span(source,input,16) || !span(guard,4,4) || !span(p->arena,args.layout.arena_bytes,16) ||
       !span(p->host,args.layout.readback_bytes,4) || overlap(source,input,p->arena,p->arena.bytes) ||
       overlap(guard,4,p->arena,p->arena.bytes) || overlap(guard,4,source,input) ||
       overlap(p->scan_scratch,p->scan_scratch.bytes,source,input) || overlap(p->scan_scratch,p->scan_scratch.bytes,guard,4))
        return fail(e,LIE_INVALID,"Invalid or overlapping draft packet loans");
    lie_cuda_draft_packet_layout *z=&args.layout;
    lie_cuda_topk_args top={.abi_version=1,.struct_bytes=sizeof(top),.rows=rows,.columns=z->columns,.k=k,.largest=1,
        .device=p->topk_device,.stream=p->stream,.input=lie_packet_slice(p->arena,z->f32_offset,z->topk.input_bytes),
        .values=lie_packet_slice(p->arena,z->values_offset,z->topk.values_bytes),.indices=lie_packet_slice(p->arena,z->indices_offset,z->topk.indices_bytes),
        .scratch=lie_packet_slice(p->arena,z->topk_offset,z->topk.scratch_bytes),.scan_scratch=p->scan_scratch,.guard=guard,.scan=p->scan[rows-1]};
    lie_cuda_row_reduce_args reduce={.abi_version=1,.struct_bytes=sizeof(reduce),.rows=rows,.columns=z->columns,
        .device=p->reduce_device,.stream=p->stream,.input=top.input,
        .scratch=lie_packet_slice(p->arena,z->reduce_offset,z->reduce.scratch_bytes),
        .maximum=lie_packet_slice(p->arena,z->maximum_offset,z->reduce.max_bytes),
        .first_index=lie_packet_slice(p->arena,z->column_offset,z->reduce.index_bytes),
        .logsumexp=lie_packet_slice(p->arena,z->lse_offset,z->reduce.lse_bytes),.guard=guard};
    lie_cuda_topk_sizes ts;lie_cuda_row_reduce_sizes rs;
    if(!p->serial || !args.serial_greedy)TRY(lie_cuda_topk_validate(&top,&ts,e));
    TRY(lie_cuda_row_reduce_validate(&reduce,&rs,e));
    /* Version refusal must precede even the input gather/conversion. */
    if((!p->serial || !args.serial_greedy) && ts.multiblock) {extern lie_status lie_cuda_topk_scan_check(const lie_cuda_topk_scan_plan *,lie_error *);TRY(lie_cuda_topk_scan_check(&top.scan,e));}
    p->args=args;memcpy(p->slots,slots,(size_t)rows*4);memcpy(p->positions,positions,(size_t)rows*8);
    p->busy=1;p->failed=1; /* from here every partial error retains all loans */
    if(rows!=source_rows)TRY(lie_cuda_draft_packet_launch(LIE_PACKET_FILTER,&p->args,e));
    TRY(lie_cuda_draft_packet_launch(LIE_PACKET_F32,&p->args,e));
    if(p->serial) {
        TRY(lie_cuda_row_reduce_enqueue_lse(&reduce,e));
        if(args.serial_greedy) {
            TRY(lie_cuda_row_reduce_enqueue_max_index(&reduce,e));
            TRY(lie_cuda_draft_packet_launch(LIE_PACKET_COLUMN_F32,&p->args,e));
        } else {
            TRY(lie_cuda_topk_enqueue(&top,e));
            TRY(lie_cuda_draft_packet_launch(LIE_PACKET_INDEX_F32,&p->args,e));
        }
        TRY(lie_cuda_draft_initial_packet_launch(&p->args,e));
    } else {
        TRY(lie_cuda_topk_enqueue(&top,e));TRY(lie_cuda_row_reduce_enqueue(&reduce,e));
        TRY(lie_cuda_draft_packet_launch(LIE_PACKET_INDEX_F32,&p->args,e));
        TRY(lie_cuda_draft_packet_launch(LIE_PACKET_COLUMN_F32,&p->args,e));
        TRY(lie_cuda_draft_packet_launch(LIE_PACKET_CAT,&p->args,e));
    }
    TRY(lie_cuda_draft_packet_launch(LIE_PACKET_STATUS,&p->args,e));
    cudaError_t status=cudaMemcpyAsync(p->host.data,(char *)p->arena.data+z->packet_offset,(size_t)z->readback_bytes,cudaMemcpyDeviceToHost,p->stream);
    if(status!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(status));
    p->failed=0;return LIE_OK;
}
lie_status lie_cuda_draft_packet_sample_retired(lie_cuda_draft_packet *p,lie_draft_pick *out,uint32_t n,lie_error *e) {
    TRY(lie_cuda_draft_packet_check(p,0,e));
    lie_cuda_draft_packet_layout *z=&p->args.layout;
    if(!p->busy || !out || n!=z->rows)return fail(e,LIE_INVALID,"No retired draft packet for this cohort");
    uint32_t status;memcpy(&status,(char *)p->host.data+z->packet_bytes,4);
    if(status) {p->failed=1;return fail(e,LIE_BACKEND_FAILED,"Draft numerical validation failed");}
    if(overlap((lie_cuda_span){out,(uint64_t)n*sizeof(*out)},(uint64_t)n*sizeof(*out),p->host,p->host.bytes) ||
       overlap((lie_cuda_span){out,(uint64_t)n*sizeof(*out)},(uint64_t)n*sizeof(*out),(lie_cuda_span){p,sizeof(*p)},sizeof(*p)) ||
       overlap((lie_cuda_span){out,(uint64_t)n*sizeof(*out)},(uint64_t)n*sizeof(*out),(lie_cuda_span){p->columns,(uint64_t)p->sizes.max_rows*p->sizes.maximum_k*4},(uint64_t)p->sizes.max_rows*p->sizes.maximum_k*4))
        return fail(e,LIE_INVALID,"Draft picks alias owner or packet storage");
    const float *packet=p->host.data;lie_draft_candidates candidates[16];uint64_t stride=(uint64_t)z->k*2+3;
    if(p->serial) {
        uint32_t greedy=p->args.serial_greedy;int32_t *columns=p->columns;uint32_t col=0;
        for(uint32_t j=0;j<(greedy?1:z->k);++j) {
            float v=packet[greedy?2:z->k+1+j];
            if(!isfinite(v) || v<0 || (double)v>=z->columns || truncf(v)!=v) {p->failed=1;return fail(e,LIE_BACKEND_FAILED,"Invalid completed initial draft column conversion");}
            columns[j]=(int32_t)v;if(greedy)col=(uint32_t)v;
        }
        candidates[0]=(lie_draft_candidates){z->k,col,0,packet,columns,greedy?packet[0]:0,packet[greedy?1:z->k]};
        lie_status r=lie_draft_sampler_pick(p->sampler,p->slots,p->positions,candidates,1,out,e);
        if(r!=LIE_OK){p->failed=1;return r;}p->busy=0;return LIE_OK;
    }
    /* Validate every float index before C integer conversion (including NaN).
     * Original idx.float()/col.float() may round for a wider vocabulary; the
     * resulting integer, rather than pre-conversion I64, is authoritative. */
    for(uint32_t i=0;i<n;++i) {const float *row=packet+(uint64_t)i*stride;
        for(uint32_t j=0;j<=z->k;++j) {float v=row[j==z->k?2*z->k+1:z->k+j];
            if(!isfinite(v) || v<0 || (double)v>=z->columns || truncf(v)!=v) {p->failed=1;return fail(e,LIE_BACKEND_FAILED,"Invalid completed draft column conversion");}
        }
    }
    for(uint32_t i=0;i<n;++i) {const float *row=packet+(uint64_t)i*stride;int32_t *columns=p->columns+(size_t)i*z->k;
        for(uint32_t j=0;j<z->k;++j)columns[j]=(int32_t)row[z->k+j];
        candidates[i]=(lie_draft_candidates){z->k,(uint32_t)row[2*z->k+1],0,row,columns,row[2*z->k],row[2*z->k+2]};
    }
    TRY(lie_draft_sampler_pick(p->sampler,p->slots,p->positions,candidates,n,out,e));p->busy=0;return LIE_OK;
}
