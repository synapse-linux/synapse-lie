/* SPDX-License-Identifier: MIT */
/* HOST fixture descriptors only; no CUDA arithmetic or model forward. */
#ifndef LIE_TEST_NUCLEUS_SHARES_FIXTURE_H
#define LIE_TEST_NUCLEUS_SHARES_FIXTURE_H
#include "lie/cuda_nucleus_shares.h"
#include <assert.h>
static inline lie_cuda_span lie_nucleus_fixture_loan(uint32_t slot,uint64_t bytes) {
    return bytes?(lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x10000000000)*(slot+1)),bytes}:(lie_cuda_span){0};
}
static inline lie_cuda_nucleus_shares_args lie_nucleus_shares_fixture(uint32_t rows,uint32_t width,uint32_t count,int64_t offset,int64_t *host_width) {
    lie_cuda_nucleus_shares_args a={.abi_version=1,.struct_bytes=sizeof(a),.count=count,.offset=offset,.reduce_device={48,2048}};
    lie_cuda_topk_order_args *o=&a.ordered;*o=(lie_cuda_topk_order_args){.abi_version=1,.struct_bytes=sizeof(*o),.scalar_bytes=8};
    o->selection=(lie_cuda_topk_args){.abi_version=1,.struct_bytes=sizeof(o->selection),.rows=rows,.columns=width,
        .k=count<width?count:width,.largest=1,.device={48,65536,24},.stream=(void *)(uintptr_t)1};
    lie_cuda_topk_sizes t;lie_cuda_sort_sizes s;lie_cuda_reduce_sizes r;lie_error e={0};
    assert(lie_cuda_topk_f64_plan(rows,width,o->selection.k,1,&o->selection.device,&t,&e)==LIE_OK);
    if(t.multiblock)o->selection.scan=(lie_cuda_topk_scan_plan){1,sizeof(o->selection.scan),300400,t.num_blocks,t.blocks_per_slice,4096};
    o->selection.input=lie_nucleus_fixture_loan(0,t.input_bytes);o->selection.values=lie_nucleus_fixture_loan(1,t.values_bytes);o->selection.indices=lie_nucleus_fixture_loan(2,t.indices_bytes);
    o->selection.scratch=lie_nucleus_fixture_loan(3,t.scratch_bytes);o->selection.scan_scratch=lie_nucleus_fixture_loan(4,o->selection.scan.bytes);o->selection.guard=lie_nucleus_fixture_loan(5,4);
    o->sort=(lie_cuda_sort_args){.abi_version=1,.struct_bytes=sizeof(o->sort),.rows=rows,.columns=t.k,
        .scalar_bytes=8,.descending=1,.mode=t.k>4096,.stream=o->selection.stream,.guard=o->selection.guard};
    assert(lie_cuda_sort_plan(rows,t.k,8,1,o->sort.mode,48,&s,&e)==LIE_OK);
    o->sort.sdk=(lie_cuda_sort_sdk_plan){1,sizeof(o->sort.sdk),300400,rows,t.k,8,1,o->sort.mode,
        t.k>1 && t.k<=128?48:0,o->sort.mode?4096:0,s.kind==LIE_CUDA_SORT_FULL_SEGMENTS?8192:0};
    o->sort.input=o->sort.mode?o->selection.values:(lie_cuda_span){0};
    o->sort.values=o->sort.mode?lie_nucleus_fixture_loan(6,s.values_bytes):o->selection.values;
    o->sort.indices=o->sort.mode?lie_nucleus_fixture_loan(7,s.indices_bytes):o->selection.indices;
    o->sort.scratch=lie_nucleus_fixture_loan(8,s.scratch_bytes);o->sort.primary_scratch=lie_nucleus_fixture_loan(9,o->sort.sdk.primary_bytes);
    o->sort.segment_scratch=lie_nucleus_fixture_loan(10,o->sort.sdk.segment_bytes);o->gathered_indices=o->sort.mode?lie_nucleus_fixture_loan(11,t.indices_bytes):(lie_cuda_span){0};
    uint32_t pad=count-t.k;uint64_t n=(uint64_t)rows*count*8;
    a.mass=lie_nucleus_fixture_loan(12,t.input_bytes);a.ids=lie_nucleus_fixture_loan(13,t.indices_bytes);a.kept=lie_nucleus_fixture_loan(14,t.indices_bytes);
    a.padding=lie_nucleus_fixture_loan(15,(uint64_t)rows*pad*8);a.padded_values=lie_nucleus_fixture_loan(16,pad?n:0);
    a.padded_ids=lie_nucleus_fixture_loan(17,pad?n:0);a.padded_kept=lie_nucleus_fixture_loan(18,pad?n:0);
    assert(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_SUM_I64,rows,width,&a.reduce_device,&r,&e)==LIE_OK);
    a.sums=lie_nucleus_fixture_loan(19,r.values_bytes);a.reduce_scratch=lie_nucleus_fixture_loan(20,r.scratch_bytes);a.shard=lie_nucleus_fixture_loan(21,8);
    a.host_shard=(lie_cuda_span){host_width,8};a.packet=lie_nucleus_fixture_loan(23,(uint64_t)rows*(count*3+2)*8);
    a.host_packet=lie_nucleus_fixture_loan(24,a.packet.bytes);a.host_values=lie_nucleus_fixture_loan(25,rows>1?n:0);
    return a;
}
#endif
