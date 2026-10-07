/* SPDX-License-Identifier: MIT */
/* Actual C17 ordered shares submission over inert endpoints. HOST ONLY. */
#include "lie/cuda_nucleus_shares.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
typedef struct {uint32_t family,op,rows,columns;uint64_t value;} operation;
static operation trace[32];
static lie_cuda_nucleus_shares_args expected;
static uint32_t calls,fail_at;
static int64_t host_shard;
static uint64_t packet[128],values[64],positions[8];
static uint64_t bits(double d) {uint64_t n;memcpy(&n,&d,8);return n;}
static int same(lie_cuda_span a,lie_cuda_span b) {return a.data==b.data && a.bytes==b.bytes;}
static lie_status record(operation op) {
    assert(calls<32);trace[calls++]=op;return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
const char *cudaGetErrorString(cudaError_t code) {(void)code;return "inert original shares failure";}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t bytes,int kind,cudaStream_t stream) {
    assert(stream==expected.ordered.selection.stream);
    if(kind==cudaMemcpyHostToDevice) {
        assert(dst==expected.shard.data && src==expected.host_shard.data && bytes==8);
        int64_t width;memcpy(&width,src,8);assert(width==expected.ordered.selection.columns);
        return record((operation){4,0,1,1,(uint64_t)width})==LIE_OK?cudaSuccess:cudaErrorUnknown;
    }
    assert(kind==cudaMemcpyDeviceToHost && dst==expected.host_packet.data && src==expected.packet.data);
    uint32_t columns=expected.count*3+2;
    assert(bytes==(uint64_t)expected.ordered.selection.rows*columns*8);
    return record((operation){4,1,expected.ordered.selection.rows,columns,0})==LIE_OK?cudaSuccess:cudaErrorUnknown;
}
lie_status lie_cuda_topk_order_enqueue(const lie_cuda_topk_order_args *a,lie_error *e) {
    lie_cuda_topk_order_sizes z;assert(lie_cuda_topk_order_validate(a,&z,e)==LIE_OK);
    assert(a==&expected.ordered || (same(a->selection.input,expected.ordered.selection.input) &&
        same(a->selection.values,expected.ordered.selection.values) && same(a->selection.indices,expected.ordered.selection.indices)));
    assert(a->scalar_bytes==8 && a->selection.rows==expected.ordered.selection.rows &&
        a->selection.columns==expected.ordered.selection.columns && a->selection.k==expected.ordered.selection.k &&
        a->selection.largest==1 && a->sort.descending==1 && a->selection.stream==expected.ordered.selection.stream);
    return record((operation){0,0,a->selection.rows,a->selection.columns,a->selection.k});
}
lie_status lie_cuda_pointwise_enqueue(const lie_cuda_pointwise_args *p,lie_error *e) {
    lie_cuda_pointwise_sizes z;assert(lie_cuda_pointwise_validate(p,&z,e)==LIE_OK);
    assert(p->stream==expected.ordered.selection.stream && same(p->guard,expected.ordered.selection.guard) &&
        p->rows==expected.ordered.selection.rows);
    uint64_t value=(uint64_t)p->integer;
    if(p->op==LIE_POINT_ADD_I64_SCALAR)assert(p->columns==expected.ordered.selection.k &&
        same(p->input,expected.ordered.selection.indices) && same(p->output,expected.ids) && p->integer==expected.offset);
    else {
        assert(same(p->output,expected.padding) && p->columns==expected.count-expected.ordered.selection.k);
        assert(p->op==LIE_POINT_FILL_I64 || p->op==LIE_POINT_FILL_F64);
        if(p->op==LIE_POINT_FILL_F64){assert(p->scalar==-INFINITY);value=bits(p->scalar);}
        else assert(p->integer==-1 || p->integer==0);
    }
    return record((operation){1,p->op,p->rows,p->columns,value});
}
lie_status lie_cuda_gather_i64_enqueue(const lie_cuda_gather_args *a,lie_error *e) {
    lie_cuda_gather_sizes z;assert(lie_cuda_gather_i64_validate(a,&z,e)==LIE_OK);
    assert(a->rows==expected.ordered.selection.rows && a->source_columns==expected.ordered.selection.columns &&
        a->columns==expected.ordered.selection.k && same(a->input,expected.mass) &&
        same(a->indices,expected.ordered.selection.indices) && same(a->output,expected.kept));
    assert(a->stream==expected.ordered.selection.stream && same(a->guard,expected.ordered.selection.guard));
    return record((operation){3,0,a->rows,a->source_columns,a->columns});
}
lie_status lie_cuda_reduce_enqueue(const lie_cuda_reduce_args *a,lie_error *e) {
    lie_cuda_reduce_sizes z;assert(lie_cuda_reduce_validate(a,&z,e)==LIE_OK);
    assert(a->op==LIE_CUDA_REDUCE_SUM_I64 && same(a->input,expected.mass) && same(a->values,expected.sums) &&
        same(a->scratch,expected.reduce_scratch) && a->rows==expected.ordered.selection.rows &&
        a->columns==expected.ordered.selection.columns && a->stream==expected.ordered.selection.stream &&
        same(a->guard,expected.ordered.selection.guard));
    return record((operation){6,a->op,a->rows,a->columns,1});
}
lie_status lie_cuda_cat_enqueue(const lie_cuda_cat_args *a,lie_error *e) {
    lie_cuda_cat_sizes z;assert(lie_cuda_cat_validate(a,&z,e)==LIE_OK);
    assert(a->dimension==1 && a->scalar_bytes==8 && a->stream==expected.ordered.selection.stream &&
        a->multiprocessors==expected.ordered.selection.device.multiprocessors && same(a->guard,expected.ordered.selection.guard));
    uint32_t op;
    if(a->count==2) {
        assert(expected.count>expected.ordered.selection.k);
        const lie_cuda_span first[]={expected.ordered.selection.values,expected.ids,expected.kept};
        const lie_cuda_span output[]={expected.padded_values,expected.padded_ids,expected.padded_kept};
        for(op=0;op<3 && !same(a->output,output[op]);++op){}assert(op<3);
        assert(same(a->inputs[0].data,first[op]) && same(a->inputs[1].data,expected.padding) &&
            a->inputs[0].columns==expected.ordered.selection.k &&
            a->inputs[1].columns==expected.count-expected.ordered.selection.k);
        for(uint32_t i=0;i<2;++i)assert(a->inputs[i].rows==expected.ordered.selection.rows && !a->inputs[i].row_broadcast);
    } else {
        assert(a->count==5 && same(a->output,expected.packet));op=3;
        uint32_t pad=expected.count>expected.ordered.selection.k;
        const lie_cuda_span first[]={pad?expected.padded_values:expected.ordered.selection.values,
            pad?expected.padded_ids:expected.ids,pad?expected.padded_kept:expected.kept,expected.sums,expected.shard};
        for(uint32_t i=0;i<5;++i)assert(same(a->inputs[i].data,first[i]) &&
            a->inputs[i].rows==expected.ordered.selection.rows && a->inputs[i].columns==(i<3?expected.count:1u) &&
            a->inputs[i].row_broadcast==(i==4));
        assert(z.all_contiguous==(expected.ordered.selection.rows==1));
    }
    return record((operation){2,op,z.rows,z.columns,op==3 && z.rows>1});
}
static lie_cuda_span loan(uint32_t slot,uint64_t bytes) {
    return bytes?(lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x10000000000)*(slot+1)),bytes}:(lie_cuda_span){0};
}
static lie_cuda_nucleus_shares_args args(uint32_t rows,uint32_t width,uint32_t count,int64_t offset) {
    lie_cuda_nucleus_shares_args a={.abi_version=1,.struct_bytes=sizeof(a),.count=count,.offset=offset,.reduce_device={48,2048}};
    lie_cuda_topk_order_args *o=&a.ordered;*o=(lie_cuda_topk_order_args){.abi_version=1,.struct_bytes=sizeof(*o),.scalar_bytes=8};
    o->selection=(lie_cuda_topk_args){.abi_version=1,.struct_bytes=sizeof(o->selection),.rows=rows,.columns=width,
        .k=count<width?count:width,.largest=1,.device={48,65536,24},.stream=(void *)(uintptr_t)1};
    lie_cuda_topk_sizes t;lie_cuda_sort_sizes s;lie_cuda_reduce_sizes r;lie_error e={0};
    assert(lie_cuda_topk_f64_plan(rows,width,o->selection.k,1,&o->selection.device,&t,&e)==LIE_OK);
    if(t.multiblock)o->selection.scan=(lie_cuda_topk_scan_plan){1,sizeof(o->selection.scan),300400,t.num_blocks,t.blocks_per_slice,4096};
    o->selection.input=loan(0,t.input_bytes);o->selection.values=loan(1,t.values_bytes);o->selection.indices=loan(2,t.indices_bytes);
    o->selection.scratch=loan(3,t.scratch_bytes);o->selection.scan_scratch=loan(4,o->selection.scan.bytes);o->selection.guard=loan(5,4);
    o->sort=(lie_cuda_sort_args){.abi_version=1,.struct_bytes=sizeof(o->sort),.rows=rows,.columns=t.k,
        .scalar_bytes=8,.descending=1,.mode=t.k>4096,.stream=o->selection.stream,.guard=o->selection.guard};
    assert(lie_cuda_sort_plan(rows,t.k,8,1,o->sort.mode,48,&s,&e)==LIE_OK);
    o->sort.sdk=(lie_cuda_sort_sdk_plan){1,sizeof(o->sort.sdk),300400,rows,t.k,8,1,o->sort.mode,
        t.k>1 && t.k<=128?48:0,o->sort.mode?4096:0,s.kind==LIE_CUDA_SORT_FULL_SEGMENTS?8192:0};
    o->sort.input=o->sort.mode?o->selection.values:(lie_cuda_span){0};
    o->sort.values=o->sort.mode?loan(6,s.values_bytes):o->selection.values;
    o->sort.indices=o->sort.mode?loan(7,s.indices_bytes):o->selection.indices;
    o->sort.scratch=loan(8,s.scratch_bytes);o->sort.primary_scratch=loan(9,o->sort.sdk.primary_bytes);
    o->sort.segment_scratch=loan(10,o->sort.sdk.segment_bytes);o->gathered_indices=o->sort.mode?loan(11,t.indices_bytes):(lie_cuda_span){0};
    uint32_t pad=count-t.k;uint64_t n=(uint64_t)rows*count*8;
    a.mass=loan(12,t.input_bytes);a.ids=loan(13,t.indices_bytes);a.kept=loan(14,t.indices_bytes);
    a.padding=loan(15,(uint64_t)rows*pad*8);a.padded_values=loan(16,pad?n:0);
    a.padded_ids=loan(17,pad?n:0);a.padded_kept=loan(18,pad?n:0);
    assert(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_SUM_I64,rows,width,&a.reduce_device,&r,&e)==LIE_OK);
    a.sums=loan(19,r.values_bytes);a.reduce_scratch=loan(20,r.scratch_bytes);a.shard=loan(21,8);
    a.host_shard=(lie_cuda_span){&host_shard,8};a.packet=loan(23,(uint64_t)rows*(count*3+2)*8);
    a.host_packet=loan(24,a.packet.bytes);a.host_values=loan(25,rows>1?n:0);
    return a;
}
static void emit(uint32_t first,uint32_t last) {
    putchar('[');for(uint32_t i=first;i<last;++i)printf("%s[%u,%u,%u,%u,%llu]",i>first?",":"",
        trace[i].family,trace[i].op,trace[i].rows,trace[i].columns,(unsigned long long)trace[i].value);putchar(']');
}
static void execute(lie_cuda_nucleus_shares_args a,int report) {
    expected=a;lie_cuda_nucleus_shares_sizes z;lie_error e={0};
    assert(lie_cuda_nucleus_shares_validate(&a,&z,&e)==LIE_OK);
    calls=fail_at=0;assert(lie_cuda_nucleus_shares_begin(&a,&e)==LIE_OK);
    uint32_t prefix=calls;assert(prefix==4+(z.pad?6u:0u));
    assert(trace[prefix-1].family==4 && trace[prefix-1].op==0);
    assert(lie_cuda_nucleus_shares_after_shard_retired(&a,&e)==LIE_OK && calls==prefix+3);
    assert(trace[prefix].family==6 && trace[prefix+1].family==2 && trace[prefix+2].family==4 && trace[prefix+2].op==1);
    uint32_t total=calls;
    if(report) {
        printf("{\"args\":[%u,%u,%u,%lld],\"prefix\":",z.rows,z.width,z.count,(long long)a.offset);emit(0,prefix);
        printf(",\"suffix\":");emit(prefix,total);printf(",\"values_copy\":%u}\n",z.rows>1);return;
    }
    for(uint32_t f=1;f<=total;++f) {
        calls=0;fail_at=f;
        if(f<=prefix)assert(lie_cuda_nucleus_shares_begin(&a,&e)==LIE_BACKEND_FAILED && calls==f);
        else {
            assert(lie_cuda_nucleus_shares_begin(&a,&e)==LIE_OK && calls==prefix);
            assert(lie_cuda_nucleus_shares_after_shard_retired(&a,&e)==LIE_BACKEND_FAILED && calls==f);
        }
    }
    fail_at=0;
}
static void refuse(lie_cuda_nucleus_shares_args a) {
    lie_error e={0};lie_cuda_nucleus_shares_sizes marker,z;memset(&marker,0xa5,sizeof(marker));z=marker;
    assert(lie_cuda_nucleus_shares_validate(&a,&z,&e)==LIE_INVALID && !memcmp(&marker,&z,sizeof(z)));
    calls=0;host_shard=INT64_C(0x12345678);
    assert(lie_cuda_nucleus_shares_begin(&a,&e)==LIE_INVALID && !calls && host_shard==INT64_C(0x12345678));
    assert(lie_cuda_nucleus_shares_after_shard_retired(&a,&e)==LIE_INVALID && !calls);
}
static void refusals(void) {
    lie_cuda_nucleus_shares_args a=args(35,127,1024,0),bad=a;
    bad.abi_version=2;refuse(bad);bad=a;--bad.struct_bytes;refuse(bad);bad=a;bad.count=0;refuse(bad);
    bad=a;bad.count=UINT32_MAX;refuse(bad);bad=a;bad.ordered.scalar_bytes=4;refuse(bad);
    bad=a;bad.ordered.selection.k=1;refuse(bad);bad=a;bad.ordered.selection.largest=0;refuse(bad);
    bad=a;bad.reduce_device.multiprocessors=47;refuse(bad);
    for(uint32_t i=0;i<14;++i) {
        bad=a;lie_cuda_span *spans[]={&bad.mass,&bad.ids,&bad.kept,&bad.padding,&bad.padded_values,&bad.padded_ids,&bad.padded_kept,
            &bad.sums,&bad.reduce_scratch,&bad.shard,&bad.host_shard,&bad.packet,&bad.host_packet,&bad.host_values};
        if(spans[i]->bytes) {
            --spans[i]->bytes;refuse(bad);bad=a;spans[i]->data=NULL;refuse(bad);
            bad=a;spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);refuse(bad);
            for(uint32_t j=0;j<14;++j)if(i!=j && spans[j]->bytes) {
                bad=a;spans[i]->data=spans[j]->data;refuse(bad);
            }
            bad=a;spans[i]->data=bad.ordered.selection.input.data;refuse(bad);
            bad=a;spans[i]->data=bad.ordered.selection.guard.data;refuse(bad);
        }
    }
    bad=a;bad.host_packet.data=bad.ordered.selection.scratch.data;refuse(bad);
    bad=args(1,1,1,0);bad.host_values=loan(25,8);refuse(bad);
    bad=args(2,127,127,0);bad.padding=loan(15,8);refuse(bad);
}
static void view_cases(int report) {
    const lie_sampling smp={.seed=3,.temperature=0.7,.top_p=0.95};lie_error e={0};
    for(uint32_t rows=1;rows<=3;++rows)for(uint32_t count=1;count<=7;++count) {
        lie_cuda_nucleus_shares_args a=args(rows,2,count,0);
        a.host_packet=(lie_cuda_span){packet,a.packet.bytes};if(rows>1)a.host_values=(lie_cuda_span){values,(uint64_t)rows*count*8};
        uint32_t columns=count*3+2;
        for(uint32_t i=0;i<128;++i)packet[i]=UINT64_C(0x7ff8000000001234)+(uint64_t)i;
        memset(values,0xa5,sizeof(values));lie_nucleus_args v;
        assert(lie_cuda_nucleus_shares_view_retired(&a,positions,&smp,0.1,&v,&e)==LIE_OK);
        assert(v.rows==rows && v.world==1 && v.count==count && v.value_row_stride==(rows>1?count:columns) &&
            v.integer_row_stride==columns && v.value_rank_stride==(uint64_t)rows*(rows>1?count:columns) &&
            v.integer_rank_stride==(uint64_t)rows*columns && v.positions==positions && v.sampling.seed==smp.seed && v.min_p==0.1);
        assert(v.values==(const double *)(rows>1?values:packet));
        assert(v.ids==(const int64_t *)packet+count && v.mass==(const int64_t *)packet+count*2 &&
            v.sums==(const int64_t *)packet+count*3 && v.widths==(const int64_t *)packet+count*3+1);
        for(uint32_t row=0;row<rows;++row)assert(!memcmp(v.values+(uint64_t)row*count,packet+(uint64_t)row*columns,(size_t)count*8));
        if(report) {
            printf("{\"rows\":%u,\"count\":%u,\"value_strides\":[%llu,%llu,1],\"integer_strides\":[%llu,%llu,1],\"integer_offsets\":[%u,%u,%u,%u],\"values_alias_packet\":%u,\"values_bits\":[",
                rows,count,(unsigned long long)v.value_rank_stride,(unsigned long long)v.value_row_stride,
                (unsigned long long)v.integer_rank_stride,(unsigned long long)v.integer_row_stride,
                count,count*2,count*3,count*3+1,rows==1);
            for(uint32_t i=0;i<rows*count;++i) {
                uint64_t word;memcpy(&word,v.values+i,8);printf("%s%llu",i?",":"",(unsigned long long)word);
            }
            puts("]}");
        }
        if(rows==1)assert(values[0]==UINT64_C(0xa5a5a5a5a5a5a5a5));
        lie_nucleus_args marker;memset(&marker,0xa5,sizeof(marker));v=marker;
        lie_sampling bad=smp;bad.top_k=1;memset(values,0x5a,sizeof(values));
        assert(lie_cuda_nucleus_shares_view_retired(&a,positions,&bad,0.1,&v,&e)==LIE_INVALID && !memcmp(&v,&marker,sizeof(v)));
        assert(values[0]==UINT64_C(0x5a5a5a5a5a5a5a5a));
        assert(lie_cuda_nucleus_shares_view_retired(&a,positions,&smp,NAN,&v,&e)==LIE_INVALID && !memcmp(&v,&marker,sizeof(v)));
        assert(lie_cuda_nucleus_shares_view_retired(&a,positions,&smp,0.1,(lie_nucleus_args *)packet,&e)==LIE_INVALID);
        if(rows>1)assert(lie_cuda_nucleus_shares_view_retired(&a,values,&smp,0.1,&v,&e)==LIE_INVALID);
    }
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--view-json")){view_cases(1);return 0;}
    int report=argc==2 && !strcmp(argv[1],"--flow-json");assert(argc==1 || report);
    const uint32_t rows[]={1,2,7,35},widths[]={1,2,127,1025,79591,248320};const int64_t offsets[]={0,17,-3};
    for(uint32_t r=0;r<4;++r)for(uint32_t w=0;w<6;++w) {
        const uint32_t counts[]={1,128,1024,widths[w],widths[w]+1};
        for(uint32_t c=0;c<5;++c)for(uint32_t o=0;o<3;++o)execute(args(rows[r],widths[w],counts[c],offsets[o]),report);
    }
    if(!report){refusals();view_cases(0);puts("Original one-rank shares order, padding, private loans, transfer frontiers and retired HOST view PASS (HOST ONLY)");}
    return 0;
}
