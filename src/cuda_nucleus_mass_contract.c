/* SPDX-License-Identifier: MIT */
#include "cuda_nucleus_mass_internal.h"
#include <math.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static int same(lie_cuda_span a,lie_cuda_span b) {return a.data==b.data && a.bytes==b.bytes;}
void lie_cuda_nucleus_mass_pointwise_args(const lie_cuda_nucleus_mass_args *a,double denominator,
    lie_cuda_pointwise_args p[8]) {
    const uint32_t op[]={LIE_POINT_BF16_F32,LIE_POINT_F32_F64,LIE_POINT_DIV_F64_SCALAR,
        LIE_POINT_SUB_F64_ROW,LIE_POINT_EXP_F64,LIE_POINT_MUL_F64_SCALAR,LIE_POINT_FLOOR_F64,LIE_POINT_F64_I64};
    const lie_cuda_span inputs[]={a->logits,a->cast_f32,a->lane_a,a->scaled,a->lane_a,a->lane_b,a->lane_a,a->lane_b};
    const lie_cuda_span outputs[]={a->cast_f32,a->lane_a,a->scaled,a->lane_a,a->lane_b,a->lane_a,a->lane_b,a->mass};
    for(uint32_t i=0;i<8;++i)p[i]=(lie_cuda_pointwise_args){.abi_version=1,.struct_bytes=sizeof(p[i]),
        .op=op[i],.rows=a->rows,.columns=a->columns,.stream=a->stream,.input=inputs[i],.output=outputs[i],
        .guard=a->guard,.scalar=i==2?denominator:(i==5?0x1p40:0.0),.other=i==3?a->top:(lie_cuda_span){0}};
}
void lie_cuda_nucleus_mass_reduce_args(const lie_cuda_nucleus_mass_args *a,const lie_cuda_nucleus_mass_sizes *z,
    lie_cuda_reduce_args r[2]) {
    r[0]=(lie_cuda_reduce_args){.abi_version=1,.struct_bytes=sizeof(r[0]),.op=LIE_CUDA_REDUCE_MAX_F64,
        .rows=a->rows,.columns=a->columns,.device=a->device,.stream=a->stream,.input=a->scaled,
        .values=a->row_top,.indices=a->indices,.guard=a->guard,
        .scratch=z->row_max.scratch_bytes?a->scratch:(lie_cuda_span){0}};
    /* Original _stacked(one_rank,row_top) only adds a view, then max(dim=0).
     * The singleton reduced axis coalesces to the same contiguous output-axis
     * metadata as [rows,1] max(dim=1). Do not elide this original reduction. */
    r[1]=(lie_cuda_reduce_args){.abi_version=1,.struct_bytes=sizeof(r[1]),.op=LIE_CUDA_REDUCE_MAX_F64,
        .rows=a->rows,.columns=1,.device=a->device,.stream=a->stream,.input=a->row_top,
        .values=a->top,.indices=a->indices,.guard=a->guard,
        .scratch=z->world_max.scratch_bytes?a->scratch:(lie_cuda_span){0}};
}
lie_status lie_cuda_nucleus_mass_validate(const lie_cuda_nucleus_mass_args *a,lie_cuda_nucleus_mass_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
        !a->stream || !isfinite(a->temperature) || a->temperature<=0.0)
        return fail(e,"Invalid original nucleus mass ABI, stream or temperature");
    lie_cuda_nucleus_mass_sizes z={0};z.denominator=a->temperature<1e-6?1e-6:a->temperature;
    lie_status status=lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MAX_F64,a->rows,a->columns,&a->device,&z.row_max,e);
    if(status!=LIE_OK)return status;
    status=lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MAX_F64,a->rows,1,&a->device,&z.world_max,e);
    if(status!=LIE_OK)return status;
    z.scratch_bytes=z.row_max.scratch_bytes>z.world_max.scratch_bytes?z.row_max.scratch_bytes:z.world_max.scratch_bytes;
    if(!z.scratch_bytes && (a->scratch.data || a->scratch.bytes))return fail(e,"Unused original nucleus scratch must be empty");
    lie_cuda_pointwise_args points[8];lie_cuda_reduce_args reductions[2];
    lie_cuda_nucleus_mass_pointwise_args(a,z.denominator,points);
    lie_cuda_nucleus_mass_reduce_args(a,&z,reductions);
    for(uint32_t i=0;i<8;++i) {
        status=lie_cuda_pointwise_validate(&points[i],&z.pointwise[i],e);if(status!=LIE_OK)return status;
    }
    status=lie_cuda_reduce_validate(&reductions[0],&z.row_max,e);if(status!=LIE_OK)return status;
    status=lie_cuda_reduce_validate(&reductions[1],&z.world_max,e);if(status!=LIE_OK)return status;
    lie_cuda_span spans[]={a->logits,a->cast_f32,a->lane_a,a->lane_b,a->scaled,a->row_top,a->top,a->indices,a->mass,a->scratch,a->guard};
    uint64_t bytes[]={z.pointwise[0].input_bytes,z.pointwise[0].output_bytes,z.pointwise[1].output_bytes,z.pointwise[4].output_bytes,
        z.pointwise[2].output_bytes,z.row_max.values_bytes,z.world_max.values_bytes,z.row_max.indices_bytes,
        z.pointwise[7].output_bytes,z.scratch_bytes,4};
    for(uint32_t i=0;i<11;++i)for(uint32_t j=i+1;j<11;++j)if(bytes[i] && bytes[j]) {
        if(((i==1 && j==3)||(i==2 && j==8)) && same(spans[i],spans[j]))continue;
        uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping original nucleus lifetime loans");
    }
    *out=z;return LIE_OK;
}
