/* SPDX-License-Identifier: MIT */
/* TensorFold17c73e18 MultiDecoder._picks tensor layout, without payload reads. */
#include "lie/cuda_draft_packet.h"
#include <stdio.h>
static uint64_t aligned(uint64_t n) {return (n+15u)&~UINT64_C(15);}
lie_status lie_cuda_draft_packet_plan(uint32_t rows,uint32_t columns,uint32_t k,
    const lie_cuda_topk_device *topk,const lie_cuda_row_reduce_device *reduce,
    lie_cuda_draft_packet_layout *out,lie_error *e) {
    if(!out) {if(e)snprintf(e->message,sizeof(e->message),"Missing draft packet layout");return LIE_INVALID;}
    lie_cuda_draft_packet_layout z={.rows=rows,.columns=columns,.k=k};
    lie_status r=lie_cuda_topk_plan(rows,columns,k,1,topk,&z.topk,e);if(r!=LIE_OK)return r;
    r=lie_cuda_row_reduce_plan(rows,columns,reduce,&z.reduce,e);if(r!=LIE_OK)return r;
    uint64_t at=0;
#define FIELD(name,bytes) do {z.name=at;at=aligned(at+(bytes));} while(0)
    FIELD(bf16_offset,(uint64_t)rows*columns*2);
    FIELD(f32_offset,z.topk.input_bytes);
    FIELD(values_offset,z.topk.values_bytes);
    FIELD(indices_offset,z.topk.indices_bytes);
    FIELD(index_f32_offset,z.topk.values_bytes);
    FIELD(maximum_offset,z.reduce.max_bytes);
    FIELD(column_offset,z.reduce.index_bytes);
    FIELD(column_f32_offset,z.reduce.max_bytes);
    FIELD(lse_offset,z.reduce.lse_bytes);
    FIELD(topk_offset,z.topk.scratch_bytes);
    FIELD(reduce_offset,z.reduce.scratch_bytes);
    z.packet_bytes=(uint64_t)rows*((uint64_t)k*2+3)*4;
    z.readback_bytes=z.packet_bytes+4; /* separately declared LIE fault suffix */
    FIELD(packet_offset,z.readback_bytes);
#undef FIELD
    z.arena_bytes=at;*out=z;return LIE_OK;
}
lie_status lie_cuda_draft_initial_packet_plan(uint32_t columns,uint32_t k,uint32_t greedy,
    const lie_cuda_topk_device *topk,const lie_cuda_row_reduce_device *reduce,
    lie_cuda_draft_packet_layout *out,lie_error *e) {
    if(!out || greedy>1 || (greedy && k!=1)) {if(e)snprintf(e->message,sizeof(e->message),"Invalid initial draft packet layout");return LIE_INVALID;}
    lie_cuda_draft_packet_layout z;
    lie_status r=lie_cuda_draft_packet_plan(1,columns,k,topk,reduce,&z,e);if(r!=LIE_OK)return r;
    z.packet_bytes=(greedy?3u:2*(uint64_t)k+1)*4;
    z.readback_bytes=z.packet_bytes+4;z.arena_bytes=aligned(z.packet_offset+z.readback_bytes);
    *out=z;return LIE_OK;
}
