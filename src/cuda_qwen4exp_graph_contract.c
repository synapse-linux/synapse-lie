/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_graph_contract.h"
#include <stdint.h>
#include <stdio.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
lie_status lie_cuda_qwen4exp_graph_cache_plan(uint32_t logical_capacity,
    uint32_t reserve_positions,uint32_t *physical_limit,uint32_t *cache_slots,
    lie_error *e) {
    if(!logical_capacity||reserve_positions>16u||!physical_limit||!cache_slots)
        return invalid(e,"Invalid Qwen4Exp decode graph cache geometry");
    const uint64_t limit=(uint64_t)logical_capacity+reserve_positions;
    if(limit>UINT32_MAX)
        return invalid(e,"Qwen4Exp decode graph cache limit overflows");
    const uint32_t slots=limit<=256u?1u:1u+(uint32_t)((limit+8191u)/8192u);
    *physical_limit=(uint32_t)limit;*cache_slots=slots;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_graph_cache_slot(uint32_t limit,
    uint32_t capacity,uint32_t *slot,lie_error *e) {
    if(!limit||!capacity||capacity>limit||!slot)
        return invalid(e,"Invalid Qwen4Exp decode graph cache capacity");
    const uint32_t initial=limit<256u?limit:256u;
    *slot=capacity==initial?0u:1u+(capacity-1u)/8192u;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_graph_context_bucket(uint32_t capacity,
    uint32_t end,uint32_t *out,lie_error *e) {
    if(!capacity||!end||end>capacity||!out)
        return invalid(e,"Invalid Qwen4Exp decode graph context extent");
    uint64_t bucket=8192u;
    while(bucket<end&&bucket<capacity)bucket*=2u;
    if(bucket>capacity)bucket=capacity;
    *out=(uint32_t)bucket;return LIE_OK;
}
