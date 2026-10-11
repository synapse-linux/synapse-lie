/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_graph_contract.h"
#include <assert.h>
#include <stdint.h>

int main(void) {
    lie_error error={0};uint32_t limit=0,slots=0,slot=0,bucket=0;
    assert(lie_cuda_qwen4exp_graph_cache_plan(10000u,16u,&limit,&slots,
        &error)==LIE_OK);
    assert(limit==10016u&&slots==3u);
    assert(lie_cuda_qwen4exp_graph_cache_slot(limit,256u,&slot,&error)==LIE_OK);
    assert(slot==0u);
    assert(lie_cuda_qwen4exp_graph_cache_slot(limit,8192u,&slot,&error)==LIE_OK);
    assert(slot==1u);
    assert(lie_cuda_qwen4exp_graph_cache_slot(limit,10016u,&slot,&error)==LIE_OK);
    assert(slot==2u);
    assert(lie_cuda_qwen4exp_graph_context_bucket(256u,256u,&bucket,
        &error)==LIE_OK&&bucket==256u);
    assert(lie_cuda_qwen4exp_graph_context_bucket(8192u,8192u,&bucket,
        &error)==LIE_OK&&bucket==8192u);
    assert(lie_cuda_qwen4exp_graph_context_bucket(10016u,9000u,&bucket,
        &error)==LIE_OK&&bucket==10016u);
    assert(lie_cuda_qwen4exp_graph_context_bucket(10016u,8192u,&bucket,
        &error)==LIE_OK&&bucket==8192u);
    assert(lie_cuda_qwen4exp_graph_cache_plan(262144u,16u,&limit,&slots,
        &error)==LIE_OK);
    assert(limit==262160u&&slots==34u);
    assert(lie_cuda_qwen4exp_graph_cache_slot(limit,262144u,&slot,&error)==LIE_OK);
    assert(slot==32u);
    assert(lie_cuda_qwen4exp_graph_context_bucket(262144u,9000u,&bucket,
        &error)==LIE_OK&&bucket==16384u);
    assert(lie_cuda_qwen4exp_graph_context_bucket(8192u,8193u,&bucket,
        &error)==LIE_INVALID);
    return 0;
}
