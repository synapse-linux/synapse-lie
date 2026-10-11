/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_status.h"
#include <assert.h>
#include <stdint.h>

static lie_cuda_span span(uintptr_t p,uint64_t n) { return (lie_cuda_span){(void *)p,n}; }
int main(void) {
    lie_error error={0};lie_cuda_qwen4exp_status_sizes sizes;
    lie_cuda_span sources[3]={span(0x1000,4),span(0x2000,8),span(0x1000,4)};
    lie_cuda_qwen4exp_status_args a={.abi_version=LIE_CUDA_QWEN4EXP_STATUS_ABI,
        .struct_bytes=sizeof(a),.source_count=3,.stream=(void *)(uintptr_t)0x4000,
        .sources=sources,.result=span(0x3000,4)};
    assert(lie_cuda_qwen4exp_status_plan(&a,&sizes,&error)==LIE_OK);
    assert(sizes.source_count==3&&sizes.result_bytes==4);
    assert(lie_cuda_qwen4exp_status_validate(&a,&sizes,&error)==LIE_OK);
    a.result=span(0x1000,4);
    assert(lie_cuda_qwen4exp_status_validate(&a,&sizes,&error)==LIE_INVALID);
    a.result=span(0x3000,4);sources[1]=span(0x2002,4);
    assert(lie_cuda_qwen4exp_status_validate(&a,&sizes,&error)==LIE_INVALID);
    sources[1]=span(0x2000,4);a.source_count=LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT+1;
    assert(lie_cuda_qwen4exp_status_plan(&a,&sizes,&error)==LIE_INVALID);
    return 0;
}
