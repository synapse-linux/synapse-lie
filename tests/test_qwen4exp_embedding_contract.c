/* SPDX-License-Identifier: MIT */
/* CPU-only span/encoding contract fixture; performs no lookup or inference. */
#include "lie/cuda_qwen4exp_embedding.h"
#include <assert.h>
#include <stdint.h>

static lie_cuda_qwen4exp_embedding_args args(uint32_t type) {
    lie_cuda_qwen4exp_embedding_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI,
        .struct_bytes=sizeof(a),.rows=3,.vocabulary=16,.hidden=2560,.copies=4,
        .stream=(void *)(uintptr_t)0x1000,
        .table={.encoded={(void *)(uintptr_t)0x2000,UINT64_C(16)*2720},
            .type=type,.rank=2,.dimensions={2560,16}},
        .ids={(void *)(uintptr_t)0x100000,12},
        .output={(void *)(uintptr_t)0x110000,UINT64_C(3)*4*2560*2},
        .status={(void *)(uintptr_t)0x200000,4}};
    return a;
}

int main(void) {
    lie_error error={0};lie_cuda_qwen4exp_embedding_sizes sizes;
    lie_cuda_qwen4exp_embedding_args a=args(LIE_GGUF_Q8_0);
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.row_bytes==2720&&sizes.table_bytes==UINT64_C(16)*2720);
    assert(sizes.ids_bytes==12&&sizes.output_bytes==UINT64_C(3)*4*2560*2);

    a=args(LIE_GGUF_BF16);a.table.encoded.bytes=UINT64_C(16)*2560*2;
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.row_bytes==5120);
    a.table.type=LIE_GGUF_F16;
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_OK);
    a.table.type=LIE_GGUF_F32;a.table.encoded.bytes=UINT64_C(16)*2560*4;
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_OK);

    a=args(LIE_GGUF_Q2_K);
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_INVALID);
    a=args(LIE_GGUF_Q8_0);a.table.encoded.bytes--;
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_INVALID);
    a=args(LIE_GGUF_Q8_0);a.output.data=a.ids.data;
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_INVALID);
    a=args(LIE_GGUF_Q8_0);a.upstream_status=(lie_cuda_span){(void *)(uintptr_t)0x210000,4};
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_OK);
    a.upstream_status.data=a.status.data;
    assert(lie_cuda_qwen4exp_embedding_validate(&a,&sizes,&error)==LIE_INVALID);
    return 0;
}
