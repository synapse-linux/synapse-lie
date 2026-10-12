/* SPDX-License-Identifier: MIT */
/* CPU-only native projection geometry, borrowed-scratch and dispatch fixture. */
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_qwen_bf16_mm.h"
#include "lie/cuda_q8_0_mm.h"
#include <assert.h>
#include <stdint.h>

static uint32_t native_calls, bf16_calls, q8_calls, expected_split;
static lie_cuda_span expected_partials;

lie_status lie_cuda_qwen4exp_scalar_mm_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a, lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes z;
    lie_status s = lie_cuda_qwen4exp_scalar_mm_validate(a, &z, e);
    assert(s == LIE_OK && z.split_k == expected_split);
    assert(a->partials.data == expected_partials.data &&
           a->partials.bytes == expected_partials.bytes);
    ++native_calls;
    return s;
}
lie_status lie_cuda_qwen_bf16_mm_enqueue(
    const lie_cuda_qwen_bf16_mm_args *a, lie_error *e) {
    lie_cuda_qwen_bf16_mm_sizes z;
    lie_status s = lie_cuda_qwen_bf16_mm_validate(a, &z, e);
    assert(s == LIE_OK && z.split_k == expected_split);
    assert(a->partials.data == expected_partials.data &&
           a->partials.bytes == expected_partials.bytes);
    ++bf16_calls;
    return s;
}
lie_status lie_cuda_q8_0_mm_enqueue(const lie_cuda_q8_0_mm_args *a, lie_error *e) {
    lie_cuda_q8_0_mm_sizes z;
    assert(a->mode == LIE_CUDA_QMM_DECODE);
    assert(a->m == 1u && a->n == 512u && a->k == 2560u);
    assert(a->stream == (void *)(uintptr_t)1u);
    assert(lie_cuda_q8_0_mm_validate(a, &z, e) == LIE_OK);
    ++q8_calls;
    return LIE_OK;
}
lie_status lie_cuda_q8_0_mm_guarded_enqueue(
    const lie_cuda_q8_0_mm_args *a, lie_cuda_span guard, lie_error *e) {
    (void)a; (void)guard; (void)e; assert(0); return LIE_INVALID;
}

static lie_cuda_span span(uintptr_t address, uint64_t bytes) {
    return (lie_cuda_span){(void *)address, bytes};
}

int main(void) {
    lie_error e = {0};
    lie_cuda_qwen4exp_scalar_mm_args a = {
        .abi_version = LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI, .struct_bytes = sizeof(a),
        .m = 1u, .n = 512u, .k = 2560u, .input_stride = 2560u,
        .weight_type = LIE_GGUF_F32, .output_f32 = 1u,
        .stream = (void *)(uintptr_t)1u,
        .x = {0}, .weights = {0}, .output = {0}
    };
    lie_cuda_qwen4exp_scalar_mm_sizes z;
    uint64_t bytes = 0u;
    uint32_t split = 0u;
    assert(lie_cuda_qwen4exp_scalar_mm_partial_bytes(a.m, a.n, a.k,
        &bytes, &split, &e) == LIE_OK);
    assert(split == 8u && bytes == 16384u);
    assert(lie_cuda_qwen4exp_scalar_mm_plan(&a, &z, &e) == LIE_OK);
    assert(z.block_m == 16u && z.block_n == 64u && z.grid_n == 8u && z.split_k == 1u);
    a.x = span(0x10000000u, z.input_bytes);
    a.weights = span(0x20000000u, z.weight_bytes);
    a.output = span(0x30000000u, z.output_bytes);
    a.partials = span(0x40000000u, bytes);
    assert(lie_cuda_qwen4exp_scalar_mm_validate(&a, &z, &e) == LIE_OK);
    assert(z.split_k == split && z.partial_bytes == bytes);
    --a.partials.bytes;
    assert(lie_cuda_qwen4exp_scalar_mm_validate(&a, &z, &e) == LIE_INVALID);
    a.partials.bytes = bytes; a.partials.data = a.x.data;
    assert(lie_cuda_qwen4exp_scalar_mm_validate(&a, &z, &e) == LIE_INVALID);
    a.partials.data = NULL;
    assert(lie_cuda_qwen4exp_scalar_mm_plan(&a, &z, &e) == LIE_INVALID);
    a.partials = span(0x40000000u, bytes);

    lie_cuda_qwen4exp_tensor_view w = {
        .encoded = a.weights, .type = LIE_GGUF_F32,
        .rank = 2u, .dimensions = {a.k, a.n}
    };
    expected_split = split; expected_partials = a.partials;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials(&w, a.m,
        a.input_stride, a.x, a.output, a.output_f32, a.stream, a.partials, &e) == LIE_OK);
    assert(native_calls == 1u);
    w.type = LIE_GGUF_F16; w.encoded.bytes /= 2u;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials(&w, a.m,
        a.input_stride, a.x, a.output, a.output_f32, a.stream, a.partials, &e) == LIE_OK);
    assert(native_calls == 2u);

    /* BF16 now borrows the same caller-owned loan instead of forcing split=1. */
    w.type = LIE_GGUF_BF16;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials(&w, a.m,
        a.input_stride, a.x, a.output, a.output_f32, a.stream, a.partials, &e) == LIE_OK);
    assert(bf16_calls == 1u);
    expected_split = 1u; expected_partials = (lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_dense_mm_enqueue(&w, a.m, a.input_stride,
        a.x, a.output, a.output_f32, a.stream, &e) == LIE_OK);
    assert(bf16_calls == 2u);
    /* A loan reused from another projection is omitted when no split is used. */
    w.dimensions[1] = 10240u;
    w.encoded.bytes = (uint64_t)10240u * a.k * 2u;
    a.output.bytes = 10240u * 4u;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials(&w, a.m,
        a.input_stride, a.x, a.output, a.output_f32, a.stream, a.partials, &e) == LIE_OK);
    assert(bf16_calls == 3u);

    /* Original Q8_0 must reach its CUDA operator, not a host fallback. */
    w.type = LIE_GGUF_Q8_0;
    w.dimensions[0] = 2560u; w.dimensions[1] = 512u;
    w.encoded = span(0x50000000u, 512u * (2560u / 32u) * 34u);
    a.m = 1u; a.n = 512u; a.k = 2560u; a.input_stride = 2560u;
    a.output_f32 = 1u; a.x = span(0x10000000u, 2560u * sizeof(uint16_t));
    a.output = span(0x30000000u, 512u * sizeof(float));
    assert(lie_cuda_qwen4exp_dense_mm_enqueue(&w, a.m, a.input_stride,
        a.x, a.output, a.output_f32, a.stream, &e) == LIE_OK);
    assert(q8_calls == 1u);

    /* Unsupported storage types are rejected instead of selecting CPU math. */
    w.type = (lie_gguf_tensor_type)31;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue(&w, a.m, a.input_stride,
        a.x, a.output, a.output_f32, a.stream, &e) == LIE_UNSUPPORTED);

    a.partials = (lie_cuda_span){0}; a.m = 129u; a.n = 67u; a.k = 256u;
    a.input_stride = 256u;
    assert(lie_cuda_qwen4exp_scalar_mm_plan(&a, &z, &e) == LIE_OK);
    assert(z.block_m == 128u && z.grid_m == 2u && z.grid_n == 2u);
    a.n=333u;
    assert(lie_cuda_qwen4exp_scalar_mm_plan(&a,&z,&e)==LIE_OK);
    assert(z.block_n==128u&&z.grid_n==3u&&z.split_k==1u);
    assert(lie_cuda_qwen4exp_scalar_mm_partial_bytes(a.m,a.n,a.k,&bytes,&split,&e)==LIE_OK);
    assert(split==4u);
    a.partials=span(0x40000000u,bytes);
    assert(lie_cuda_qwen4exp_scalar_mm_plan(&a,&z,&e)==LIE_OK);
    assert(z.block_n==128u&&z.grid_n==3u&&z.split_k==4u&&z.partial_bytes==bytes);
    a.partials=(lie_cuda_span){0};
    a.n = 32u;
    assert(lie_cuda_qwen4exp_scalar_mm_plan(&a, &z, &e) == LIE_OK);
    assert(z.block_m == 4u && z.block_n == 4u && z.split_k == 1u);
    a.n = 67u; a.k = 70u; a.input_stride = 71u;
    assert(lie_cuda_qwen4exp_scalar_mm_plan(&a, &z, &e) == LIE_OK);
    assert(z.block_n == 4u && z.partial_bytes == 0u);
    a.abi_version = 1u;
    assert(lie_cuda_qwen4exp_scalar_mm_plan(&a, &z, &e) == LIE_INVALID);
    assert(lie_cuda_qwen4exp_scalar_mm_partial_bytes(0u, 512u, 2560u,
        &bytes, &split, &e) == LIE_INVALID);
    return 0;
}
