/* SPDX-License-Identifier: MIT */
/* CPU-only native projection geometry, borrowed-scratch and dispatch fixture. */
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_qwen_bf16_mm.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_modelopt_prefill8w.h"
#include "lie/cuda_ds4_q4_decode.h"
#include "lie/cuda_ds4_dense_prefill.h"
#include <assert.h>
#include <stdint.h>

static uint32_t q4_calls;
static uint32_t native_calls, n4_split8_calls, bf16_calls, q8_calls, q8_k64_calls,
    q8_k64_guarded_calls, expected_split;
static lie_cuda_span expected_partials;
static uint32_t fp8_prefill_order;
static uint32_t fp8_weight_stage_calls;
#ifdef LIE_SPARK_HC_N4_COHORT_DECODE
static uint32_t hc_cohort_calls;

lie_status lie_cuda_qwen4exp_scalar_mm_n4_rowcta_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a, lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    assert(a->m >= 2u && a->m <= 8u && a->n == 4u && a->k == 10240u);
    assert(a->weight_type == LIE_GGUF_F16 && a->output_f32 == 1u);
    ++hc_cohort_calls;
    return lie_cuda_qwen4exp_scalar_mm_validate(a, &sizes, e);
}
#endif
#ifdef LIE_SPARK_HC_INJECT_INPUT_REUSE
static uint32_t hc_input_reuse_calls;

lie_status lie_cuda_qwen4exp_scalar_mm_n4_input_reuse_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    assert(a->m==2048u&&a->n==4u&&a->k==10240u);
    assert(a->weight_type==LIE_GGUF_F16&&a->output_f32==1u);
    ++hc_input_reuse_calls;
    return lie_cuda_qwen4exp_scalar_mm_validate(a,&sizes,e);
}
#endif

lie_status lie_cuda_qwen4exp_weights_fp8_prefill_projection_view(
    const lie_cuda_qwen4exp_tensor_view *view,
    void *stream,lie_cuda_qwen4exp_fp8_prefill_view *out,lie_error *e) {
    (void)e;
    lie_cuda_qwen4exp_weights *owner=view->owner;
    const lie_qwen4exp_tensor *tensor=view->source;
    if(view->dimensions[1]!=512u||view->encoded.bytes!=tensor->info->data_bytes)
        return LIE_UNSUPPORTED;
    assert(owner==(lie_cuda_qwen4exp_weights *)(uintptr_t)0xabcdef00u);
    assert(tensor&&tensor->info&&tensor->info->type==LIE_GGUF_Q8_0);
    assert(stream==(void *)(uintptr_t)1u&&out);
    ++fp8_weight_stage_calls;
    *out=(lie_cuda_qwen4exp_fp8_prefill_view){
        .fp8_weights={(void *)(uintptr_t)0x80000000u,512u*2560u},
        .group_scales={(void *)(uintptr_t)0x90000000u,512u*40u*2u},
        .n=512u,.npad=512u,.k=2560u};
    return LIE_OK;
}

lie_status lie_cuda_modelopt_quantize8_enqueue(
    const lie_cuda_modelopt_quantize8_args *a,lie_error *e) {
    lie_cuda_modelopt_quantize8_sizes z;
    assert(fp8_prefill_order==0u);
    lie_status s=lie_cuda_modelopt_quantize8_validate(a,&z,e);
    if(s==LIE_OK)fp8_prefill_order=1u;
    return s;
}
lie_status lie_cuda_modelopt_prefill8w_enqueue(
    const lie_cuda_modelopt_prefill8w_args *a,lie_error *e) {
    lie_cuda_modelopt_prefill8w_sizes z;
    assert(fp8_prefill_order==1u);
    lie_status s=lie_cuda_modelopt_prefill8w_validate(a,&z,e);
    if(s==LIE_OK)fp8_prefill_order=2u;
    return s;
}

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
lie_status lie_cuda_qwen4exp_scalar_mm_ds4_prefill_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_scalar_mm_enqueue(a,e);
}
lie_status lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    assert(a->m<=8u&&a->n>4u);
    return lie_cuda_qwen4exp_scalar_mm_enqueue(a,e);
}
lie_status lie_cuda_qwen4exp_scalar_mm_n4_split8_decode_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes z;
    lie_status s=lie_cuda_qwen4exp_scalar_mm_validate(a,&z,e);
    assert(s==LIE_OK&&a->m==1u&&a->n==4u&&a->k==10240u&&
           a->weight_type==LIE_GGUF_F16&&a->output_f32&&z.split_k==1u);
    ++n4_split8_calls;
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
    assert(a->m==1u&&((a->n==512u&&a->k==2560u)||(a->n==2560u&&a->k==6144u)));
    assert(a->stream == (void *)(uintptr_t)1u);
    assert(lie_cuda_q8_0_mm_validate(a, &z, e) == LIE_OK);
    ++q8_calls;
    return LIE_OK;
}
lie_status lie_cuda_q8_0_mm_guarded_enqueue(
    const lie_cuda_q8_0_mm_args *a, lie_cuda_span guard, lie_error *e) {
    (void)a; (void)guard; (void)e; assert(0); return LIE_INVALID;
}
lie_status lie_cuda_q8_0_mm_k64_decode_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_error *e) {
    lie_cuda_q8_0_mm_sizes z;
    assert(a->mode==LIE_CUDA_QMM_DECODE&&a->m==1u&&a->n==512u&&a->k==2560u);
    assert(lie_cuda_q8_0_mm_validate(a,&z,e)==LIE_OK);
    ++q8_k64_calls;return LIE_OK;
}
lie_status lie_cuda_q8_0_mm_k64_decode_guarded_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_q8_0_mm_sizes z;
    assert(a->mode==LIE_CUDA_QMM_DECODE&&guard.data&&guard.bytes==4u);
    assert(lie_cuda_q8_0_mm_guard_validate(a,guard,&z,e)==LIE_OK);
    ++q8_k64_guarded_calls;return LIE_OK;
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

    /* Single-row HC decode retains split8. */
    w.type=LIE_GGUF_F16;w.dimensions[0]=10240u;w.dimensions[1]=4u;
    w.encoded=span(0x50000000u,4u*10240u*2u);
    a.m=1u;a.n=4u;a.k=10240u;a.input_stride=10240u;
    a.x=span(0x10000000u,10240u*2u);
    a.output=span(0x30000000u,4u*4u);
    a.partials=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,a.m,
        a.input_stride,a.x,a.output,1u,a.stream,a.partials,
        LIE_CUDA_QMM_DECODE,&e)==LIE_OK);
    assert(n4_split8_calls==1u&&native_calls==2u);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,a.m,
        a.input_stride,a.x,a.output,1u,a.stream,a.partials,
        LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(n4_split8_calls==1u&&native_calls==3u);

#ifdef LIE_SPARK_HC_N4_COHORT_DECODE
    lie_qwen4exp_dispatch_profile hc_profile = {0};
    w.profile = &hc_profile;
    for (uint32_t m = 2u; m <= 8u; ++m) {
        const uint32_t stride = 10240u + (m & 1u);
        lie_cuda_span x = span(0x10000000u, m * stride * 2u);
        lie_cuda_span out = span(0x30000000u, m * 4u * 4u);
        assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w, m,
            stride, x, out, 1u, a.stream, a.partials, LIE_CUDA_QMM_DECODE, &e) == LIE_OK);
        const lie_qwen4exp_dispatch_bin *selected = &hc_profile.bins[hc_profile.count - 1u];
        assert(selected->key[5] == LIE_Q4_PATH_F16_HC_COHORT_DECODE);
    }
    assert(hc_cohort_calls == 7u && hc_profile.count == 7u);
    assert(n4_split8_calls == 1u && native_calls == 3u);
    lie_cuda_span x = span(0x10000000u, 8u * 10240u * 2u);
    lie_cuda_span out = span(0x30000000u, 8u * 4u * 4u);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w, 8u,
        10240u, x, out, 1u, a.stream, a.partials, LIE_CUDA_QMM_PREFILL, &e) == LIE_OK);
    assert(hc_cohort_calls == 7u && native_calls == 4u);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w, 8u,
        10240u, x, out, 0u, a.stream, a.partials, LIE_CUDA_QMM_DECODE, &e) == LIE_OK);
    assert(hc_cohort_calls == 7u && native_calls == 5u);
#endif

    lie_qwen4exp_dispatch_profile ds4_profile={0};w.profile=&ds4_profile;
    /* Original Q8_0 must reach its CUDA operator, not a host fallback. */
    w.type = LIE_GGUF_Q8_0;
    w.dimensions[0] = 2560u; w.dimensions[1] = 512u;
    w.encoded = span(0x50000000u, 512u * (2560u / 32u) * 34u);
    a.m = 1u; a.n = 512u; a.k = 2560u; a.input_stride = 2560u;
    a.output_f32 = 1u; a.x = span(0x10000000u, 2560u * sizeof(uint16_t));
    a.output = span(0x30000000u, 512u * sizeof(float));
    assert(lie_cuda_qwen4exp_dense_mm_enqueue(&w, a.m, a.input_stride,
        a.x, a.output, a.output_f32, a.stream, &e) == LIE_OK);
#ifdef LIE_Q8_K64_DECODE
    assert(q8_calls==0u&&q8_k64_calls==1u);
#else
    assert(q8_calls == 1u);
    assert(ds4_profile.count==1u&&ds4_profile.bins[0].key[5]==LIE_Q4_PATH_Q8_K64);
#endif
    assert(lie_cuda_qwen4exp_dense_mm_k64_decode_enqueue_with_partials(&w,
        a.m,a.input_stride,a.x,a.output,a.output_f32,a.stream,(lie_cuda_span){0},
        &e)==LIE_OK);
#ifdef LIE_Q8_K64_DECODE
    assert(q8_k64_calls==2u&&q8_calls==0u);
#else
    assert(q8_k64_calls==1u&&q8_calls==1u);
#endif
    assert(lie_cuda_qwen4exp_dense_mm_k64_decode_guarded_enqueue_with_partials(&w,
        a.m,a.input_stride,a.x,a.output,a.output_f32,a.stream,span(0x60000000u,4u),
        (lie_cuda_span){0},&e)==LIE_OK);
    assert(q8_k64_guarded_calls==1u);

#ifndef LIE_Q8_K64_DECODE
    /* Actual selected DS4 shape must be reported even with a packed loan. */
    w.dimensions[0]=6144u;w.dimensions[1]=2560u;
    w.encoded=span(0x50000000u,2560u*(6144u/32u)*34u);
    w.packed_q8_codes=span(0x60000000u,2560u*6144u);
    w.packed_q8_scales=span(0x70000000u,2560u*(6144u/32u)*2u);
    a.x=span(0x10000000u,6144u*2u);a.output=span(0x30000000u,2560u*4u);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue(&w,1u,6144u,a.x,a.output,1u,a.stream,&e)==LIE_OK);
    const lie_qwen4exp_dispatch_bin *last=&ds4_profile.bins[ds4_profile.count-1u];
#ifdef LIE_DS4_PACKED_Q8_CANDIDATE
    assert(last->key[5]==LIE_Q4_PATH_Q8_DS4_PACKED);
#else
    assert(last->key[5]==LIE_Q4_PATH_Q8_DS4);
#endif
    assert(last->key[7]==1u&&last->key[8]==1u);
    w.packed_q8_codes=w.packed_q8_scales=(lie_cuda_span){0};
#endif

    /* The adapted W8A8 path validates original Q8_0 dimensions and reuses
     * caller-owned FP8 weights, quantizing the chunk before its FP8 MMA. */
    a.m=129u;a.input_stride=2560u;a.output_f32=0u;
    a.x=span(0x10000000u,(uint64_t)a.m*a.input_stride*2u);
    const lie_cuda_span x8=span(0x20000000u,(uint64_t)a.m*2560u);
    const lie_cuda_span row_scale=span(0x30000000u,(uint64_t)a.m*4u);
    const lie_cuda_span fp8_weights=span(0x40000000u,512u*2560u);
    const lie_cuda_span fp8_groups=span(0x60000000u,512u*40u*2u);
    a.output=span(0x70000000u,(uint64_t)a.m*512u*2u);
    w.dimensions[0]=2560u;w.dimensions[1]=512u;
    w.encoded=span(0x50000000u,(uint64_t)512u*(2560u/32u)*34u);
    assert(lie_cuda_qwen4exp_dense_q8_fp8_prefill_validate(&w,a.m,
        a.input_stride,512u,1u,a.x,x8,row_scale,fp8_weights,fp8_groups,
        a.output,a.output_f32,a.stream,&e)==LIE_OK);
    assert(lie_cuda_qwen4exp_dense_q8_fp8_prefill_enqueue(&w,a.m,
        a.input_stride,512u,1u,a.x,x8,row_scale,fp8_weights,fp8_groups,
        a.output,a.output_f32,a.stream,&e)==LIE_OK);
    assert(fp8_prefill_order==2u);

    /* An explicitly budgeted owner view selects the adapted TensorFold
     * algorithm only for Q8 prefill. The original decoder Q8 dispatch above
     * remains unchanged, and the projection workspace supplies x8 plus F32
     * row-scale staging without a runtime allocation. */
    lie_gguf_tensor_info info={.type=LIE_GGUF_Q8_0,.rank=2u,
        .data_bytes=w.encoded.bytes,.dimensions={2560u,512u}};
    lie_qwen4exp_tensor source={.index=0u,.info=&info};
    w.owner=(lie_cuda_qwen4exp_weights *)(uintptr_t)0xabcdef00u;
    lie_qwen4exp_dispatch_profile profile={0};w.profile=&profile;
    w.source=&source;w.fp8_prefill_budget_bytes=1u;
    a.partials=span(0xa0000000u,(uint64_t)a.m*a.k+(uint64_t)a.m*4u);
    fp8_prefill_order=0u;
    const uint32_t q8_calls_before_fp8=q8_calls;
    assert(lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(&w,a.m,
        a.input_stride,a.x,a.output,a.output_f32,a.stream,a.partials,
        LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(!profile.count&&!fp8_weight_stage_calls);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,a.m,
        a.input_stride,a.x,a.output,a.output_f32,a.stream,a.partials,
        LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(fp8_weight_stage_calls==1u&&fp8_prefill_order==2u&&
        q8_calls==q8_calls_before_fp8);
    assert(profile.count==1u&&profile.bins[0].direct==1u&&
        !profile.bins[0].captured&&profile.bins[0].key[0]==LIE_CUDA_QMM_PREFILL&&
        profile.bins[0].key[5]==LIE_Q4_PATH_FP8&&
        profile.bins[0].key[6]==LIE_Q4_FP8_SELECTED);
    profile.capturing=1u;fp8_prefill_order=0u;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,a.m,
        a.input_stride,a.x,a.output,a.output_f32,a.stream,a.partials,
        LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(profile.count==1u&&profile.bins[0].direct==1u&&profile.bins[0].captured==1u);
    profile.capturing=0u;

    /* Unsupported storage types are rejected instead of selecting CPU math. */
    w.type = (lie_gguf_tensor_type)31;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue(&w, a.m, a.input_stride,
        a.x, a.output, a.output_f32, a.stream, &e) == LIE_UNSUPPORTED);
    assert(lie_cuda_qwen4exp_dense_mm_k64_decode_enqueue_with_partials(&w,
        a.m,a.input_stride,a.x,a.output,a.output_f32,a.stream,(lie_cuda_span){0},
        &e)==LIE_UNSUPPORTED);
    assert(profile.count==1u&&profile.bins[0].direct==1u);
    /* Bounded diagnostics keep known keys after capacity and saturate rather
     * than wrapping; dropped shapes are visible to consumers. */
    uint32_t key[10]={0};memset(&profile,0,sizeof(profile));
    for(uint32_t i=0;i<LIE_QWEN4EXP_PROFILE_BINS;++i) {
        key[2]=i;lie_qwen4exp_profile_record(&profile,key);
    }
    key[2]=LIE_QWEN4EXP_PROFILE_BINS;lie_qwen4exp_profile_record(&profile,key);
    assert(profile.count==LIE_QWEN4EXP_PROFILE_BINS&&profile.overflow_calls==1u);
    key[2]=0;lie_qwen4exp_profile_record(&profile,key);
    assert(profile.bins[0].direct==2u);
    profile.bins[0].direct=UINT64_MAX;lie_qwen4exp_profile_record(&profile,key);
    assert(profile.bins[0].direct==UINT64_MAX);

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

#ifdef LIE_SPARK_HC_INJECT_INPUT_REUSE
    lie_qwen4exp_dispatch_profile injection_profile={0};
    w=(lie_cuda_qwen4exp_tensor_view){
        .type=LIE_GGUF_F16,.rank=2u,.dimensions={10240u,4u},
        .encoded=span(0x50000000u,4u*10240u*2u),.profile=&injection_profile};
    const lie_cuda_span input=span(0x10000000u,2048u*10240u*2u);
    const lie_cuda_span output=span(0x30000000u,2048u*4u*4u);
    const lie_cuda_span none={0};
    expected_split=1u;
    expected_partials=none;
    const uint32_t previous_native_calls=native_calls;
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,2048u,10240u,
        input,output,1u,a.stream,none,LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(hc_input_reuse_calls==1u&&native_calls==previous_native_calls);
    assert(injection_profile.count==1u&&
           injection_profile.bins[0].key[5]==LIE_Q4_PATH_F16_HC_INPUT_REUSE_PREFILL);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,2048u,10240u,
        input,output,1u,a.stream,none,LIE_CUDA_QMM_DECODE,&e)==LIE_OK);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,2047u,10240u,
        input,output,1u,a.stream,none,LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,2048u,10240u,
        input,output,0u,a.stream,none,LIE_CUDA_QMM_PREFILL,&e)==LIE_OK);
    assert(lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&w,2048u,10240u,
        input,none,1u,a.stream,none,LIE_CUDA_QMM_PREFILL,&e)==LIE_INVALID);
    assert(hc_input_reuse_calls==1u&&native_calls==previous_native_calls+3u);
#endif
    return 0;
}

lie_status lie_cuda_ds4_q4_decode_enqueue(const lie_cuda_ds4_q4_decode_args *a,lie_error *e) {
    lie_cuda_ds4_q4_decode_sizes z;lie_status s=lie_cuda_ds4_q4_decode_validate(a,&z,e);if(s==LIE_OK)++q4_calls;return s;
}
#ifndef LIE_DS4_CUBLAS_PREFILL_CANDIDATE
lie_status lie_cuda_qwen4exp_weights_dense_prefill_handle(lie_cuda_qwen4exp_weights *w,void **out,lie_error *e) {
    (void)e;assert(w);*out=(void *)(uintptr_t)1;return LIE_OK;
}
lie_status lie_cuda_ds4_dense_enqueue(const lie_cuda_ds4_dense_args *a,lie_error *e) {
    lie_cuda_ds4_dense_sizes z;return lie_cuda_ds4_dense_validate(a,&z,e);
}
#endif
