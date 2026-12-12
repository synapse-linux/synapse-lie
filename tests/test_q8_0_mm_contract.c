/* SPDX-License-Identifier: MIT */
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_nvfp4_qmmf.h"
#include "cuda_spark_q8_qsa_prefill.h"
#include <assert.h>
#include <stdint.h>

/* Compare metadata against the retained source planner, not a duplicate of
 * the adapted policy. No tensor payload or model arithmetic is executed. */
static void source_policy(void) {
    const uint32_t rows[]={1u,16u,17u,32u,33u,64u,65u,129u,65535u};
    const uint32_t columns[]={64u,67u,320u,640u,2560u,6144u,12288u,248320u};
    const uint32_t widths[]={32u,96u,256u,512u,1536u,2048u,2304u,6144u,10240u};
    lie_error error={0};
    for(unsigned r=0;r<9u;++r)for(unsigned n=0;n<8u;++n)for(unsigned k=0;k<9u;++k) {
        lie_cuda_qmm_args reference={.abi_version=LIE_CUDA_QMM_ABI,
            .struct_bytes=sizeof(reference),.m=rows[r],.n=columns[n],.k=widths[k],
            .input_stride=widths[k],.mode=LIE_CUDA_QMM_DECODE};
        lie_cuda_qmm_sizes source;
        assert(lie_cuda_qmm_plan(&reference,&source,&error)==LIE_OK);
        lie_cuda_q8_0_mm_args adapted={.abi_version=LIE_CUDA_Q8_0_MM_ABI,
            .struct_bytes=sizeof(adapted),.m=rows[r],.n=columns[n],.k=widths[k],
            .input_stride=widths[k],.mode=LIE_CUDA_QMM_DECODE,
            .partials={(void *)(uintptr_t)0x40000000u,4u}};
        lie_cuda_q8_0_mm_sizes sizes;
        assert(lie_cuda_q8_0_mm_plan(&adapted,&sizes,&error)==LIE_OK);
        assert(sizes.split_k==source.split_k&&sizes.rows_per_cta==source.row_tile);
        assert(sizes.grid_m==(rows[r]+source.row_tile-1u)/source.row_tile);
        assert(sizes.grid_n==(columns[n]+63u)/64u);
        uint64_t bytes=0;uint32_t split=0;
        assert(lie_cuda_q8_0_mm_partial_bytes(rows[r],columns[n],widths[k],
            &bytes,&split,&error)==LIE_OK);
        assert(split==source.split_k&&bytes==sizes.partials_bytes);
        assert(bytes==(split>1u?(uint64_t)rows[r]*columns[n]*split*4u:0u));
    }
}

static void dgx_k64_policy(void) {
    lie_error error={0};uint64_t bytes=0;uint32_t split=0;
    assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(1u,64u,4096u,
        &bytes,&split,&error)==LIE_OK);
    assert(split==8u&&bytes==4096u);
    assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(1u,512u,2560u,
        &bytes,&split,&error)==LIE_OK);
    assert(split==4u&&bytes==16384u);
    assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(1u,6144u,6144u,
        &bytes,&split,&error)==LIE_OK);
    assert(split==2u&&bytes==49152u);
    assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(1u,512u,96u,
        &bytes,&split,&error)==LIE_OK);
    assert(split==1u&&bytes==0u);
    /* Preserve the K64 split count while sizing for the generic K32 ABI
     * validator, whose source policy can require a larger partial loan. */
    assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(1u,2560u,6144u,
        &bytes,&split,&error)==LIE_OK);
    assert(split==8u&&bytes==2560u*8u*4u);
    assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(1u,64u,4096u,
        &bytes,&split,&error)==LIE_OK);
    lie_cuda_q8_0_mm_args loan={
        .abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(loan),
        .m=1u,.n=64u,.k=4096u,.input_stride=4096u,
        .x={(void *)(uintptr_t)0x100000u,8192u},
        .weights={(void *)(uintptr_t)0x200000u,278528u},
        .output={(void *)(uintptr_t)0x400000u,128u},
        .partials={(void *)(uintptr_t)0x500000u,bytes},
        .stream=(void *)(uintptr_t)1u,.mode=LIE_CUDA_QMM_DECODE};
    lie_cuda_q8_0_mm_sizes sizes;
    assert(lie_cuda_q8_0_mm_validate(&loan,&sizes,&error)==LIE_OK);
    assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(0u,64u,4096u,
        &bytes,&split,&error)==LIE_INVALID);
}

static void dgx_k64_source_parity(void) {
    const uint32_t rows[]={1u,16u,17u,32u,33u,64u,129u};
    const uint32_t columns[]={64u,320u,512u,2560u,6144u};
    const uint32_t widths[]={128u,2560u,4096u,6144u,10240u};
    lie_error error={0};
    for(unsigned r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
        for(unsigned n=0;n<sizeof(columns)/sizeof(columns[0]);++n)
            for(unsigned k=0;k<sizeof(widths)/sizeof(widths[0]);++k) {
                const uint32_t npad=(columns[n]+63u)&~63u;
                const lie_cuda_nvfp4_qmmf_args source={
                    .abi_version=1u,.struct_bytes=sizeof(source),
                    .mode=LIE_CUDA_QMMF_FP8,.m=rows[r],.n=columns[n],
                    .k=widths[k],.npad=npad,.x_stride=widths[k],
                    .compute_major=9u};
                lie_cuda_nvfp4_qmmf_sizes source_sizes;
                assert(lie_cuda_nvfp4_qmmf_plan(&source,&source_sizes,
                    &error)==LIE_OK);
                uint64_t bytes=0u;uint32_t adapted_split=0u;
                assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(rows[r],
                    columns[n],widths[k],&bytes,&adapted_split,&error)==LIE_OK);
                assert(adapted_split==source_sizes.split_k);
                assert(source_sizes.bucket==(rows[r]<=16u?16u:
                    rows[r]<=32u?32u:64u));
            }
}

static void ds4_decode_policy(void) {
    lie_cuda_q8_0_mm_args a={.m=1u,.n=2560u,.k=6144u,.input_stride=6144u,
        .mode=LIE_CUDA_QMM_DECODE,.x={(void *)(uintptr_t)0x100000u,12288u}};
    assert(lie_cuda_q8_0_mm_ds4_decode_warps(&a)==4u);
    assert(lie_cuda_q8_0_mm_ds4_decode_selected(&a)==4u);
    for(uint32_t rows=2;rows<=8;++rows){a.m=rows;assert(lie_cuda_q8_0_mm_ds4_decode_selected(&a)==4u);}
    a.m=9u;assert(!lie_cuda_q8_0_mm_ds4_decode_selected(&a));
    a.m=4u;a.input_stride=6148u;assert(!lie_cuda_q8_0_mm_ds4_decode_selected(&a));
    a.input_stride=6144u;a.output_f32=1u;assert(!lie_cuda_q8_0_mm_ds4_decode_selected(&a));
    a.output_f32=0u;a.mode=LIE_CUDA_QMM_PREFILL;assert(!lie_cuda_q8_0_mm_ds4_decode_selected(&a));
    a.mode=LIE_CUDA_QMM_DECODE;a.m=1u;
    a.n=16384u;a.k=a.input_stride=2560u;
    assert(!lie_cuda_q8_0_mm_ds4_decode_selected(&a));
    a.n=320u;a.k=a.input_stride=10240u;
    assert(lie_cuda_q8_0_mm_ds4_decode_warps(&a)==8u);
    assert(lie_cuda_q8_0_mm_ds4_decode_selected(&a)==8u);
    a.n=4u;
    for(uint32_t rows=1;rows<=8;++rows){a.m=rows;assert(lie_cuda_q8_0_mm_ds4_decode_selected(&a)==8u);}
    a.mode=LIE_CUDA_QMM_PREFILL;assert(!lie_cuda_q8_0_mm_ds4_decode_selected(&a));
    a.mode=LIE_CUDA_QMM_DECODE;a.m=9u;assert(!lie_cuda_q8_0_mm_ds4_decode_selected(&a));
    a.n=320u;
    a.m=8u;assert(lie_cuda_q8_0_mm_ds4_decode_warps(&a)==8u);
    a.m=9u;assert(!lie_cuda_q8_0_mm_ds4_decode_warps(&a));
    a.m=2u;a.input_stride++;
    assert(!lie_cuda_q8_0_mm_ds4_decode_warps(&a));
    a.m=1u;assert(lie_cuda_q8_0_mm_ds4_decode_warps(&a)==8u);
    a.x.data=(void *)(uintptr_t)0x100002u;
    assert(!lie_cuda_q8_0_mm_ds4_decode_warps(&a));
    a.x.data=(void *)(uintptr_t)0x100000u;
    a.mode=LIE_CUDA_QMM_PREFILL;
    assert(!lie_cuda_q8_0_mm_ds4_decode_warps(&a));
    assert(!lie_cuda_q8_0_mm_ds4_decode_warps(NULL));
}

static void fixed_prefill_loans(bool guarded, bool shared_down) {
    lie_status (*validate)(const lie_cuda_q8_0_mm_args *, lie_cuda_span,
        lie_cuda_span, lie_cuda_span, lie_error *) = shared_down ?
        lie_spark_q8_shared_down_prefill_validate : lie_spark_q8_qsa_prefill_validate;
    int (*selected)(const lie_cuda_q8_0_mm_args *, lie_cuda_span,
        lie_cuda_span, lie_cuda_span, lie_cuda_q8_pack_layout) = shared_down ?
        lie_spark_q8_shared_down_prefill_selected : lie_spark_q8_qsa_prefill_selected;
    const unsigned m = LIE_SPARK_QSA_M;
    const unsigned n = shared_down ? LIE_SPARK_SHARED_DOWN_N : guarded ? LIE_SPARK_QSA_OUT_N : LIE_SPARK_QSA_N;
    const unsigned k = shared_down ? LIE_SPARK_SHARED_DOWN_K : guarded ? LIE_SPARK_QSA_OUT_K : LIE_SPARK_QSA_K;
    lie_cuda_q8_0_mm_args a = {
        .abi_version = LIE_CUDA_Q8_0_MM_ABI, .struct_bytes = sizeof(a),
        .m = m, .n = n, .k = k, .input_stride = k, .mode = LIE_CUDA_QMM_PREFILL,
        .stream = (void *)(uintptr_t)1u,
        .x = {(void *)(uintptr_t)0x10000000u, (uint64_t)m * k * 2u},
        .weights = {(void *)(uintptr_t)0x20000000u, (uint64_t)n * (k / 32u) * 34u},
        .output = {(void *)(uintptr_t)0x30000000u, (uint64_t)m * n * 2u}
    };
    const lie_cuda_span codes = {(void *)(uintptr_t)0x40000000u, (uint64_t)n * k};
    const lie_cuda_span scales = {(void *)(uintptr_t)0x50000000u, (uint64_t)n * (k / 32u) * 2u};
    const lie_cuda_span fault = guarded ? (lie_cuda_span){(void *)(uintptr_t)0x60000000u, 4u} :
                                         (lie_cuda_span){0};
    assert(validate(&a, codes, scales, fault, NULL) == LIE_OK);
    assert(!selected(&a, codes, scales, fault, LIE_CUDA_Q8_PACK_SOURCE_TILE));
    assert(validate(&a, (lie_cuda_span){0}, scales, fault, NULL) == LIE_UNSUPPORTED);
    assert(validate(&a, codes, (lie_cuda_span){codes.data, scales.bytes}, fault, NULL) == LIE_INVALID);
    assert(validate(&a, codes, (lie_cuda_span){a.output.data, scales.bytes}, fault, NULL) == LIE_INVALID);
    assert(validate(&a, codes, (lie_cuda_span){scales.data, scales.bytes - 2u}, fault, NULL) == LIE_INVALID);
    if (guarded) {
        assert(validate(&a, codes, scales, (lie_cuda_span){0}, NULL) == LIE_UNSUPPORTED);
        const void *aliases[] = {codes.data, scales.data, a.output.data, a.x.data, a.weights.data};
        for (size_t i = 0; i < sizeof(aliases) / sizeof(aliases[0]); ++i)
            assert(validate(&a, codes, scales,
                (lie_cuda_span){(void *)aliases[i], 4u}, NULL) == LIE_INVALID);
        assert(validate(&a, codes, scales,
            (lie_cuda_span){fault.data, 3u}, NULL) == LIE_INVALID);
    }
    a.mode = LIE_CUDA_QMM_DECODE;
    assert(validate(&a, codes, scales, fault, NULL) == LIE_UNSUPPORTED);
    a.mode = LIE_CUDA_QMM_PREFILL;
    a.output_f32 = 1u;
    assert(validate(&a, codes, scales, fault, NULL) == LIE_UNSUPPORTED);
    a.output_f32 = 0u;
    --a.m;
    assert(validate(&a, codes, scales, fault, NULL) == LIE_UNSUPPORTED);
}

int main(void) {
    fixed_prefill_loans(false, false);
    fixed_prefill_loans(true, false);
    fixed_prefill_loans(true, true);
    ds4_decode_policy();
    source_policy();
    dgx_k64_policy();
    dgx_k64_source_parity();
    lie_cuda_q8_0_mm_args args = {
        .abi_version = LIE_CUDA_Q8_0_MM_ABI,
        .struct_bytes = sizeof(args),
        .m = 4, .n = 5, .k = 32, .input_stride = 32
    };
    lie_cuda_q8_0_mm_sizes sizes;
    lie_error error = {0};
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 4u);
    assert(sizes.grid_m == 1u && sizes.grid_n == 2u);
    assert(sizes.weight_bytes == 5u * 34u);

    args.n = 67u;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u);
    assert(sizes.grid_m == 1u && sizes.grid_n == 2u);
    args.k = 256u;
    args.input_stride = 256u;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_n == 5u);
    args.n = 6144u;
    args.k = 2560u;
    args.input_stride = 2560u;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_n == 192u);
    args.n = 12288u;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_n == 192u);
    args.n = 67u;
    args.k = 32u;
    args.input_stride = 32u;

    args.m = 16;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 1u);
    args.m = 17;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 2u);
    args.n = 5u;
    args.m = 32768;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 2048u);
    assert(sizes.grid_n == 2u);
    args.n = 67u;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 128u && sizes.grid_m == 256u);
    assert(sizes.grid_n == 2u);
    args.n = 5u;
    args.m = 127;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 8u);
    args.m = 128;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 8u);
    args.n=640u;args.k=2048u;args.input_stride=2048u;
    assert(lie_cuda_q8_0_mm_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.split_k==2u && sizes.grid_m==8u && sizes.grid_n==20u);
    args.n=5u;args.k=32u;args.input_stride=32u;
    uint64_t partial_bytes = 0;
    uint32_t split_k = 0;
    assert(lie_cuda_q8_0_mm_partial_bytes(1u,640u,2048u,
        &partial_bytes,&split_k,&error)==LIE_OK);
    assert(split_k==8u && partial_bytes==8u*640u*4u);
    assert(lie_cuda_q8_0_mm_partial_bytes(128u,640u,2048u,
        &partial_bytes,&split_k,&error)==LIE_OK);
    assert(split_k==8u && partial_bytes==8u*128u*640u*4u);
    assert(lie_cuda_q8_0_mm_partial_bytes(129u,640u,2048u,
        &partial_bytes,&split_k,&error)==LIE_OK);
    assert(split_k==8u && partial_bytes==8u*129u*640u*4u);
    assert(lie_cuda_q8_0_mm_partial_bytes(2048u,640u,2048u,
        &partial_bytes,&split_k,&error)==LIE_OK);
    assert(split_k==8u && partial_bytes==8u*2048u*640u*4u);
    args.m=1u;args.n=640u;args.k=2048u;args.input_stride=2048u;
    assert(lie_cuda_q8_0_mm_partial_bytes(args.m,args.n,args.k,
        &partial_bytes,&split_k,&error)==LIE_OK);
    args.partials=(lie_cuda_span){(void *)(uintptr_t)0x40000000u,partial_bytes};
    assert(lie_cuda_q8_0_mm_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.split_k==8u && sizes.partials_bytes==partial_bytes);
    assert(sizes.grid_n==10u && sizes.grid_m==1u);
    args.stream=(void *)(uintptr_t)1u;
    args.x=(lie_cuda_span){(void *)(uintptr_t)0x10000000u,4096u};
    args.weights=(lie_cuda_span){(void *)(uintptr_t)0x20000000u,640u*2176u};
    args.output=(lie_cuda_span){(void *)(uintptr_t)0x30000000u,1280u};
    assert(lie_cuda_q8_0_mm_validate(&args,&sizes,&error)==LIE_OK);
    lie_cuda_span guard={(void *)(uintptr_t)0x50000000u,4u};
    assert(lie_cuda_q8_0_mm_guard_validate(&args,guard,&sizes,&error)==LIE_OK);
    args.partials.data=args.output.data;
    assert(lie_cuda_q8_0_mm_validate(&args,&sizes,&error)==LIE_INVALID);
    args.partials.data=(void *)(uintptr_t)0x40000000u;
    assert(lie_cuda_q8_0_mm_guard_validate(&args,args.partials,&sizes,&error)==LIE_INVALID);
    args.partials.bytes=partial_bytes-4u;
    assert(lie_cuda_q8_0_mm_validate(&args,&sizes,&error)==LIE_INVALID);
    args.partials=(lie_cuda_span){0};
    args.stream=NULL;args.x=(lie_cuda_span){0};args.weights=(lie_cuda_span){0};
    args.output=(lie_cuda_span){0};
    args.n=5u;args.k=32u;args.input_stride=32u;
    args.m = 129;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 9u);
    args.m=129u;args.n=640u;args.k=2048u;args.input_stride=2048u;
    assert(lie_cuda_q8_0_mm_partial_bytes(args.m,args.n,args.k,
        &partial_bytes,&split_k,&error)==LIE_OK);
    assert(split_k==8u);
    args.partials=(lie_cuda_span){(void *)(uintptr_t)0x40000000u,partial_bytes};
    assert(lie_cuda_q8_0_mm_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.rows_per_cta==64u&&sizes.grid_m==3u&&sizes.grid_n==10u&&sizes.split_k==8u);
    /* Prefill has its own N128 geometry and one unsplit K chain. */
    args.mode=LIE_CUDA_QMM_PREFILL;
    args.partials=(lie_cuda_span){0};
    args.n=128u;args.k=64u;args.input_stride=64u;
    assert(lie_cuda_q8_0_mm_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.grid_n==1u&&sizes.split_k==1u);
    args.k=96u;args.input_stride=96u;
    assert(lie_cuda_q8_0_mm_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.grid_n==2u); /* Q8 K32 tails retain their established path. */
    /* Same one-row shape: request phase overrides row classification. */
    args.m=1u;args.n=640u;args.k=2048u;args.input_stride=2048u;
    args.partials=(lie_cuda_span){(void *)(uintptr_t)0x40000000u,16u*640u*4u};
    assert(lie_cuda_q8_0_mm_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.rows_per_cta==128u&&sizes.grid_m==1u&&sizes.grid_n==5u&&
        sizes.split_k==1u&&sizes.partials_bytes==0u);
    args.mode=LIE_CUDA_QMM_DECODE;
    assert(lie_cuda_q8_0_mm_plan(&args,&sizes,&error)==LIE_OK);
    assert(sizes.rows_per_cta==16u&&sizes.split_k==8u&&sizes.partials_bytes==8u*640u*4u);
    args.mode=2u;
    assert(lie_cuda_q8_0_mm_plan(&args,&sizes,&error)==LIE_INVALID);
    args.mode=LIE_CUDA_QMM_DECODE;
    args.abi_version = 2u;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_INVALID);
    args.abi_version = LIE_CUDA_Q8_0_MM_ABI;

#ifdef LIE_Q8_SOURCE_TILE_CANDIDATE
    assert(lie_cuda_q8_0_pack_layout()==LIE_CUDA_Q8_PACK_SOURCE_TILE);
#else
    assert(lie_cuda_q8_0_pack_layout()==LIE_CUDA_Q8_PACK_GROUP_MAJOR);
#endif
    lie_cuda_q8_0_pack_sizes packed={0};
    assert(lie_cuda_q8_0_pack_plan(67u,96u,&packed,&error)==LIE_OK);
    assert(packed.padded_n==128u&&packed.code_bytes==128u*96u&&
        packed.scale_bytes==128u*3u*2u);
    assert(lie_cuda_q8_0_pack_plan(63u,96u,&packed,&error)==LIE_INVALID);
    lie_cuda_q8_0_mm_args packed_args={
        .abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(packed_args),
        .m=1u,.n=67u,.k=96u,.input_stride=96u,
        .mode=LIE_CUDA_QMM_DECODE,.stream=(void *)(uintptr_t)1u,
        .x={(void *)(uintptr_t)0x10000000u,192u},
        .weights={(void *)(uintptr_t)0x20000000u,67u*3u*34u},
        .output={(void *)(uintptr_t)0x30000000u,134u},
        .packed_codes={(void *)(uintptr_t)0x40000000u,packed.code_bytes},
        .packed_scales={(void *)(uintptr_t)0x50000000u,packed.scale_bytes}};
    assert(lie_cuda_q8_0_mm_validate(&packed_args,&sizes,&error)==LIE_OK);
    assert(sizes.rows_per_cta==16u&&sizes.grid_n==2u&&sizes.split_k==1u);
    /* Packed decode without a partial loan still reports its K32 launch
     * geometry; the raw K64 planner would split this shape differently. */
    assert(lie_cuda_q8_0_pack_plan(2560u,6144u,&packed,&error)==LIE_OK);
    packed_args.m=1u;packed_args.n=2560u;packed_args.k=6144u;
    packed_args.input_stride=6144u;
    packed_args.x.bytes=12288u;
    packed_args.weights.bytes=2560u*192u*34u;
    packed_args.output.bytes=5120u;
    packed_args.packed_codes.bytes=packed.code_bytes;
    packed_args.packed_scales.bytes=packed.scale_bytes;
    assert(lie_cuda_q8_0_mm_validate(&packed_args,&sizes,&error)==LIE_OK);
    assert(sizes.rows_per_cta==16u&&sizes.grid_m==1u&&
        sizes.grid_n==40u&&sizes.split_k==1u&&sizes.partials_bytes==0u);
    packed_args.packed_scales.bytes-=2u;
    assert(lie_cuda_q8_0_mm_validate(&packed_args,&sizes,&error)==LIE_INVALID);
    packed_args.packed_scales.bytes+=2u;
    packed_args.mode=LIE_CUDA_QMM_PREFILL;
    assert(lie_cuda_q8_0_mm_plan(&packed_args,&sizes,&error)==LIE_INVALID);

    args.m = 0;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_INVALID);
    return 0;
}
