/* SPDX-License-Identifier: MIT */
#include "lie/cuda_q8_0_mm.h"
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

int main(void) {
    source_policy();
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

    args.m = 0;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_INVALID);
    return 0;
}
