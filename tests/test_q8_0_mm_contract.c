/* SPDX-License-Identifier: MIT */
#include "lie/cuda_q8_0_mm.h"
#include <assert.h>

int main(void) {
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

    args.m = 16;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 1u);
    args.m = 17;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 2u);
    args.m = 32768;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_OK);
    assert(sizes.rows_per_cta == 16u && sizes.grid_m == 2048u);

    args.m = 0;
    assert(lie_cuda_q8_0_mm_plan(&args, &sizes, &error) == LIE_INVALID);
    return 0;
}
