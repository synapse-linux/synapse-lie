// SPDX-License-Identifier: MIT
// Intercept the actual host-only HIP bridge; no device runtime is invoked.
#include <cassert>
#include <cstdio>
struct hipFuncAttributes { unsigned unused; };
constexpr int hipSuccess=0;
static unsigned lookups,queries;
static const void *kernel=reinterpret_cast<const void *>(0x4120);
static int status=0;
extern "C" const void *lie_qualify_output_fixed_kernel(unsigned variant) {
    assert(variant==2);++lookups;return kernel;
}
static int hipFuncGetAttributes(hipFuncAttributes *attrs,const void *pointer) {
    assert(attrs&&pointer==kernel);++queries;return status;
}
#define LIE_OUTPUT_COMPLETE_TILE_CPU_INTERCEPT 1
#include "../kernels/hip/qwen_flash/output_complete_tile_residency.hip"
int main() {
    assert(lie_hip_qwen_output_complete_tile_resident());assert(lookups==1&&queries==1);
    status=1;assert(!lie_hip_qwen_output_complete_tile_resident());assert(lookups==2&&queries==2);
    status=-1;assert(!lie_hip_qwen_output_complete_tile_resident());assert(lookups==3&&queries==3);
    kernel=nullptr;status=0;assert(!lie_hip_qwen_output_complete_tile_resident());
    assert(lookups==4&&queries==3);
    std::puts("Actual host bridge PASS: exact variant2 queried; HIP failure/null propagates; CPU only");
}
