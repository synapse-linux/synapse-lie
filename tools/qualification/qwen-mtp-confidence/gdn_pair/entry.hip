// SPDX-License-Identifier: MIT
// Test-only device entries. No provider registration.
#include "recurrent.hpp"
#include "paired.inc"

using namespace lie::qwen_hip::recurrent;

template<bool deferred>
static void forward(const GdnBatchItem *batch, const float *a, const float *dt) {
    const dim3 grid(48,4,8);
    const dim3 block(128);
#define GDN_ARGS nullptr, nullptr, nullptr, nullptr, a, dt, nullptr, nullptr, RollbackRows{}, 2, 16, 48, batch, 255
    if constexpr (deferred)
        hipLaunchKernelGGL(DeferredPairKernel<true>,grid,block,0,0,GDN_ARGS);
    else
        hipLaunchKernelGGL(GdnKernel<true>,grid,block,0,0,GDN_ARGS);
#undef GDN_ARGS
}

extern "C" void gdn_forward(bool deferred, const GdnBatchItem *batch, const float *a, const float *dt) {
    if (deferred) forward<true>(batch,a,dt);
    else forward<false>(batch,a,dt);
}

extern "C" void gdn_materialize(float *output, float *initial, float *update) {
    RollbackRows saved{};
    saved.rows[0]=initial;
    saved.rows[1]=update;
    hipLaunchKernelGGL(RestoreGdnStateKernel,dim3(3072),dim3(256),0,0,output,saved,
                       update ? 2 : 1,16,48);
}
