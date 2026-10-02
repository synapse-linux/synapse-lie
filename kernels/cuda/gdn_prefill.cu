// SPDX-License-Identifier: MIT
// Derived from TensorFold 191188075bca56a7c71074a79375eb4c1cb22e1c
// src/tensorfold/cuda/kernels/gdn_prefill.cu
// Copyright (c) 2026 TensorFold contributors. See third_party/TensorFold-LICENSE.
// LIE replaces ATen launchers; numerical ordering retained (--fmad=false).
#include "gdn_internal.cuh"
// Prefill chain: steps never depend on where a chunk starts, so any chunking gives the same bits (not verify's).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int DK = 128;
constexpr int DV = 128;

__device__ __forceinline__ float4 load4f(const float* p) { return *reinterpret_cast<const float4*>(p); }

template <typename QK, int ROWS, int STEPS,bool GUARDED>
__global__ void __launch_bounds__(2 * ROWS) chain_kernel(
        const QK* __restrict__ q, const QK* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta, const float* __restrict__ state,
        float* __restrict__ last, __nv_bfloat16* __restrict__ y, int W, int hk, int hv,const unsigned *guard) {
    if constexpr(GUARDED) { if(*guard)return; }
    __shared__ float4 ks[STEPS][DK / 4], qs[STEPS][DK / 4];
    __shared__ float gs[STEPS], bs[STEPS];
    __shared__ __nv_bfloat16 vs[STEPS][ROWS];
    const int head = blockIdx.x, row = blockIdx.y * ROWS + (threadIdx.x >> 1), half = threadIdx.x & 1;
    const int key_head = head / (hv / hk);
    float s[64];
    const float* s0 = state + (static_cast<size_t>(head) * DV + row) * DK;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float4 t = *reinterpret_cast<const float4*>(s0 + 8 * j + 4 * half);
        s[4 * j] = t.x; s[4 * j + 1] = t.y; s[4 * j + 2] = t.z; s[4 * j + 3] = t.w;
    }
    for (int t0 = 0; t0 < W; t0 += STEPS) {
        const int n = min(STEPS, W - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < n * (DK / 4); i += 2 * ROWS) {
            const int st = i / (DK / 4), c = i % (DK / 4);
            const size_t at = (static_cast<size_t>(t0 + st) * hk + key_head) * DK + 4 * c;
            ks[st][c] = load4f(k + at);
            qs[st][c] = load4f(q + at);
        }
        for (int i = threadIdx.x; i < n; i += 2 * ROWS) {
            gs[i] = g[static_cast<size_t>(t0 + i) * hv + head];
            bs[i] = beta[static_cast<size_t>(t0 + i) * hv + head];
        }
        for (int i = threadIdx.x; i < n * ROWS; i += 2 * ROWS) {
            const int st = i / ROWS, rr = i % ROWS;
            vs[st][rr] = v[(static_cast<size_t>(t0 + st) * hv + head) * DV + blockIdx.y * ROWS + rr];
        }
        __syncthreads();
        for (int tt = 0; tt < n; ++tt) {
            const float gt = gs[tt], bt = bs[tt];
            const size_t vat = (static_cast<size_t>(t0 + tt) * hv + head) * DV + row;
            const float vt = __bfloat162float(vs[tt][threadIdx.x >> 1]);
            float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 kk = ks[tt][2 * j + half];
                s[4 * j] = s[4 * j] * gt;
                s[4 * j + 1] = s[4 * j + 1] * gt;
                s[4 * j + 2] = s[4 * j + 2] * gt;
                s[4 * j + 3] = s[4 * j + 3] * gt;
                m[0] = __fmaf_rn(s[4 * j], kk.x, m[0]);
                m[1] = __fmaf_rn(s[4 * j + 1], kk.y, m[1]);
                m[2] = __fmaf_rn(s[4 * j + 2], kk.z, m[2]);
                m[3] = __fmaf_rn(s[4 * j + 3], kk.w, m[3]);
            }
            float mem = (m[0] + m[1]) + (m[2] + m[3]);
            mem = mem + __shfl_xor_sync(0xffffffffu, mem, 1);
            const float delta = (vt - mem) * bt;
            float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float4 kk = ks[tt][2 * j + half], qq = qs[tt][2 * j + half];
                s[4 * j] = __fmaf_rn(kk.x, delta, s[4 * j]);
                s[4 * j + 1] = __fmaf_rn(kk.y, delta, s[4 * j + 1]);
                s[4 * j + 2] = __fmaf_rn(kk.z, delta, s[4 * j + 2]);
                s[4 * j + 3] = __fmaf_rn(kk.w, delta, s[4 * j + 3]);
                o[0] = __fmaf_rn(s[4 * j], qq.x, o[0]);
                o[1] = __fmaf_rn(s[4 * j + 1], qq.y, o[1]);
                o[2] = __fmaf_rn(s[4 * j + 2], qq.z, o[2]);
                o[3] = __fmaf_rn(s[4 * j + 3], qq.w, o[3]);
            }
            float out = (o[0] + o[1]) + (o[2] + o[3]);
            out = out + __shfl_xor_sync(0xffffffffu, out, 1);
            if (half == 0) y[vat] = __float2bfloat16_rn(out);
        }
    }
    float* s1 = last + (static_cast<size_t>(head) * DV + row) * DK;
#pragma unroll
    for (int j = 0; j < 16; ++j)
        *reinterpret_cast<float4*>(s1 + 8 * j + 4 * half) = make_float4(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
}

} // namespace
template <int ROWS,bool GUARDED> static void launch(const lie_cuda_gdn_args *a,lie_cuda_span guard) {
    chain_kernel<float,ROWS,32,GUARDED><<<dim3(a->nv,128/ROWS),2*ROWS,0,gs(a)>>>(gp<float>(a,LIE_GDN_Q),gp<float>(a,LIE_GDN_K),
        gp<__nv_bfloat16>(a,LIE_GDN_V),gp<float>(a,LIE_GDN_G),gp<float>(a,LIE_GDN_BETA),gp<float>(a,LIE_GDN_STATE_IN),
        gp<float>(a,LIE_GDN_STATE_OUT),gp<__nv_bfloat16>(a,LIE_GDN_Y),a->rows,a->nk,a->nv,(const unsigned*)guard.data);
}
extern "C" lie_status lie_cuda_gdn_prefill(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    if(guard.data) { if(a->nv>=a->launch.sms)launch<128,true>(a,guard);else launch<64,true>(a,guard); }
    else { if(a->nv>=a->launch.sms)launch<128,false>(a,guard);else launch<64,false>(a,guard); }
    return gr(cudaGetLastError(),e);
}
