// SPDX-License-Identifier: MIT
// Derived from TensorFold 191188075bca56a7c71074a79375eb4c1cb22e1c
// src/tensorfold/families/qwen4_exp/cuda/gdn_io.cu
// Copyright (c) 2026 TensorFold contributors. See third_party/TensorFold-LICENSE.
// LIE replaces ATen launchers; numerical ordering retained (--fmad=false).
#include "gdn_internal.cuh"
// Flash Next's DeltaNet front and back ends, with gdn.cu's chain-kernel operations and lane order, so the same bits.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int DK = 128, DV = 128, TAPS = 4;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float warp_sum(float x) {
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplusf_(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// conv + SiLU of channel c for row r: taps from the row's window, [conv state (3 rows) | window rows]
__device__ __forceinline__ float conv_act(const __nv_bfloat16* P, const __nv_bfloat16* cs, const __nv_bfloat16* cw,
                                          int r, int c, int C, int PW) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int src = r + tap;
        const float x = src < TAPS - 1 ? __bfloat162float(cs[src * C + c])
                                       : __bfloat162float(P[(size_t)(src - (TAPS - 1)) * PW + c]);
        acc = acc + __bfloat162float(cw[c * TAPS + tap]) * x;
    }
    return bf(acc / (1.0f + expf(-acc)));
}

// Block (row, head): heads < NK L2-norm q (times DK^-0.5) and k as the chain kernel's warps 0 and 1; others v, g, beta.
// The typed pitch and rate-plane offsets follow LIE 7382bac210's
// gdn_typed_projection.cu. Both layouts share the same arithmetic body.
template <int NK, int NV,bool GUARDED,bool TYPED=false>
__global__ void __launch_bounds__(128) front_kernel(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float* __restrict__ q, float* __restrict__ k,
        __nv_bfloat16* __restrict__ v, float* __restrict__ g, float* __restrict__ beta,const unsigned *guard,unsigned convention) {
    if constexpr(GUARDED) { if(*guard)return; }
    constexpr int C = 2 * NK * DK + NV * DV, MAIN = C + NV * DV;
    constexpr int PW = MAIN + (TYPED ? 0 : 2 * NV);
    const int r = blockIdx.x, head = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float xs[2][DK];
    if (head < NK) {
        xs[0][t] = conv_act(P, cs, cw, r, head * DK + t, C, PW);
        xs[1][t] = conv_act(P, cs, cw, r, NK * DK + head * DK + t, C, PW);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { v4[i] = xs[warp][lane * 4 + i]; ss = ss + v4[i] * v4[i]; }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            float* out = (warp == 0 ? q : k) + ((size_t)r * NK + head) * DK + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) out[i] = v4[i] * inv;
        }
        return;
    }
    const int hv = head - NK;
    v[((size_t)r * NV + hv) * DV + t] = __float2bfloat16_rn(conv_act(P, cs, cw, r, 2 * NK * DK + hv * DV + t,
                                                                     C, PW));
    if (t == 0) {
        const size_t rates = TYPED ? (size_t)gridDim.x * MAIN + (size_t)r * (2 * NV) :
            (size_t)r * PW + MAIN;
        const float b = __bfloat162float(P[rates + hv]);
        const float a = __bfloat162float(P[rates + NV + hv]);
        g[r * NV + hv] = expf((convention == LIE_GDN_GGUF_TILED ? a_log[hv] : -expf(a_log[hv])) * softplusf_(a + dt_bias[hv]));
        beta[r * NV + hv] = bf(sigmoidf_(b));
    }
}

// Block (row, value head): gated RMSNorm on warp 0's sum as the chain kernel, then bf16 out and 32-channel group sums.
template <int NK, int NV,bool GUARDED,bool TYPED=false>
__global__ void __launch_bounds__(128) back_kernel(
        const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
        float* __restrict__ xs,const unsigned *guard) {
    if constexpr(GUARDED) { if(*guard)return; }
    constexpr int C = 2 * NK * DK + NV * DV, PW = C + NV * DV + (TYPED ? 0 : 2 * NV);
    const int r = blockIdx.x, hv = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float ys[DV];
    __shared__ float rinv;
    ys[t] = __bfloat162float(y[((size_t)r * NV + hv) * DV + t]);
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float yy = ys[lane * 4 + i]; ss = ss + yy * yy; }
        ss = warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();
    const float yn = bf(bf(ys[t] * rinv) * __bfloat162float(norm_w[t]));
    const float z = __bfloat162float(P[(size_t)r * PW + C + hv * DV + t]);
    const float o = bf(yn * sigmoidf_(z));
    out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);
    const float gs = warp_sum(o);
    if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
}

template<bool TYPED>
lie_status launch_front(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    auto launch=[&](auto kernel) {
        kernel<<<dim3(a->rows,a->nk+a->nv),128,0,gs(a)>>>(gp<__nv_bfloat16>(a,LIE_GDN_PROJECTION),
            gp<__nv_bfloat16>(a,LIE_GDN_CONV_IN),gp<__nv_bfloat16>(a,LIE_GDN_CONV_WEIGHT),gp<float>(a,LIE_GDN_A_LOG),
            gp<float>(a,LIE_GDN_DT_BIAS),gp<float>(a,LIE_GDN_Q),gp<float>(a,LIE_GDN_K),gp<__nv_bfloat16>(a,LIE_GDN_V),
            gp<float>(a,LIE_GDN_G),gp<float>(a,LIE_GDN_BETA),(const unsigned*)guard.data,a->convention);
    };
    if constexpr(TYPED) {
        if(guard.data)launch(front_kernel<16,48,true,true>);else launch(front_kernel<16,48,false,true>);
    } else {
        if(guard.data) { if(a->nv==48)launch(front_kernel<16,48,true>);else launch(front_kernel<8,24,true>); }
        else { if(a->nv==48)launch(front_kernel<16,48,false>);else launch(front_kernel<8,24,false>); }
    }
    return gr(cudaGetLastError(),e);
}
template<bool TYPED>
lie_status launch_back(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    auto launch=[&](auto kernel) {
        kernel<<<dim3(a->rows,a->nv),128,0,gs(a)>>>(gp<__nv_bfloat16>(a,LIE_GDN_Y),gp<__nv_bfloat16>(a,LIE_GDN_PROJECTION),
            gp<__nv_bfloat16>(a,LIE_GDN_NORM),a->epsilon,gp<__nv_bfloat16>(a,LIE_GDN_OUTPUT),gp<float>(a,LIE_GDN_SUMS),(const unsigned*)guard.data);
    };
    if constexpr(TYPED) {
        if(guard.data)launch(back_kernel<16,48,true,true>);else launch(back_kernel<16,48,false,true>);
    } else {
        if(guard.data) { if(a->nv==48)launch(back_kernel<16,48,true>);else launch(back_kernel<8,24,true>); }
        else { if(a->nv==48)launch(back_kernel<16,48,false>);else launch(back_kernel<8,24,false>); }
    }
    return gr(cudaGetLastError(),e);
}
}  // namespace

extern "C" lie_status lie_cuda_gdn_front(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    return launch_front<false>(a,guard,e);
}
extern "C" lie_status lie_cuda_gdn_back(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    return launch_back<false>(a,guard,e);
}
#ifdef LIE_SPARK_GDN_TYPED_PREFILL
extern "C" lie_status lie_cuda_gdn_front_typed_prefill(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    return launch_front<true>(a,guard,e);
}
extern "C" lie_status lie_cuda_gdn_back_typed_prefill(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    return launch_back<true>(a,guard,e);
}
#endif
