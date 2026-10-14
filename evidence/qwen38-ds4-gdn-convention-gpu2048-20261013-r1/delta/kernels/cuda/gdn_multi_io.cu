// SPDX-License-Identifier: MIT AND Apache-2.0
// Complete numerical body: TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
// src/tensorfold/families/qwen4_exp/cuda/gdn_io.cu, Apache-2.0.
// License/NOTICE: third_party/tensorfold-v061-path/{LICENSE,NOTICE}.
// Immutable guards and GGUF folded-A selection; original 128-thread lane/order retained.
// The C17 ABI wrappers below are first-party MIT.
#include "lie/cuda_gdn_io.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace lie_original_gdn_io {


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
                                          const int* win, int r, int c, int C, int PW) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int src = win[r * TAPS + tap];
        const float x = src < TAPS - 1 ? __bfloat162float(cs[src * C + c])
                                       : __bfloat162float(P[(size_t)(src - (TAPS - 1)) * PW + c]);
        acc = acc + __bfloat162float(cw[c * TAPS + tap]) * x;
    }
    return bf(acc / (1.0f + expf(-acc)));
}

// Block (row, head): heads < NK L2-norm q (times DK^-0.5) and k as the chain kernel's warps 0 and 1; others v, g, beta.
template <int NK, int NV, bool GUARDED>
__global__ void __launch_bounds__(128) front_kernel(
        const __nv_bfloat16* __restrict__ P, const long long* __restrict__ conv_ptrs, const int* __restrict__ sid,
        const int* __restrict__ win, const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float* __restrict__ q, float* __restrict__ k,
        __nv_bfloat16* __restrict__ v, float* __restrict__ g, float* __restrict__ beta, const unsigned* guard,unsigned convention) {
    if constexpr (GUARDED) { if (*guard) return; }
    constexpr int C = 2 * NK * DK + NV * DV, PW = C + NV * DV + 2 * NV;
    const int r = blockIdx.x, head = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const auto* cs = reinterpret_cast<const __nv_bfloat16*>(conv_ptrs[sid[r]]);
    __shared__ float xs[2][DK];
    if (head < NK) {
        xs[0][t] = conv_act(P, cs, cw, win, r, head * DK + t, C, PW);
        xs[1][t] = conv_act(P, cs, cw, win, r, NK * DK + head * DK + t, C, PW);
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
    v[((size_t)r * NV + hv) * DV + t] = __float2bfloat16_rn(conv_act(P, cs, cw, win, r, 2 * NK * DK + hv * DV + t,
                                                                     C, PW));
    if (t == 0) {
        const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
        const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
        g[r * NV + hv] = expf((convention == LIE_GDN_GGUF_TILED ? a_log[hv] : -expf(a_log[hv])) * softplusf_(a + dt_bias[hv]));
        beta[r * NV + hv] = bf(sigmoidf_(b));
    }
}

// Block (row, value head): gated RMSNorm on warp 0's sum as the chain kernel, then bf16 out and 32-channel group sums.
template <int NK, int NV, bool GUARDED>
__global__ void __launch_bounds__(128) back_kernel(
        const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
        float* __restrict__ xs, const unsigned* guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    constexpr int C = 2 * NK * DK + NV * DV, PW = C + NV * DV + 2 * NV;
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

} // namespace lie_original_gdn_io

namespace {
lie_status result(cudaError_t code, lie_error *e) {
    if (code == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message), "%s", cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
template <typename T> T *ptr(const lie_cuda_gdn_io_args *a, unsigned i) {
    return static_cast<T *>(a->buffers[i].data);
}
template <int NK, int NV, bool GUARDED>
lie_status launch(const lie_cuda_gdn_io_args *a, const unsigned *guard, lie_error *e) {
    auto stream = static_cast<cudaStream_t>(a->stream);
    using namespace lie_original_gdn_io;
    if (a->kind == LIE_GDN_IO_FRONT)
        front_kernel<NK, NV, GUARDED><<<dim3(a->rows, NK + NV), 128, 0, stream>>>(
            ptr<__nv_bfloat16>(a,LIE_GDN_IO_P),ptr<long long>(a,LIE_GDN_IO_CONV_TABLE),
            ptr<int>(a,LIE_GDN_IO_SID),ptr<int>(a,LIE_GDN_IO_WINDOWS),
            ptr<__nv_bfloat16>(a,LIE_GDN_IO_CONV_W),ptr<float>(a,LIE_GDN_IO_A_LOG),
            ptr<float>(a,LIE_GDN_IO_DT_BIAS),ptr<float>(a,LIE_GDN_IO_Q),ptr<float>(a,LIE_GDN_IO_K),
            ptr<__nv_bfloat16>(a,LIE_GDN_IO_V),ptr<float>(a,LIE_GDN_IO_G),ptr<float>(a,LIE_GDN_IO_BETA),guard,a->convention);
    else
        back_kernel<NK, NV, GUARDED><<<dim3(a->rows, NV), 128, 0, stream>>>(
            ptr<__nv_bfloat16>(a,LIE_GDN_IO_Y),ptr<__nv_bfloat16>(a,LIE_GDN_IO_P),
            ptr<__nv_bfloat16>(a,LIE_GDN_IO_NORM_W),a->epsilon,
            ptr<__nv_bfloat16>(a,LIE_GDN_IO_OUT),ptr<float>(a,LIE_GDN_IO_XS),guard);
    return result(cudaGetLastError(),e);
}
lie_status enqueue(const lie_cuda_gdn_io_args *a, lie_cuda_span guard, bool guarded, lie_error *e) {
    lie_cuda_gdn_io_sizes sizes;
    lie_status s = guarded ? lie_cuda_gdn_io_guard_validate(a,guard,e) : lie_cuda_gdn_io_validate(a,&sizes,e);
    if (s != LIE_OK) return s;
    int device = -1; auto code = cudaGetDevice(&device);
    if (code != cudaSuccess) return result(code,e);
    if (device != a->launch.device) {
        if (e) std::snprintf(e->message,sizeof(e->message),"Original GDN IO belongs to another CUDA device");
        return LIE_WRONG_OWNER;
    }
    const auto *g = static_cast<const unsigned *>(guard.data);
    if (a->nv == 48u) return guarded ? launch<16,48,true>(a,g,e) : launch<16,48,false>(a,nullptr,e);
    return guarded ? launch<8,24,true>(a,g,e) : launch<8,24,false>(a,nullptr,e);
}
}
extern "C" lie_status lie_cuda_gdn_io_prepare(lie_cuda_gdn_tree_launch *out,lie_error *e) {
    if (!out) return LIE_INVALID;
    int device = -1; auto code = cudaGetDevice(&device);
    cudaDeviceProp p{};
    if (code == cudaSuccess) code = cudaGetDeviceProperties(&p,device);
    if (code != cudaSuccess) return result(code,e);
    if (p.warpSize != 32 || p.maxThreadsPerBlock < 128 || p.sharedMemPerBlock < 1028) {
        if (e) std::snprintf(e->message,sizeof(e->message),"Unsupported original GDN IO launch capability");
        return LIE_BACKEND_FAILED;
    }
    *out = {LIE_CUDA_GDN_TREE_ABI,sizeof(*out),device,
        static_cast<uint32_t>(p.maxGridSize[0]),static_cast<uint32_t>(p.maxGridSize[1]),
        static_cast<uint32_t>(p.maxGridSize[2]),static_cast<uint32_t>(p.sharedMemPerBlock)};
    return LIE_OK;
}
extern "C" lie_status lie_cuda_gdn_io_enqueue(const lie_cuda_gdn_io_args *a,lie_error *e) {
    return enqueue(a,{nullptr,0},false,e);
}
extern "C" lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *a,lie_cuda_span g,lie_error *e) {
    return enqueue(a,g,true,e);
}
