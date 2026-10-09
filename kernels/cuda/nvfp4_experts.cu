// SPDX-License-Identifier: MIT AND Apache-2.0
// Numerical body from TensorFold v0.6.1 pin 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// Torch/ATen wrapper replaced by LIE C ABI; see frozen upstream LICENSE/NOTICE.
#include "lie/cuda_nvfp4_experts.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdio>
#include "experts.cuh"

namespace {
constexpr int BLOCK4 = 36;           // uint4 a (32 columns, 32 inputs) block: a lane's code words, then the scales

__device__ __forceinline__ uint4 ld_nc(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

// bf16x2 of the e2m1 nibbles at bits [s, s + 4) and [16 + s, 20 + s): fields into bf16's, times 2^126 (exact).
__device__ __forceinline__ uint32_t fp4pair(uint32_t w, int s) {
  const uint32_t v = w >> s;
  const uint32_t t = ((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12);
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
  return r;
}

__device__ __forceinline__ float e4m3f(uint32_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}

template <int M>
struct Stage {
  uint4 w[M];          // the lane's words: n8 tiles 0-3, 32 inputs each
  uint4 s[M];          // the quad's scales, bytes [block][tile][column]
  uint2 xa[2], xb[2];  // rows gq and gq + 8: inputs 4t .. 4t + 3 of each 16-input block
};

template <int M>
__device__ __forceinline__ void load_stage(Stage<M>& st, const uint4* blk, int g, int lane, int t,
                                           const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  const uint4* b = blk + (size_t)g * (M * BLOCK4);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    st.w[m] = ld_nc(b + m * BLOCK4 + lane);
    st.s[m] = ld_nc(b + m * BLOCK4 + 32 + t);
  }
  const uint2 zero = make_uint2(0u, 0u);
  const int k0 = g * 32 + 4 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    st.xa[h] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16 * h)) : zero;
    st.xb[h] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + k0 + 16 * h)) : zero;
  }
}

template <int M>
__device__ __forceinline__ void compute_stage(float (&acc)[M][1][NTW][4], const Stage<M>& st, bool hi) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0 = st.xa[h].x, a2 = st.xa[h].y, a1 = st.xb[h].x, a3 = st.xb[h].y;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const uint32_t word = comp(st.w[m], j);
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        mma(p, a0, a1, a2, a3, fp4pair(word, 8 * h), fp4pair(word, 8 * h + 4));
        const uint32_t sw = comp(st.s[m], 2 * h + (j >> 1));
        const int sh = (j & 1) * 16;
        const float s0 = e4m3f((sw >> sh) & 0xFFu), s1 = e4m3f((sw >> (sh + 8)) & 0xFFu);
        float(&a)[4] = acc[m][0][j];
        a[0] = fmaf(p[0], s0, a[0]);
        a[1] = fmaf(p[1], s1, a[1]);
        if (hi) {
          a[2] = fmaf(p[2], s0, a[2]);
          a[3] = fmaf(p[3], s1, a[3]);
        }
      }
    }
}

template <int M>
__device__ __forceinline__ void k_loop(float (&acc)[M][1][NTW][4], const uint4* blk, int KG, int lane, int t,
                                       const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  constexpr int D = 2;
  Stage<M> st[D];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < KG) load_stage<M>(st[d], blk, d, lane, t, x0, x1, v0, v1);
  for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int g = g0 + d;
      if (g < KG) {
        compute_stage<M>(acc, st[d], v1);
        if (g + D < KG) load_stage<M>(st[d], blk, g + D, lane, t, x0, x1, v0, v1);
      }
    }
  }
}

// Pair p reads X row p / slots when slots > 0 (X holds tokens), else X row p; items of expert ``skip`` are left
// alone (the shared expert, run elsewhere), and an item's pairs go 16 at a time.
template <int M, int EPI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    nvfp4_expert_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                        const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                        const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                        float limit, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop<M>(acc, blk, KG, lane, t, x0, x1, v0, v1);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float g = __ldg(scale + e * M + m);
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) acc[m][0][j][q] *= g;
      }
      epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
    }
  }
}

template <int M, int EPI>
cudaError_t launch(const lie_cuda_nvfp4_expert_args* a, const lie_cuda_nvfp4_expert_sizes* z) {
  constexpr int WARPS = 4;
  const uint32_t capacity = EPI == 2 ? a->launch.blocks_gate : EPI == 3 ?
      a->launch.blocks_down_bf16 : a->launch.blocks_down_f32;
  const uint64_t need = (z->max_units + WARPS - 1) / WARPS;
  const uint32_t grid = static_cast<uint32_t>(need < capacity ? need : capacity);
  if (!grid) return cudaSuccess;
  nvfp4_expert_kernel<M, EPI, WARPS><<<grid, WARPS * 32, 0,
      static_cast<cudaStream_t>(a->plan.stream)>>>(
      static_cast<const __nv_bfloat16*>(a->x.data), static_cast<int>(a->input_stride),
      EPI == 2 ? static_cast<int>(a->plan.slots) : 0,
      static_cast<const uint4*>(a->weights.data), static_cast<const float*>(a->scale.data),
      static_cast<int>(a->k / 32), static_cast<int>(a->n / 32),
      static_cast<const int*>(a->plan.items.data), static_cast<const int*>(a->plan.counts.data),
      static_cast<const int*>(a->plan.members.data), a->output.data, static_cast<int>(a->n),
      a->limit, static_cast<int>(a->skip));
  return cudaGetLastError();
}

lie_status result(cudaError_t r, lie_error* e) {
  if (r == cudaSuccess) return LIE_OK;
  if (e) std::snprintf(e->message, sizeof(e->message), "NVFP4 experts failed: %s; drain stream",
                       cudaGetErrorString(r));
  return LIE_BACKEND_FAILED;
}

}  // namespace

extern "C" lie_status lie_cuda_nvfp4_expert_prepare(lie_cuda_nvfp4_expert_launch* out, lie_error* e) {
  if (!out) return LIE_INVALID;
  int device = -1, sms = 0, gate = 0, down = 0, bf16 = 0;
  cudaError_t r = cudaGetDevice(&device);
  if (r != cudaSuccess) return result(r, e);
  r = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (r != cudaSuccess) return result(r, e);
  r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&gate, nvfp4_expert_kernel<2, 2, 4>, 128, 0);
  if (r != cudaSuccess) return result(r, e);
  r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&down, nvfp4_expert_kernel<1, 0, 4>, 128, 0);
  if (r != cudaSuccess) return result(r, e);
  r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bf16, nvfp4_expert_kernel<1, 3, 4>, 128, 0);
  if (r != cudaSuccess) return result(r, e);
  if (sms < 1) return result(cudaErrorInvalidDevice, e);
  *out = {1, sizeof(*out), static_cast<uint32_t>((gate < 1 ? 1 : gate) * sms),
      static_cast<uint32_t>((down < 1 ? 1 : down) * sms),
      static_cast<uint32_t>((bf16 < 1 ? 1 : bf16) * sms), device};
  return LIE_OK;
}

extern "C" lie_status lie_cuda_nvfp4_expert_enqueue(const lie_cuda_nvfp4_expert_args* a, lie_error* e) {
  lie_cuda_nvfp4_expert_sizes z;
  lie_status s = lie_cuda_nvfp4_expert_validate(a, &z, e);
  if (s != LIE_OK) return s;
  int device = -1;
  cudaError_t r = cudaGetDevice(&device);
  if (r != cudaSuccess) return result(r, e);
  if (device != a->launch.device) {
    if (e) std::snprintf(e->message, sizeof(e->message), "NVFP4 expert launch belongs to another CUDA device");
    return LIE_WRONG_OWNER;
  }
  if (a->epilogue == 2) r = launch<2, 2>(a, &z);
  else if (a->epilogue == 3) r = launch<1, 3>(a, &z);
  else r = launch<1, 0>(a, &z);
  return result(r, e);
}
