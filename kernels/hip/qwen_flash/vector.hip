// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 ggml authors; Gufo/Synapse adaptations.
// Unchanged selected Q8 numerical bodies; no upstream runtime/type dependency.
#include "lie/hip_qwen_vector.h"
#include "vector_math.hpp"
namespace lie::qwen_hip::vector {
using namespace vector_math;
constexpr int HIP_QUANTIZE_BLOCK_SIZE=256;
// Each wave handles up to eight dense inputs for one weight row on gfx1151.
template<int ncols_dst, bool has_gate, int token_waves = 1, bool ragged = false>
__launch_bounds__(32 * token_waves, 1) static __global__
    void mul_mat_vec_q8(const void* __restrict__ weights,
                        const void* __restrict__ gate,
                        const block_q8_1* __restrict__ input,
                        float* __restrict__ output, const uint32_t ncols_x,
                        const uint32_t nrows_x, const uint32_t stride_col_y,
                        const uint32_t valid_tokens = ncols_dst) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = token_waves > 1 ? threadIdx.x % 32 : threadIdx.x;
  const int first_token = token_waves > 1 ? threadIdx.x / 32 * ncols_dst : 0;
  const int row = blockIdx.x;
  const int blocks_per_row = ncols_x / QK8_0;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  float gate_sum[ncols_dst] = {};
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      // The last wave may contain fewer than eight inputs. Its inactive
      // columns reuse a valid row; their results are never stored.
      const int token =
          ragged ? min(first_token + j, int(valid_tokens) - 1) : first_token + j;
      sum[j] += vec_dot_q8_0_q8_1(
          weights, input + token * stride_col_y + kbx,
          row_offset + kbx, kqs);
      if constexpr (has_gate) {
        gate_sum[j] += vec_dot_q8_0_q8_1(gate, input + j * stride_col_y + kbx,
                                         row_offset + kbx, kqs);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = warp_reduce_sum<32>(sum[j]);
    if constexpr (has_gate)
      gate_sum[j] = warp_reduce_sum<32>(gate_sum[j]);
    if (lane == 0 && (token_waves == 1 || first_token + j < valid_tokens)) {
      float value = sum[j];
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_sum[j]);
      output[(first_token + j) * nrows_x + row] = value;
    }
  }
}

// Integer matrix products reuse each Q8 weight across up to 48 inputs.
// Keep four separate K8 sums per wave: merging them into a K32 integer sum
// would change the scalar kernel's rounded products, FMA chain and reduction.
template<int token_tiles, bool ragged>
__launch_bounds__(256) static __global__ void mul_mat_q8_decode_batch(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input, float* __restrict__ output,
    int k, int rows, int input_stride, int tokens) {
  using Int4 = __attribute__((ext_vector_type(4))) int;
  using Int8 = __attribute__((ext_vector_type(8))) int;
  __shared__ float partial[16 * 16 * 32];
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int sub = lane % 16;
  const int half = lane / 16;
  const int first_row = blockIdx.x * 16;
  const int blocks = k / QK8_0;
  float acc[token_tiles][4][8]{};
  for (int kb = wave; kb < blocks; kb += 8) {
    const auto* w = weights + min(first_row + sub, rows - 1) * blocks + kb;
    const float scale = __half2float(w->d);
    float scales[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      scales[i] = __shfl(scale, 2 * i + half, 32);
    Int4 codes[4];
#pragma unroll
    for (int part = 0; part < 4; ++part)
      codes[part] = {get_int_b2(w->qs, 2 * part),
                     get_int_b2(w->qs, 2 * part + 1), 0, 0};
#pragma unroll
    for (int tile = 0; tile < token_tiles; ++tile) {
      const int token = ragged && tile == token_tiles - 1
                            ? min(tile * 16 + sub, tokens - 1)
                            : tile * 16 + sub;
      const auto* x = input + token * input_stride + kb;
      const float x_scale = __low2float(x->ds);
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const Int4 values = {get_int_b4(x->qs, 2 * part),
                              get_int_b4(x->qs, 2 * part + 1), 0, 0};
        Int8 dots{};
        dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, codes[part], true, values, dots, false);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[tile][part][i] =
              __fmaf_rn(x_scale, __fmul_rn(scales[i], float(dots[i])),
                        acc[tile][part][i]);
      }
    }
  }
  // Reuse the 32 KiB transpose for each token tile. One thread reduces each
  // output in the original lane-zero tree, avoiding duplicate wave sums.
#pragma unroll
  for (int tile = 0; tile < token_tiles; ++tile) {
#pragma unroll
    for (int part = 0; part < 4; ++part) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out = sub * 16 + 2 * i + half;
        const int swizzle = (out ^ (out >> 4)) & 31;
        partial[out * 32 + ((wave * 4 + part) ^ swizzle)] = acc[tile][part][i];
      }
    }
    __syncthreads();
    const int out = threadIdx.x;
    const int swizzle = (out ^ (out >> 4)) & 31;
    float sums[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
      sums[i] = partial[out * 32 + (i ^ swizzle)];
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
#pragma unroll
      for (int i = 0; i < delta; ++i)
        sums[i] = __fadd_rn(sums[i], sums[i + delta]);
    }
    const int row = first_row + out % 16;
    const int token = tile * 16 + out / 16;
    if (row < rows && (!ragged || token < tokens))
      output[token * rows + row] = sums[0];
    __syncthreads();
  }
}



// The 320-row HC down projection has too few waves to hide its long K
// loads. Fetch two iterations together, retaining the MMVQ sum order.
template<int tokens, bool grouped = false>
__launch_bounds__(32) __global__ static void qfn_q8_hc_down_kernel(
        const block_q8_0* __restrict__ weights,
        const block_q8_1* __restrict__ input, float* __restrict__ output) {
    constexpr int blocks = 10240 / QK8_0;
    constexpr int prefetch = 2;
    if constexpr (grouped) {
        input += size_t(blockIdx.y) * tokens * blocks;
        output += size_t(blockIdx.y) * tokens * 320;
    }
    const int lane = threadIdx.x;
    const int part = (lane & 3) * 2;
    float sum[tokens] = {};
    for (int first = lane / 4; first < blocks; first += 8 * prefetch) {
        int v[prefetch][2], u[prefetch][tokens][2];
        half dw[prefetch], dx[prefetch][tokens];
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
            const int kb = first + 8 * j;
            const auto& w = weights[blockIdx.x * blocks + kb];
            dw[j] = w.d;
#pragma unroll
            for (int i = 0; i < 2; ++i)
                v[j][i] = get_int_b2(w.qs, part + i);
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                const auto& x = input[t * blocks + kb];
                dx[j][t] = __low2half(x.ds);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    u[j][t][i] = get_int_b4(x.qs, part + i);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < prefetch; ++j) {
#pragma unroll
            for (int t = 0; t < tokens; ++t) {
                int dot = ggml_hip_dp4a(v[j][0], u[j][t][0], 0);
                dot = ggml_hip_dp4a(v[j][1], u[j][t][1], dot);
                if constexpr (tokens == 1) {
                    const float scale =
                        __fmul_rn(__half2float(dw[j]), __half2float(dx[j][t]));
                    const float product = __fmul_rn(scale, static_cast<float>(dot));
                    sum[t] = __fadd_rn(sum[t], product);
                } else {
                    // Preserve the batched MMVQ weight-dot rounding and
                    // input-scale FMA; reassociating the scales changes logits.
                    const float product =
                        __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
                    sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        sum[t] = warp_reduce_sum<32>(sum[t]);
        if (lane == 0) output[t * 320 + blockIdx.x] = sum[t];
    }
}



__launch_bounds__(HIP_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const float * __restrict__ x, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const uint32_t ne1, const uint3 ne2) {
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3*ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    const float xi = i0 < ne00 ? x[i03*s03 + i02*s02 + i01*s01 + i00] : 0.0f;
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, sum);
}
}

namespace lie::qwen_hip::vector {
template <int tokens>
static void launch_q8(const void* weights, const void* gate, const block_q8_1* input,
                      float* output, int k, int rows, int input_stride, hipStream_t stream,const lie_qwen_vector_plan& plan) {
    if (gate) {
        mul_mat_vec_q8<tokens, true><<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
            weights, gate, input, output, k, rows, input_stride);
    } else {
        mul_mat_vec_q8<tokens, false><<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
            weights, nullptr, input, output, k, rows, input_stride);
    }
}

template<int waves>
static void launch_q8_batch(const void* weights, const block_q8_1* input,
                            float* output, int k, int rows, int tokens,
                            int input_stride, hipStream_t stream,const lie_qwen_vector_plan& plan) {
  if (plan.ragged) {
    mul_mat_vec_q8<8, false, waves, true><<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
        weights, nullptr, input, output, k, rows, input_stride, tokens);
  } else {
    mul_mat_vec_q8<8, false, waves><<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
        weights, nullptr, input, output, k, rows, input_stride, tokens);
  }
}

template<int token_tiles>
static void launch_q8_matrix(const void* weights, const block_q8_1* input,
                             float* output, int k, int rows, int tokens,
                             int input_stride, hipStream_t stream,const lie_qwen_vector_plan& plan) {
  if (!plan.ragged)
    mul_mat_q8_decode_batch<token_tiles, false>
        <<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
  else
    mul_mat_q8_decode_batch<token_tiles, true>
        <<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
            static_cast<const block_q8_0*>(weights), input, output, k, rows,
            input_stride, tokens);
}


}
extern "C" bool lie_hip_qwen_quantize_q8_1_enqueue(const float* input,void* output,
    const lie_qwen_q8_1_view* view,void* queue) {
  lie_qwen_q8_1_plan p{};
  if(!input||!output||!lie_qwen_q8_1_plan_make(view,&p))return false;
  using namespace lie::qwen_hip::vector;
  const auto& v=p.view;
  quantize_q8_1<<<dim3(p.grid_x,p.grid_y,p.grid_z),p.threads,0,static_cast<hipStream_t>(queue)>>>(
    input,output,v.columns,v.stride_row,v.stride_plane,v.stride_group,v.padded_columns,v.rows,
    make_uint3(p.fastdiv[0],p.fastdiv[1],p.fastdiv[2]));
  return true;
}
extern "C" int lie_hip_qwen_quantize_q8_1(const float* input,void* output,
    size_t rows,size_t k,void* queue) {
  lie_qwen_q8_1_plan p{};
  if(!input||!output||!lie_qwen_q8_1_contiguous(rows,k,&p)||
     !lie_hip_qwen_quantize_q8_1_enqueue(input,output,&p.view,queue))return -1;
  return hipGetLastError()==hipSuccess?0:-2;
}
extern "C" int lie_hip_qwen_q8_vector(const void* weights,const void* gate,
    const void* input,float* output,size_t m,size_t rows,size_t k,void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||!lie_qwen_vector_plan_make(rows,m,k,gate!=nullptr,&p))return -1;
  using namespace lie::qwen_hip::vector;
  const auto stream=static_cast<hipStream_t>(queue);
  const auto* x=static_cast<const block_q8_1*>(input);
  switch(p.route) {
    case LIE_QWEN_VECTOR_SINGLE:
#define LIE_VECTOR_CASE(n) case n:launch_q8<n>(weights,gate,x,output,k,m,p.input_stride,stream,p);break
      switch(p.specialization){LIE_VECTOR_CASE(1);LIE_VECTOR_CASE(2);LIE_VECTOR_CASE(3);LIE_VECTOR_CASE(4);LIE_VECTOR_CASE(5);LIE_VECTOR_CASE(6);LIE_VECTOR_CASE(7);LIE_VECTOR_CASE(8);default:return -1;}
#undef LIE_VECTOR_CASE
      break;
    case LIE_QWEN_VECTOR_BATCH:
#define LIE_VECTOR_CASE(n) case n:launch_q8_batch<n>(weights,x,output,k,m,rows,p.input_stride,stream,p);break
      switch(p.specialization){LIE_VECTOR_CASE(2);LIE_VECTOR_CASE(3);LIE_VECTOR_CASE(4);default:return -1;}
#undef LIE_VECTOR_CASE
      break;
    case LIE_QWEN_VECTOR_MATRIX:
#define LIE_VECTOR_CASE(n) case n:launch_q8_matrix<n>(weights,x,output,k,m,rows,p.input_stride,stream,p);break
      switch(p.specialization){LIE_VECTOR_CASE(1);LIE_VECTOR_CASE(2);LIE_VECTOR_CASE(3);default:return -1;}
#undef LIE_VECTOR_CASE
      break;
    case LIE_QWEN_VECTOR_HC:
#define LIE_VECTOR_CASE(n) case n:qfn_q8_hc_down_kernel<n><<<dim3(p.grid_x,p.grid_y),p.threads,0,stream>>>(static_cast<const block_q8_0*>(weights),x,output);break
      switch(p.specialization){LIE_VECTOR_CASE(1);LIE_VECTOR_CASE(2);LIE_VECTOR_CASE(3);LIE_VECTOR_CASE(4);LIE_VECTOR_CASE(5);LIE_VECTOR_CASE(6);LIE_VECTOR_CASE(7);LIE_VECTOR_CASE(8);default:return -1;}
#undef LIE_VECTOR_CASE
      break;
    case LIE_QWEN_VECTOR_HC_GROUPED:
      qfn_q8_hc_down_kernel<8,true><<<dim3(p.grid_x,p.grid_y),p.threads,0,stream>>>(static_cast<const block_q8_0*>(weights),x,output);break;
    default:return -1;
  }
  return hipGetLastError()==hipSuccess?0:-3;
}
