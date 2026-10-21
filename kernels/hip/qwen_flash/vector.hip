// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 ggml authors; Gufo/Synapse adaptations.
// Unchanged selected Q8 numerical bodies; no upstream runtime/type dependency.
#include "lie/hip_qwen_vector.h"
#include "vector_math.hpp"
#include "q8_native_math.hpp"
namespace lie::qwen_hip::vector {
using namespace vector_math;
using native_q8::ScatterLevels;
using native_q8::scatter_reduce_sum;
constexpr int HIP_QUANTIZE_BLOCK_SIZE=256;
// Select transport at compile time; retain the same butterfly operand order.
template<bool native, int width>
static __device__ __forceinline__ float reduce_sum(float value) {
  if constexpr (native) return native_q8::warp_reduce_sum<width>(value);
  else return vector_math::warp_reduce_sum<width>(value);
}
// Each wave handles up to eight dense inputs for one weight row on gfx1151.
template<int ncols_dst, bool has_gate, int token_waves = 1, bool ragged = false,
         bool scatter = false, bool native = false, int row_waves = 1,
         bool shared_input = false>
__launch_bounds__(32 * token_waves * row_waves, 1) static __global__
    void mul_mat_vec_q8(const void* __restrict__ weights,
                        const void* __restrict__ gate,
                        const block_q8_1* __restrict__ input,
                        float* __restrict__ output, const uint32_t ncols_x,
                        const uint32_t nrows_x, const uint32_t stride_col_y,
                        const uint32_t valid_tokens = ncols_dst) {
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  static_assert(row_waves == 1 || (ncols_dst == 1 && !has_gate &&
                token_waves == 1 && !ragged && !scatter && native));
  const int lane = token_waves * row_waves > 1 ? threadIdx.x % 32 : threadIdx.x;
  const int first_token = token_waves > 1 ? threadIdx.x / 32 * ncols_dst : 0;
  const int row = blockIdx.x * row_waves +
                  (row_waves > 1 ? threadIdx.x / 32 : 0);
  const block_q8_1* consumer_input = input;
  if constexpr (shared_input) {
    static_assert(ncols_dst == 1 && !has_gate && token_waves == 1 &&
                  !ragged && !scatter && native && row_waves == 8);
    // C17 admits only K2560. Copy all code/scale/sum bits without conversion.
    // All256 producer threads reach the barrier, before any row can return.
    __shared__ __attribute__((aligned(16))) std::uint32_t staged[720];
    static_assert(sizeof(staged) == 2880);
    for (unsigned i = threadIdx.x; i < sizeof(staged) / 4; i += 256) {
      std::uint32_t bits;
      __builtin_memcpy(&bits,
                       reinterpret_cast<const unsigned char*>(input) + i * 4, 4);
      __builtin_memcpy(reinterpret_cast<unsigned char*>(staged) + i * 4,
                       &bits, 4);
    }
    __syncthreads();
    consumer_input = reinterpret_cast<const block_q8_1*>(staged);
  }
  // The staged path's uniform barrier precedes this wave-uniform bound.
  if constexpr (row_waves > 1) { if (row >= nrows_x) return; }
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
          weights, consumer_input + token * stride_col_y + kbx,
          row_offset + kbx, kqs);
      if constexpr (has_gate) {
        gate_sum[j] += vec_dot_q8_0_q8_1(gate, consumer_input + j * stride_col_y + kbx,
                                         row_offset + kbx, kqs);
      }
    }
  }
  if constexpr (scatter) {
    static_assert(token_waves == 1 && !ragged);
    constexpr int shift = 5 - ScatterLevels(ncols_dst);
    // Both reductions run on the full wave; only the stores are per lane.
    float value = scatter_reduce_sum(sum, lane);
    float gate_value = 0.0f;
    if constexpr (has_gate)
      gate_value = scatter_reduce_sum(gate_sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < ncols_dst) {
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_value);
      output[token * nrows_x + row] = value;
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = reduce_sum<native,32>(sum[j]);
    if constexpr (has_gate)
      gate_sum[j] = reduce_sum<native,32>(gate_sum[j]);
    if (lane == 0 && (token_waves == 1 || first_token + j < valid_tokens)) {
      float value = sum[j];
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_sum[j]);
      output[(first_token + j) * nrows_x + row] = value;
    }
  }
}

__device__ __forceinline__ float Q8Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

// Register-block independent output rows, not independent input tokens.
// Preserve every row's original K order, two dot4s, d0*integer rounding,
// d1 FMA and complete native32lane reduction. No LDS or inter-wave exchange.
template<int output_rows>
__launch_bounds__(32, 1) static __global__
void mul_mat_vec_q8_register_rows(const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input,float* __restrict__ output,
    const uint32_t ncols_x) {
  static_assert(output_rows==2||output_rows==4);
  constexpr int vdr=VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter=vdr*32/QI8_0;
  const int lane=threadIdx.x;
  const int first_row=blockIdx.x*output_rows;
  const int blocks_per_row=ncols_x/QK8_0;
  const int kqs=vdr*(lane%(QI8_0/vdr));
  float sum[output_rows]{};
  for(int kb=lane/(QI8_0/vdr);kb<blocks_per_row;kb+=blocks_per_iter) {
    int u[vdr];
#pragma unroll
    for(int i=0;i<vdr;++i)u[i]=get_int_b4(input[kb].qs,kqs+i);
    const float input_scale=__half2float(__low2half(input[kb].ds));
#pragma unroll
    for(int r=0;r<output_rows;++r) {
      const block_q8_0* w=weights+(first_row+r)*blocks_per_row+kb;
      int dot=0;
#pragma unroll
      for(int i=0;i<vdr;++i)
        dot=ggml_hip_dp4a(get_int_b2(w->qs,kqs+i),u[i],dot);
      const float product=Q8Materialize(__half2float(w->d)*static_cast<float>(dot));
      sum[r]=Q8Materialize(__builtin_fmaf(product,input_scale,sum[r]));
    }
  }
#pragma unroll
  for(int r=0;r<output_rows;++r) {
    const float value=native_q8::warp_reduce_sum<32>(sum[r]);
    if(lane==0)output[first_row+r]=value;
  }
}

// mul_mat_vec_q8 for one input over a few long rows (the draft block's
// 4-row HC inject, K 10240): a wave is a row's whole latency chain, so each
// lane loads `steps` of its blocks before the first product. The lane's
// blocks, products and order are the one-row kernel's, spelled out as it
// compiles them: d0 * sumi, then one fma with d1 into the sum.
template<int steps>
__launch_bounds__(32, 1) static __global__
    void mul_mat_vec_q8_ahead(const void* __restrict__ weights,
                              const block_q8_1* __restrict__ input,
                              float* __restrict__ output,
                              const uint32_t ncols_x) {
#include "q8_ahead_body.inc"
}


#if defined(LIE_QWEN_Q8_FIXED_K_DIAGNOSTIC) && LIE_QWEN_Q8_FIXED_K_DIAGNOSTIC
// Same ten encoded-load groups and scalar reduction as the selected parent.
// C17 policy restricts the caller to ordinary AR K2560/M16384-or13312.
__launch_bounds__(32, 1) static __global__
void mul_mat_vec_q8_fixed_k(const void* __restrict__ weights,
                          const block_q8_1* __restrict__ input,
                          float* __restrict__ output) {
  constexpr int steps = 10;
  constexpr uint32_t ncols_x = 2560;
#include "q8_ahead_body.inc"
}
#endif

#if (defined(LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) && LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) || \
    (defined(LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC) && LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC)
// Distribute the original ten K groups between two waves, without reducing
// partial floating-point sums. LDS transports each rounded product and scale
// back to its original lane; wave zero performs the original ordered FMA chain.
__launch_bounds__(64, 1) static __global__
void mul_mat_vec_q8_k_cooperative(const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input,float* __restrict__ output) {
  constexpr int steps=10,producers=2,local_steps=steps/producers;
  constexpr int vdr=VDR_Q8_0_Q8_1_MMVQ;
  static_assert(vdr==2 && QI8_0==8);
  constexpr int blocks=2560/QK8_0,blocks_per_iter=vdr*32/QI8_0;
  const int lane=threadIdx.x&31,wave=threadIdx.x>>5;
  const int kqs=vdr*(lane%(QI8_0/vdr));
  __shared__ float products[steps][32];
  __shared__ float scales[steps][32];
  int v[local_steps][vdr],u[local_steps][vdr];
  half dw[local_steps],dx[local_steps];
#pragma unroll
  for(int j=0;j<local_steps;++j){
    const int step=wave+j*producers;
    const int kb=lane/(QI8_0/vdr)+step*blocks_per_iter;
    const auto* w=weights+blockIdx.x*blocks+kb;
    const auto* x=input+kb;
#pragma unroll
    for(int i=0;i<vdr;++i){v[j][i]=get_int_b2(w->qs,kqs+i);u[j][i]=get_int_b4(x->qs,kqs+i);}
    dw[j]=w->d;dx[j]=__low2half(x->ds);
  }
#pragma unroll
  for(int j=0;j<local_steps;++j){
    int dot=0;
#pragma unroll
    for(int i=0;i<vdr;++i)dot=ggml_hip_dp4a(v[j][i],u[j][i],dot);
    const int step=wave+j*producers;
    products[step][lane]=Q8Materialize(__half2float(dw[j])*static_cast<float>(dot));
    scales[step][lane]=__half2float(dx[j]);
  }
  __syncthreads();
  if(wave==0){
    float sum=0.0f;
#pragma unroll
    for(int step=0;step<steps;++step)
      sum=Q8Materialize(__builtin_fmaf(products[step][lane],scales[step][lane],sum));
    sum=native_q8::warp_reduce_sum<32>(sum);
    if(lane==0)output[blockIdx.x]=sum;
  }
}
#endif

// Integer matrix products reuse each Q8 weight across up to 48 inputs.
// Keep four separate K8 sums per wave: merging them into a K32 integer sum
// would change the scalar kernel's rounded products, FMA chain and reduction.
// Grouped tile offsets copied from Gufo a38917ab (MIT); arithmetic unchanged.
template<int token_tiles, bool ragged, bool grouped = false>
__launch_bounds__(256) static __global__ void mul_mat_q8_decode_batch(
    const block_q8_0* __restrict__ weights,
    const block_q8_1* __restrict__ input, float* __restrict__ output,
    int k, int rows, int input_stride, int tokens) {
  if constexpr (grouped) {
    input += std::size_t{blockIdx.y} * token_tiles * 16 * input_stride;
    output += std::size_t{blockIdx.y} * token_tiles * 16 * rows;
  }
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
template<int tokens, bool grouped = false, bool native = false>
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
        sum[t] = reduce_sum<native,32>(sum[t]);
        if (lane == 0) output[t * 320 + blockIdx.x] = sum[t];
    }
}



template<bool native>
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
    sum  = reduce_sum<native,QK8_1>(sum);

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
template <int tokens, bool native>
static void launch_q8(const void* weights, const void* gate, const block_q8_1* input,
                      float* output, int k, int rows, int input_stride, hipStream_t stream,const lie_qwen_vector_plan& plan) {
    if (plan.route == LIE_QWEN_VECTOR_SCATTER) {
        if (gate)
            mul_mat_vec_q8<tokens,true,1,false,true><<<dim3(plan.grid_x,plan.grid_y),plan.threads,0,stream>>>(
                weights,gate,input,output,k,rows,input_stride);
        else
            mul_mat_vec_q8<tokens,false,1,false,true><<<dim3(plan.grid_x,plan.grid_y),plan.threads,0,stream>>>(
                weights,nullptr,input,output,k,rows,input_stride);
    } else if (gate) {
        mul_mat_vec_q8<tokens, true,1,false,false,native><<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
            weights, gate, input, output, k, rows, input_stride);
    } else {
        mul_mat_vec_q8<tokens, false,1,false,false,native><<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
            weights, nullptr, input, output, k, rows, input_stride);
    }
}

template<int waves, bool native>
static void launch_q8_batch(const void* weights, const block_q8_1* input,
                            float* output, int k, int rows, int tokens,
                            int input_stride, hipStream_t stream,const lie_qwen_vector_plan& plan) {
  if (plan.ragged) {
    mul_mat_vec_q8<8, false, waves, true,false,native><<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
        weights, nullptr, input, output, k, rows, input_stride, tokens);
  } else {
    mul_mat_vec_q8<8, false, waves,false,false,native><<<dim3(plan.grid_x,plan.grid_y), plan.threads, 0, stream>>>(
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
template<bool native>
static bool quantize_enqueue(const float* input,void* output,
    const lie_qwen_q8_1_view* view,void* queue) {
  lie_qwen_q8_1_plan p{};
  if(!input||!output||!lie_qwen_q8_1_plan_make(view,&p))return false;
  using namespace lie::qwen_hip::vector;
  const auto& v=p.view;
  quantize_q8_1<native><<<dim3(p.grid_x,p.grid_y,p.grid_z),p.threads,0,static_cast<hipStream_t>(queue)>>>(
    input,output,v.columns,v.stride_row,v.stride_plane,v.stride_group,v.padded_columns,v.rows,
    make_uint3(p.fastdiv[0],p.fastdiv[1],p.fastdiv[2]));
  return true;
}
extern "C" bool lie_hip_qwen_quantize_q8_1_enqueue(const float* input,void* output,
    const lie_qwen_q8_1_view* view,void* queue) {
  return quantize_enqueue<false>(input,output,view,queue);
}
extern "C" bool lie_hip_qwen_quantize_q8_1_native_enqueue(const float* input,void* output,
    const lie_qwen_q8_1_view* view,void* queue) {
  return quantize_enqueue<true>(input,output,view,queue);
}
extern "C" int lie_hip_qwen_quantize_q8_1_native(const float* input,void* output,
    size_t rows,size_t k,void* queue) {
  lie_qwen_q8_1_plan p{};
  if(!input||!output||!lie_qwen_q8_1_contiguous(rows,k,&p)||
     !lie_hip_qwen_quantize_q8_1_native_enqueue(input,output,&p.view,queue))return -1;
  return hipGetLastError()==hipSuccess?0:-2;
}
extern "C" int lie_hip_qwen_quantize_q8_1(const float* input,void* output,
    size_t rows,size_t k,void* queue) {
  lie_qwen_q8_1_plan p{};
  if(!input||!output||!lie_qwen_q8_1_contiguous(rows,k,&p)||
     !lie_hip_qwen_quantize_q8_1_enqueue(input,output,&p.view,queue))return -1;
  return hipGetLastError()==hipSuccess?0:-2;
}
template<bool native>
static int q8_vector_enqueue(const void* weights,const void* gate,
    const void* input,float* output,size_t m,size_t rows,size_t k,void* queue,
    const lie_qwen_vector_plan& p) {
  using namespace lie::qwen_hip::vector;
  const auto stream=static_cast<hipStream_t>(queue);
  const auto* x=static_cast<const block_q8_1*>(input);
  switch(p.route) {
    case LIE_QWEN_VECTOR_SINGLE:
    case LIE_QWEN_VECTOR_SCATTER:
#define LIE_VECTOR_CASE(n) case n:launch_q8<n,native>(weights,gate,x,output,k,m,p.input_stride,stream,p);break
      switch(p.specialization){LIE_VECTOR_CASE(1);LIE_VECTOR_CASE(2);LIE_VECTOR_CASE(3);LIE_VECTOR_CASE(4);LIE_VECTOR_CASE(5);LIE_VECTOR_CASE(6);LIE_VECTOR_CASE(7);LIE_VECTOR_CASE(8);default:return -1;}
#undef LIE_VECTOR_CASE
      break;
    case LIE_QWEN_VECTOR_ROW_WAVES:
      if constexpr (!native) return -1;
      else {
#define LIE_ROW_WAVES_CASE(w) case w:mul_mat_vec_q8<1,false,1,false,false,true,w><<<p.grid_x,p.threads,0,stream>>>(weights,nullptr,x,output,k,m,p.input_stride);break
        switch(p.specialization){LIE_ROW_WAVES_CASE(4);LIE_ROW_WAVES_CASE(8);default:return -1;}
#undef LIE_ROW_WAVES_CASE
      }
      break;
    case LIE_QWEN_VECTOR_SHARED_INPUT:
      if constexpr (!native) return -1;
      else {
        if(p.specialization != 8)return -1;
        mul_mat_vec_q8<1,false,1,false,false,true,8,true>
            <<<p.grid_x,p.threads,0,stream>>>(weights,nullptr,x,output,k,m,p.input_stride);
      }
      break;
    case LIE_QWEN_VECTOR_REGISTER_ROWS:
      if constexpr (!native) return -1;
      else {
#define LIE_REGISTER_ROWS_CASE(r) case r:mul_mat_vec_q8_register_rows<r><<<p.grid_x,p.threads,0,stream>>>(static_cast<const block_q8_0*>(weights),x,output,k);break
        switch(p.specialization){LIE_REGISTER_ROWS_CASE(2);LIE_REGISTER_ROWS_CASE(4);default:return -1;}
#undef LIE_REGISTER_ROWS_CASE
      }
      break;
    case LIE_QWEN_VECTOR_LOOKAHEAD:
      if constexpr (!native) return -1;
      else {
#define LIE_LOOKAHEAD_CASE(s) case s:mul_mat_vec_q8_ahead<s><<<p.grid_x,p.threads,0,stream>>>(weights,x,output,k);break
        switch(p.specialization){LIE_LOOKAHEAD_CASE(2);LIE_LOOKAHEAD_CASE(10);default:return -1;}
#undef LIE_LOOKAHEAD_CASE
      }
      break;
    case LIE_QWEN_VECTOR_AHEAD:
      mul_mat_vec_q8_ahead<20><<<p.grid_x,p.threads,0,stream>>>(weights,x,output,k);break;
    case LIE_QWEN_VECTOR_BATCH:
#define LIE_VECTOR_CASE(n) case n:launch_q8_batch<n,native>(weights,x,output,k,m,rows,p.input_stride,stream,p);break
      switch(p.specialization){LIE_VECTOR_CASE(2);LIE_VECTOR_CASE(3);LIE_VECTOR_CASE(4);default:return -1;}
#undef LIE_VECTOR_CASE
      break;
    case LIE_QWEN_VECTOR_MATRIX:
#define LIE_VECTOR_CASE(n) case n:launch_q8_matrix<n>(weights,x,output,k,m,rows,p.input_stride,stream,p);break
      switch(p.specialization){LIE_VECTOR_CASE(1);LIE_VECTOR_CASE(2);LIE_VECTOR_CASE(3);default:return -1;}
#undef LIE_VECTOR_CASE
      break;
    case LIE_QWEN_VECTOR_HC:
#define LIE_VECTOR_CASE(n) case n:qfn_q8_hc_down_kernel<n,false,native><<<dim3(p.grid_x,p.grid_y),p.threads,0,stream>>>(static_cast<const block_q8_0*>(weights),x,output);break
      switch(p.specialization){LIE_VECTOR_CASE(1);LIE_VECTOR_CASE(2);LIE_VECTOR_CASE(3);LIE_VECTOR_CASE(4);LIE_VECTOR_CASE(5);LIE_VECTOR_CASE(6);LIE_VECTOR_CASE(7);LIE_VECTOR_CASE(8);default:return -1;}
#undef LIE_VECTOR_CASE
      break;
    case LIE_QWEN_VECTOR_HC_GROUPED:
      qfn_q8_hc_down_kernel<8,true,native><<<dim3(p.grid_x,p.grid_y),p.threads,0,stream>>>(static_cast<const block_q8_0*>(weights),x,output);break;
    case LIE_QWEN_VECTOR_MATRIX_GROUPED:
      mul_mat_q8_decode_batch<2,false,true><<<dim3(p.grid_x,p.grid_y),p.threads,0,stream>>>(
          static_cast<const block_q8_0*>(weights),x,output,k,m,p.input_stride,32);break;
    default:return -1;
  }
  return hipGetLastError()==hipSuccess?0:-3;
}
extern "C" int lie_hip_qwen_q8_vector(const void* weights,const void* gate,
    const void* input,float* output,size_t m,size_t rows,size_t k,void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||!lie_qwen_vector_plan_make(rows,m,k,gate!=nullptr,&p))return -1;
  return q8_vector_enqueue<false>(weights,gate,input,output,m,rows,k,queue,p);
}
extern "C" int lie_hip_qwen_q8_vector_cache(const void* weights,const void* gate,
    const void* input,float* output,size_t m,size_t rows,size_t k,void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||!lie_qwen_vector_cache_plan_make(rows,m,k,gate!=nullptr,&p))return -1;
  return q8_vector_enqueue<false>(weights,gate,input,output,m,rows,k,queue,p);
}

extern "C" int lie_hip_qwen_q8_vector_native(const void* weights,const void* gate,
    const void* input,float* output,size_t m,size_t rows,size_t k,void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||!lie_qwen_vector_native_plan_make(rows,m,k,gate!=nullptr,&p))return -1;
  return q8_vector_enqueue<true>(weights,gate,input,output,m,rows,k,queue,p);
}

extern "C" int lie_hip_qwen_q8_vector_row_waves(const void* weights,
    const void* input,float* output,const lie_qwen_dense_request* request,
    uint32_t waves,void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||reinterpret_cast<uintptr_t>(weights)%2||
     reinterpret_cast<uintptr_t>(input)%4||reinterpret_cast<uintptr_t>(output)%4||
     !lie_qwen_vector_row_waves_plan_make(request,waves,&p))return -1;
  return q8_vector_enqueue<true>(weights,nullptr,input,output,request->m,
      request->rows,request->k,queue,p);
}

extern "C" int lie_hip_qwen_q8_vector_lookahead(const void* weights,
    const void* input,float* output,const lie_qwen_dense_request* request,
    uint32_t steps,void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||reinterpret_cast<uintptr_t>(weights)%2||
     reinterpret_cast<uintptr_t>(input)%4||reinterpret_cast<uintptr_t>(output)%4||
     !lie_qwen_vector_lookahead_plan_make(request,steps,&p))return -1;
  return q8_vector_enqueue<true>(weights,nullptr,input,output,request->m,
      request->rows,request->k,queue,p);
}

#if (defined(LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) && LIE_QWEN_Q8_K_COOPERATIVE_ENABLED) || \
    (defined(LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC) && LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC)
extern "C" int lie_hip_qwen_q8_vector_k_cooperative(const void* weights,
    const void* input,float* output,const lie_qwen_dense_request* request,
    void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||reinterpret_cast<uintptr_t>(weights)%2||
     reinterpret_cast<uintptr_t>(input)%4||reinterpret_cast<uintptr_t>(output)%4||
     !lie_qwen_vector_k_cooperative_plan_make(request,&p))return -1;
  using namespace lie::qwen_hip::vector;
  mul_mat_vec_q8_k_cooperative<<<p.grid_x,p.threads,0,static_cast<hipStream_t>(queue)>>>(
      static_cast<const block_q8_0*>(weights),static_cast<const block_q8_1*>(input),output);
  return hipGetLastError()==hipSuccess?0:-3;
}
#endif

extern "C" int lie_hip_qwen_q8_vector_shared_input(const void* weights,
    const void* input,float* output,const lie_qwen_dense_request* request,
    bool shared,void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||reinterpret_cast<uintptr_t>(weights)%2||
     reinterpret_cast<uintptr_t>(input)%4||reinterpret_cast<uintptr_t>(output)%4||
     !lie_qwen_vector_shared_input_plan_make(request,shared,&p))return -1;
  return q8_vector_enqueue<true>(weights,nullptr,input,output,request->m,
      request->rows,request->k,queue,p);
}

extern "C" int lie_hip_qwen_q8_vector_register_rows(const void* weights,
    const void* input,float* output,const lie_qwen_dense_request* request,
    uint32_t output_rows,void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||reinterpret_cast<uintptr_t>(weights)%2||
     reinterpret_cast<uintptr_t>(input)%4||reinterpret_cast<uintptr_t>(output)%4||
     !lie_qwen_vector_register_rows_plan_make(request,output_rows,&p))return -1;
  return q8_vector_enqueue<true>(weights,nullptr,input,output,request->m,
      request->rows,request->k,queue,p);
}

#if defined(LIE_QWEN_Q8_FIXED_K_DIAGNOSTIC) && LIE_QWEN_Q8_FIXED_K_DIAGNOSTIC
extern "C" int lie_hip_qwen_q8_vector_fixed_k(const void* weights,
    const void* input,float* output,const lie_qwen_dense_request* request,
    void* queue) {
  lie_qwen_vector_plan p{};
  if(!weights||!input||!output||reinterpret_cast<uintptr_t>(weights)%2||
     reinterpret_cast<uintptr_t>(input)%4||reinterpret_cast<uintptr_t>(output)%4||
     !lie_qwen_vector_lookahead_plan_make(request,10,&p))return -1;
  using namespace lie::qwen_hip::vector;
  mul_mat_vec_q8_fixed_k<<<p.grid_x,p.threads,0,static_cast<hipStream_t>(queue)>>>(
      weights,static_cast<const block_q8_1*>(input),output);
  return hipGetLastError()==hipSuccess?0:-3;
}
#endif
