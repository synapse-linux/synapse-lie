// SPDX-License-Identifier: MIT
// Original host launch functions; device submission replaced by record calls.
#ifndef LIE_QWEN_MOE_VECTOR_REFERENCE_HPP
#define LIE_QWEN_MOE_VECTOR_REFERENCE_HPP
#include "qwen_moe_vector_recorder.hpp"
namespace lie::moe_vector_reference {
#define GGML_ASSERT(x) do {if(!(x))throw std::runtime_error("invalid original vector shape");}while(false)
#define GGML_ABORT(x) throw std::runtime_error(x)
void mul_mat_vec_moe_batch_wave64(const void* gate, const void* up,
                                 const block_q8_1* input, const int32_t* groups,
                                 float* output, int k, int rows,
                                 int experts_used, int input_stride,
                                 hipStream_t stream) {
  const dim3 grid((rows + 1) / 2, 32);
  ((void)(stream),record(mul_mat_vec_moe_batch<false>,grid,64,
      gate, up, input, groups, output, k, rows, experts_used, input_stride));
  ((void)(stream),record(mul_mat_vec_moe_batch<true>,grid,64,
      gate, up, input, groups, output, k, rows, experts_used, input_stride));
}
template<ggml_type type, int tokens = 2>
static void launch_moe_grouped(const void* gate, const void* up,
                               const block_q8_1* input, const int32_t* groups,
                               float* output, int k, int rows, int n_tokens,
                               int experts_used, int input_stride,
                               hipStream_t stream) {
  if (n_tokens == tokens) {
    ((void)(stream),record(mul_mat_vec_moe_grouped<type, tokens>,dim3((rows + 1) / 2, tokens * experts_used),64,
            gate, up, input, groups, output, k, rows, experts_used,
            input_stride));
    if constexpr (type == GGML_TYPE_Q4_K && tokens >= 3) {
      ((void)(stream),record(mul_mat_vec_moe_grouped<type, tokens, true>,dim3((rows + 1) / 2, tokens * experts_used),64,
              gate, up, input, groups, output, k, rows, experts_used,
              input_stride));
    }
  } else if constexpr (tokens < MMVQ_MAX_BATCH_SIZE) {
    launch_moe_grouped<type, tokens + 1>(gate, up, input, groups, output, k,
                                         rows, n_tokens, experts_used,
                                         input_stride, stream);
  } else {
    GGML_ABORT("invalid gated vector batch width");
  }
}

// Dense launch selection is owned C17; routed kernels below remain.

template<ggml_type type, int rows_per_wave = 2>
static void launch_moe(const void* weights, const block_q8_1* input,
                       const int32_t* ids, float* output, int k, int rows,
                       int tokens, int experts_used, int input_stride,
                       hipStream_t stream) {
  GGML_ASSERT(k % ggml_blck_size(type) == 0 && rows > 0);
  GGML_ASSERT(tokens > 0);
  const int block_tokens = std::min(tokens, mmvq_moe_max_batch(type));
  const int row_stride = k / ggml_blck_size(type);
  ((void)(stream),record(mul_mat_vec_q_moe<type, rows_per_wave>,dim3((rows + rows_per_wave - 1) / rows_per_wave, experts_used,
              (tokens + block_tokens - 1) / block_tokens),dim3(32, block_tokens),
          weights, input, ids, output, k, rows, row_stride, input_stride,
          rows * experts_used, rows * row_stride, rows, tokens, experts_used));
}

void mul_mat_vec_moe_dispatch(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids, float* output,
                             int k, int rows, int tokens, int experts_used,
                             int input_stride, hipStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q5_1:
          // Down projection slots have independent inputs. Wider row tiles
          // reuse each short input without changing its dot-product sum.
          if (k == 640 && experts_used == 1 && tokens > 1) {
            if (tokens > 20) {
              launch_moe<GGML_TYPE_Q5_1, 8>(
                  weights, input, ids, output, k, rows, tokens, experts_used,
                  input_stride, stream);
            } else {
              launch_moe<GGML_TYPE_Q5_1, 4>(
                  weights, input, ids, output, k, rows, tokens, experts_used,
                  input_stride, stream);
            }
            break;
          }
            launch_moe<GGML_TYPE_Q5_1>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
          // Down projection slots have independent inputs. Four rows reuse
          // each short input across more weights without changing its sum.
          if (k == 640 && experts_used == 1 && tokens > 1) {
            launch_moe<GGML_TYPE_Q8_0, 4>(weights, input, ids, output, k, rows,
                                          tokens, experts_used, input_stride,
                                          stream);
            break;
          }
            launch_moe<GGML_TYPE_Q8_0>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            launch_moe<GGML_TYPE_Q4_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            launch_moe<GGML_TYPE_Q5_K>(weights, input, ids, output, k, rows, tokens,
                                          experts_used, input_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            launch_moe<GGML_TYPE_IQ2_XXS>(weights, input, ids, output, k, rows,
                                         tokens, experts_used, input_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            launch_moe<GGML_TYPE_Q2_K>(weights, input, ids, output, k, rows,
                                      tokens, experts_used, input_stride, stream);
            break;
        default: GGML_ABORT("unsupported vector weight format");
    }
}

void mul_mat_vec_moe_gated(const void* gate, const void* up, ggml_type type,
                           const block_q8_1* input, const int32_t* ids,
                           int32_t* groups, float* output, int k, int rows,
                           int tokens, int experts_used, int input_stride,
                           hipStream_t stream) {
  GGML_ASSERT(tokens > 0 && tokens <= MMVQ_MAX_ROUTED_BATCH);
  if (tokens > MMVQ_MAX_BATCH_SIZE) {
    GGML_ASSERT(type == GGML_TYPE_Q4_K && groups && experts_used <= 32);
    ((void)(stream),record(group_moe_batch,(tokens * experts_used + 127) / 128,128,
        ids, groups, tokens, experts_used));
    mul_mat_vec_moe_batch_wave64(gate, up, input, groups, output, k, rows,
                                 experts_used, input_stride, stream);
    return;
  }
  if (tokens > 1) {
    GGML_ASSERT(groups && experts_used <= 32);
    ((void)(stream),record(group_moe_slots,(tokens * experts_used + 127) / 128,128,
        ids, groups, tokens, experts_used));
    if (type == GGML_TYPE_Q4_K) {
      launch_moe_grouped<GGML_TYPE_Q4_K>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    } else if (type == GGML_TYPE_Q8_0) {
      launch_moe_grouped<GGML_TYPE_Q8_0>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    } else if (type == GGML_TYPE_IQ2_XXS) {
      launch_moe_grouped<GGML_TYPE_IQ2_XXS>(gate, up, input, groups, output, k,
                                          rows, tokens, experts_used,
                                          input_stride, stream);
    } else {
      GGML_ASSERT(type == GGML_TYPE_Q5_K);
      launch_moe_grouped<GGML_TYPE_Q5_K>(gate, up, input, groups, output, k,
                                         rows, tokens, experts_used,
                                         input_stride, stream);
    }
    return;
  }
  const int row_stride = k / ggml_blck_size(type);
  const dim3 grid((rows + 1) / 2, experts_used);
  const dim3 block(32, 2);
  if (type == GGML_TYPE_Q4_K) {
    ((void)(stream),record(mul_mat_vec_q_moe<GGML_TYPE_Q4_K, 2, true>,grid,block,
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up));
  } else if (type == GGML_TYPE_Q8_0) {
    ((void)(stream),record(mul_mat_vec_q_moe<GGML_TYPE_Q8_0, 2, true>,grid,block,
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up));
  } else if (type == GGML_TYPE_IQ2_XXS) {
    ((void)(stream),record(mul_mat_vec_q_moe<GGML_TYPE_IQ2_XXS, 2, true>,grid,block,
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up));
  } else {
    GGML_ASSERT(type == GGML_TYPE_Q5_K);
    ((void)(stream),record(mul_mat_vec_q_moe<GGML_TYPE_Q5_K, 2, true>,grid,block,
        gate, input, ids, output, k, rows, row_stride, input_stride,
        rows * experts_used, rows * row_stride, rows, 1, experts_used, up));
  }
}


void fixed_q2(const void* weights,const void* input,const int32_t* ids,float* out,hipStream_t stream){
constexpr int slots=10,physical_k=768,rows=2560,padded_k=1024,QK8_1=32;
  ((void)(stream),record(Q2DownRowsKernel<GGML_TYPE_Q2_K, 4>,dim3(rows / 4, 1, 2),dim3(32, 8),
          weights, input, ids, out, physical_k, rows, 3,
          padded_k / QK8_1, rows, rows * 3, rows, slots, 1));
}

#undef GGML_ASSERT
#undef GGML_ABORT
}
#endif
