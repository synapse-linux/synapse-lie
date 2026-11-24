// SPDX-License-Identifier: MIT
// Same MIT Gufo/ggml two-wave algorithm, with a lossless delivery adapter.
// Original numerical body remains the single owner; source is composed reversibly.
#if (defined(LIE_QWEN_Q8_K_WEIGHT_BUFFER) && LIE_QWEN_Q8_K_WEIGHT_BUFFER) || \
    (defined(LIE_QWEN_Q8_K_LOCAL_OWNER) && LIE_QWEN_Q8_K_LOCAL_OWNER) || \
    (defined(LIE_QWEN_Q8_K_COMPACT_SCALES) && LIE_QWEN_Q8_K_COMPACT_SCALES) || \
    (defined(LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED) && LIE_QWEN_Q8_K_SCALE_WRITER_HOISTED)
#error "The tile-layout comparison cannot combine another transport axis"
#endif
#include "../../kernels/hip/qwen_flash/vector.hip"
#define LIE_Q8_WEIGHT_TILE_INLINE static __host__ __device__ __forceinline__
#include "lie/qwen_q8_weight_tile.h"
#undef LIE_Q8_WEIGHT_TILE_INLINE

namespace lie::qwen_hip::vector {
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_weight_tile(const unsigned char *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output) {
#define LIE_QWEN_Q8_K_PLANAR 0
#include "q8-weight-tile-body.inc"
#undef LIE_QWEN_Q8_K_PLANAR
}
__launch_bounds__(256) static __global__
void PackQ8WeightTileKernel(const block_q8_0 *__restrict__ source,
    unsigned char *__restrict__ mirror,uint32_t blocks) {
  const uint32_t b=blockIdx.x*blockDim.x+threadIdx.x;
  if (b>=blocks) return;
  unsigned short bits;
  __builtin_memcpy(&bits,&source[b].d,2);
  *reinterpret_cast<unsigned short*>(mirror+lie_q8_weight_tile_scale_byte(b))=bits;
#pragma unroll
  for (unsigned word=0;word<8;++word)
    *reinterpret_cast<unsigned int*>(mirror+lie_q8_weight_tile_code_byte(b,word))=
        static_cast<unsigned int>(get_int_b2(source[b].qs,int(word)));
}
}
#include "../../kernels/hip/qwen_flash/q8_weight_tile_entry.inc"
