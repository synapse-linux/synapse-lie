// SPDX-License-Identifier: MIT
// Compilation only; placeholder operands are never launched or executed.
#define IQ1M_DELTA 777
#define IQ1S_DELTA 777
#define QI3_K 777
#define QI4_0 777
#define QI4_1 777
#define QI5_0 777
#define QI5_1 777
#define QI6_K 777
#define QI8_1 777
#define QK_K 777
#define QR2_K 777
#define QR3_K 777
#define QR4_K 777
#define QR5_K 777
#define QR6_K 777
#define VDR_MXFP4_Q8_1_MMVQ 777
#define VDR_NVFP4_Q8_1_MMVQ 777
#define VDR_Q4_0_Q8_1_MMVQ 777
#define VDR_Q4_1_Q8_1_MMVQ 777
#define VDR_Q5_0_Q8_1_MMVQ 777
#define VDR_Q5_1_Q8_1_MMVQ 777
#define VDR_Q8_0_Q8_1_MMVQ 777
#include "quantized_dot.hpp"
#if IQ1M_DELTA != 777
#error "Shared dot leaked macro IQ1M_DELTA"
#endif
#undef IQ1M_DELTA
#if IQ1S_DELTA != 777
#error "Shared dot leaked macro IQ1S_DELTA"
#endif
#undef IQ1S_DELTA
#if QI3_K != 777
#error "Shared dot leaked macro QI3_K"
#endif
#undef QI3_K
#if QI4_0 != 777
#error "Shared dot leaked macro QI4_0"
#endif
#undef QI4_0
#if QI4_1 != 777
#error "Shared dot leaked macro QI4_1"
#endif
#undef QI4_1
#if QI5_0 != 777
#error "Shared dot leaked macro QI5_0"
#endif
#undef QI5_0
#if QI5_1 != 777
#error "Shared dot leaked macro QI5_1"
#endif
#undef QI5_1
#if QI6_K != 777
#error "Shared dot leaked macro QI6_K"
#endif
#undef QI6_K
#if QI8_1 != 777
#error "Shared dot leaked macro QI8_1"
#endif
#undef QI8_1
#if QK_K != 777
#error "Shared dot leaked macro QK_K"
#endif
#undef QK_K
#if QR2_K != 777
#error "Shared dot leaked macro QR2_K"
#endif
#undef QR2_K
#if QR3_K != 777
#error "Shared dot leaked macro QR3_K"
#endif
#undef QR3_K
#if QR4_K != 777
#error "Shared dot leaked macro QR4_K"
#endif
#undef QR4_K
#if QR5_K != 777
#error "Shared dot leaked macro QR5_K"
#endif
#undef QR5_K
#if QR6_K != 777
#error "Shared dot leaked macro QR6_K"
#endif
#undef QR6_K
#if VDR_MXFP4_Q8_1_MMVQ != 777
#error "Shared dot leaked macro VDR_MXFP4_Q8_1_MMVQ"
#endif
#undef VDR_MXFP4_Q8_1_MMVQ
#if VDR_NVFP4_Q8_1_MMVQ != 777
#error "Shared dot leaked macro VDR_NVFP4_Q8_1_MMVQ"
#endif
#undef VDR_NVFP4_Q8_1_MMVQ
#if VDR_Q4_0_Q8_1_MMVQ != 777
#error "Shared dot leaked macro VDR_Q4_0_Q8_1_MMVQ"
#endif
#undef VDR_Q4_0_Q8_1_MMVQ
#if VDR_Q4_1_Q8_1_MMVQ != 777
#error "Shared dot leaked macro VDR_Q4_1_Q8_1_MMVQ"
#endif
#undef VDR_Q4_1_Q8_1_MMVQ
#if VDR_Q5_0_Q8_1_MMVQ != 777
#error "Shared dot leaked macro VDR_Q5_0_Q8_1_MMVQ"
#endif
#undef VDR_Q5_0_Q8_1_MMVQ
#if VDR_Q5_1_Q8_1_MMVQ != 777
#error "Shared dot leaked macro VDR_Q5_1_Q8_1_MMVQ"
#endif
#undef VDR_Q5_1_Q8_1_MMVQ
#if VDR_Q8_0_Q8_1_MMVQ != 777
#error "Shared dot leaked macro VDR_Q8_0_Q8_1_MMVQ"
#endif
#undef VDR_Q8_0_Q8_1_MMVQ
namespace dot = lie::hip_dot;
__global__ void lie_quantized_dot_compile(float *out, const void *w, const lie::hip_formats::block_q8_1 *x, int block, int slot) {
  float v=0.0f;
  v += dot::vec_dot_mxfp4_q8_1(w,x,block,slot);
  v += dot::vec_dot_nvfp4_q8_1(w,x,block,slot);
  v += dot::vec_dot_q1_0_q8_1(w,x,block,slot);
  v += dot::vec_dot_q4_0_q8_1(w,x,block,slot);
  v += dot::vec_dot_q4_1_q8_1(w,x,block,slot);
  v += dot::vec_dot_q5_0_q8_1(w,x,block,slot);
  v += dot::vec_dot_q5_1_q8_1(w,x,block,slot);
  v += dot::vec_dot_q8_0_q8_1(w,x,block,slot);
  v += dot::vec_dot_q2_K_q8_1(w,x,block,slot);
  v += dot::vec_dot_q3_K_q8_1(w,x,block,slot);
  v += dot::vec_dot_q4_K_q8_1(w,x,block,slot);
  v += dot::vec_dot_q5_K_q8_1(w,x,block,slot);
  v = dot::q5_K_q8_1_accumulate<true>(w,x,block,slot,v);
  v += dot::vec_dot_q6_K_q8_1(w,x,block,slot);
  v += dot::iq2_ordered::vec_dot_iq2_xxs_q8_1(w,x,block,slot);
  v += dot::vec_dot_iq2_xs_q8_1(w,x,block,slot);
  v += dot::vec_dot_iq2_s_q8_1(w,x,block,slot);
  v += dot::vec_dot_iq3_xxs_q8_1(w,x,block,slot);
  v += dot::vec_dot_iq3_s_q8_1(w,x,block,slot);
  v += dot::vec_dot_iq1_s_q8_1(w,x,block,slot);
  v += dot::vec_dot_iq1_m_q8_1(w,x,block,slot);
  v += dot::vec_dot_iq4_nl_q8_1(w,x,block,slot);
  v += dot::vec_dot_iq4_xs_q8_1(w,x,block,slot);
  v += dot::iq2_base::vec_dot_iq2_xxs_q8_1(w,x,block,slot);
  dot::Q4MoeFragment f(w,block,slot);
  out[threadIdx.x]=v+f.Dot(x,slot);
}
