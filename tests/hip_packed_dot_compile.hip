// SPDX-License-Identifier: MIT
// Compiler-only instantiation of raw packed operations; no device launch.
#define QK_K 777
#define QI8_0 999
#include "packed_dot.hpp"
#if QK_K != 777 || QI8_0 != 999
#error "Packed dot header leaked its format macros"
#endif
#ifdef FAST_FP16_AVAILABLE
#error "Packed dot header leaked its rounding selection macro"
#endif
namespace dot = lie::hip_quantized;
__global__ void lie_packed_dot_compile(float *out, const int *v, const int *u,
                                     const half2 *h, const float *f,
                                     const uint8_t *sc) {
    float sum = dot::vec_dot_q4_0_q8_1_impl<2>(v, u, f[0], h[0]);
    sum += dot::vec_dot_q4_1_q8_1_impl<2>(v, u, h[0], h[1]);
    sum += dot::vec_dot_q5_0_q8_1_impl<2>(v, v + 8, u, f[0], h[0]);
    sum += dot::vec_dot_q5_1_q8_1_impl<2>(v, v + 8, u, h[0], h[1]);
    sum += dot::vec_dot_q8_0_q8_1_impl<float, 2>(v, u, f[0], f[1]);
    sum += dot::vec_dot_q8_1_q8_1_impl<2>(v, u, h[0], h[1]);
    sum += dot::vec_dot_q8_0_16_q8_1_impl<2>(v, u, f, f[1]);
    sum += dot::vec_dot_q2_K_q8_1_impl_mmvq(v[0], u, sc, h[0], f);
    sum += dot::vec_dot_q2_K_q8_1_impl_mmq<1>(v, u, h, f[0], h);
    sum += dot::vec_dot_q2_K_q8_1_impl_mmq<2>(v, u, h, f[0], h);
    sum += dot::vec_dot_q3_K_q8_1_impl_mmvq(v[0], v[1], u, sc, v[2], f[0], f);
    sum += dot::vec_dot_q3_K_q8_1_impl_mmq(v, u, reinterpret_cast<const int8_t *>(sc), f[0], f[1]);
    sum += dot::vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, sc + 8, h[0], f);
    sum += dot::vec_dot_q4_K_q8_1_impl_mmq(v, u, sc, sc + 8, h[0], h);
    sum += dot::vec_dot_q5_K_q8_1_impl_vmmq(v, v + 8, u, sc, sc + 8, h[0], f);
    sum += dot::vec_dot_q5_K_q8_1_impl_mmq(v, u, sc, sc + 8, h[0], h);
    sum += dot::vec_dot_q6_K_q8_1_impl_mmvq(v[0], v[1], u, reinterpret_cast<const int8_t *>(sc), f[0], f);
    sum += dot::vec_dot_q6_K_q8_1_impl_mmq(v, u, reinterpret_cast<const int8_t *>(sc), f[0], f);
    const int a = dot::get_int_b1(sc, 0) + dot::get_int_b2(sc, 0) + dot::get_int_b4(sc, 0);
    const int2 table = dot::get_int_from_table_16(v[0], reinterpret_cast<const int8_t *>(sc));
    out[threadIdx.x] = sum + a + table.x + table.y + dot::unpack_ksigns(sc[0]);
}
