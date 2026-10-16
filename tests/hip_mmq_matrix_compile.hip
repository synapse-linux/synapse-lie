// SPDX-License-Identifier: MIT
// Compiler-only MMQ instantiations; never called or launched.
#define MMQ_ITER_K 777
#define WARP_SIZE 555
#include "mmq_matrix.hpp"
#if MMQ_ITER_K != 777 || WARP_SIZE != 555
#error "MMQ numerical owner leaked private macros"
#endif
#undef MMQ_ITER_K
#undef WARP_SIZE
namespace mmq=lie::hip_mmq;
void lie_mmq_compile_0() {
 auto volatile main_kernel=&mmq::mul_mat_q<mmq::GGML_TYPE_Q2_K,32,true,false,false,false>;
 auto volatile fixup_kernel=&mmq::mul_mat_q_stream_k_fixup<mmq::GGML_TYPE_Q2_K,32,true>;
 (void)main_kernel;(void)fixup_kernel;
}
void lie_mmq_compile_1() {
 auto volatile main_kernel=&mmq::mul_mat_q<mmq::GGML_TYPE_IQ2_XXS,80,true,false,false,false>;
 auto volatile fixup_kernel=&mmq::mul_mat_q_stream_k_fixup<mmq::GGML_TYPE_IQ2_XXS,80,true>;
 (void)main_kernel;(void)fixup_kernel;
}
void lie_mmq_compile_2() {
 auto volatile main_kernel=&mmq::mul_mat_q<mmq::GGML_TYPE_IQ2_XXS,32,true,false,true,false>;
 auto volatile fixup_kernel=&mmq::mul_mat_q_stream_k_fixup<mmq::GGML_TYPE_IQ2_XXS,32,true>;
 (void)main_kernel;(void)fixup_kernel;
}
void lie_mmq_compile_3() {
 auto volatile main_kernel=&mmq::mul_mat_q<mmq::GGML_TYPE_Q8_0,64,true,true,false,false>;
 auto volatile fixup_kernel=&mmq::mul_mat_q_stream_k_fixup<mmq::GGML_TYPE_Q8_0,64,true>;
 (void)main_kernel;(void)fixup_kernel;
}
void lie_mmq_compile_4() {
 auto volatile main_kernel=&mmq::mul_mat_q<mmq::GGML_TYPE_Q4_K,32,true,false,false,true>;
 auto volatile fixup_kernel=&mmq::mul_mat_q_stream_k_fixup<mmq::GGML_TYPE_Q4_K,32,true>;
 (void)main_kernel;(void)fixup_kernel;
}
void lie_mmq_compile_5() {
 auto volatile main_kernel=&mmq::mul_mat_q<mmq::GGML_TYPE_Q4_K,32,true,false,false,false>;
 auto volatile fixup_kernel=&mmq::mul_mat_q_stream_k_fixup<mmq::GGML_TYPE_Q4_K,32,true>;
 (void)main_kernel;(void)fixup_kernel;
}
void lie_mmq_compile_6() {
 auto volatile main_kernel=&mmq::mul_mat_q<mmq::GGML_TYPE_Q5_1,64,false,false,false,false>;
 auto volatile fixup_kernel=&mmq::mul_mat_q_stream_k_fixup<mmq::GGML_TYPE_Q5_1,64,false>;
 (void)main_kernel;(void)fixup_kernel;
}
void lie_mmq_compile_7() {
 auto volatile main_kernel=&mmq::mul_mat_q<mmq::GGML_TYPE_Q5_K,64,true,false,false,false>;
 auto volatile fixup_kernel=&mmq::mul_mat_q_stream_k_fixup<mmq::GGML_TYPE_Q5_K,64,true>;
 (void)main_kernel;(void)fixup_kernel;
}
