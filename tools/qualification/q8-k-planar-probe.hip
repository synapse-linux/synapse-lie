// SPDX-License-Identifier: MIT
// Independent Gufo f783fedb provenance remains in the shared numerical helpers.
// Private load-layout instance of the selected R161/R165 two-wave Q8 input.
// No production model registration or automatic selector is introduced here.
#include "../../kernels/hip/qwen_flash/vector.hip"
#include "q8-k-planar-probe.h"

namespace lie::qwen_hip::vector {
__launch_bounds__(64,1) static __global__
void mul_mat_vec_q8_k_planar(const int *__restrict__ codes,
    const unsigned short *__restrict__ scale_bits,
    const block_q8_1 *__restrict__ input,float *__restrict__ output) {
#define LIE_QWEN_Q8_K_PLANAR 1
#include "../../kernels/hip/qwen_flash/q8_k_cooperative_body.inc"
#undef LIE_QWEN_Q8_K_PLANAR
}
}

extern "C" int lie_qualify_q8_k_planar(const lie_q8_k_planar_binding *b,
    const lie_qwen_dense_request *request,const lie_qwen_q8_planar_plan *plan,
    void *queue) {
    lie_qwen_vector_plan route{};
    if(!lie_q8_k_planar_bind(b,request,plan,&route))return -1;
    using namespace lie::qwen_hip::vector;
    const auto *scales=reinterpret_cast<const unsigned short *>(
        static_cast<const unsigned char *>(b->mirror)+plan->scales_offset);
    mul_mat_vec_q8_k_planar<<<route.grid_x,route.threads,0,static_cast<hipStream_t>(queue)>>>(
        static_cast<const int *>(b->mirror),scales,
        static_cast<const block_q8_1 *>(b->input),b->output);
    return hipGetLastError()==hipSuccess?0:-3;
}
