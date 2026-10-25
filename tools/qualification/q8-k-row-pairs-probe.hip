// SPDX-License-Identifier: MIT
// Private complete module: unchanged selected vector entries plus one variant.
#include "../../kernels/hip/qwen_flash/vector.hip"
#include "../../kernels/hip/qwen_flash/q8_k_row_pairs.hpp"
#include "q8-k-row-pairs-probe.h"
extern "C" int lie_qualify_q8_k_row_pairs(const lie_q8_k_row_pairs_binding *b,
    const lie_qwen_dense_request *request,void *queue) {
    lie_qwen_vector_plan p{};
    if(!lie_q8_k_row_pairs_bind(b,request,&p))return -1;
    using namespace lie::qwen_hip::vector;
    mul_mat_vec_q8_k_row_pairs<<<p.grid_x,p.threads,0,static_cast<hipStream_t>(queue)>>>(
        static_cast<const block_q8_0*>(b->weights),
        static_cast<const block_q8_1*>(b->input),b->output);
    return hipGetLastError()==hipSuccess?0:-3;
}
