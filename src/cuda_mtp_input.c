/* SPDX-License-Identifier: MIT */
/* Original qwen4_exp/cuda/mtp.py mtp_compute input order, frozen17c73e18.
 * TensorFold MIT notice retained in third_party/TensorFold-LICENSE. */
#include "lie/cuda_mtp_input.h"
lie_status lie_cuda_mtp_input_enqueue(const lie_cuda_mtp_input_args *a,lie_error *e) {
    lie_status s=lie_cuda_mtp_input_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_embedding_enqueue(&a->embedding,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<2;++i) {
        s=lie_cuda_rmsnorm_enqueue(a->norm+i,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qmm_guarded_enqueue_summed(a->fc+i,a->norm[i].status,e);if(s!=LIE_OK)return s;
    }
    return lie_cuda_stream_add_enqueue(&a->add,e);
}
