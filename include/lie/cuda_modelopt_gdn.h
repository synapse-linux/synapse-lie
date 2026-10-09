/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_GDN_H
#define LIE_CUDA_MODELOPT_GDN_H
#include "lie/cuda_modelopt_face.h"
#include "lie/cuda_gdn.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_GDN_ABI 1u
/* One TensorFold ModelOpt gdn_block segment: selected dense face, original
 * DeltaNet numerical chain, selected output face. Decode leaves convolution
 * history for the later accepted-prefix commit; prefill submits its tail
 * update after chain, as in _prefill_chain. State publication remains with the
 * outer owner. Face workspaces may be reused after sequential submissions. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    const lie_cuda_qwen_modelopt_branch_weights *weights;
    lie_cuda_modelopt_face_args input,output;
    lie_cuda_gdn_args gdn;
} lie_cuda_modelopt_gdn_args;
lie_status lie_cuda_modelopt_gdn_validate(const lie_cuda_modelopt_gdn_args *,lie_error *);
lie_status lie_cuda_modelopt_gdn_enqueue(const lie_cuda_modelopt_gdn_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
