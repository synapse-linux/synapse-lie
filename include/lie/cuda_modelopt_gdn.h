/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_GDN_H
#define LIE_CUDA_MODELOPT_GDN_H
#include "lie/cuda_modelopt_face.h"
#include "lie/cuda_gdn.h"
#include "lie/cuda_window_shift.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_GDN_ABI 2u
/* One TensorFold ModelOpt gdn_block segment: selected dense face, original
 * DeltaNet numerical chain, selected output face. Decode leaves convolution
 * history for the later accepted-prefix commit. Serial prefill shifts that
 * layer's State.conv from the projected rows before the shared projection
 * workspace is reused, then flips its recurrent bank. The outer owner must
 * poison State on a partial enqueue error and retire all GPU loans. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    const lie_cuda_qwen_modelopt_branch_weights *weights;
    lie_cuda_modelopt_face_args input,output;
    lie_cuda_gdn_args gdn;
    lie_cuda_window_shift_serial_args shift;
    lie_cuda_gdn_serial_cut cut; /* row=0 for the original no-cut path */
    uint32_t *cur;
    uint32_t cur_index,cur_count,cur_expected;
} lie_cuda_modelopt_gdn_args;
lie_status lie_cuda_modelopt_gdn_validate(const lie_cuda_modelopt_gdn_args *,lie_error *);
lie_status lie_cuda_modelopt_gdn_enqueue(const lie_cuda_modelopt_gdn_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
