/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_GDN_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_GDN_INTERNAL_H
#include "lie/cuda_qwen4exp_gdn.h"
lie_status lie_cuda_qwen4exp_gdn_pack_enqueue(uint32_t rows,
    lie_cuda_span projected,lie_cuda_span packed,void *stream,lie_error *);
lie_status lie_cuda_qwen4exp_gdn_pack_typed_enqueue(uint32_t rows,
    lie_cuda_span projected,lie_cuda_span packed,void *stream,lie_error *);
int lie_cuda_qwen4exp_gdn_status_or_async(void *stream,const void *state,
    uint64_t state_bytes,const void *convolution,uint64_t convolution_bytes,
    const void *last_output,uint64_t output_bytes,void *status);
int lie_cuda_qwen4exp_gdn_status_reset_async(void *stream,void *status);
#endif
