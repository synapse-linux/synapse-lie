/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NVFP4_PROMPT_H
#define LIE_CUDA_NVFP4_PROMPT_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_CUDA_PROMPT_FP4=0,LIE_CUDA_PROMPT_FP8=1,LIE_CUDA_PROMPT_MXFP8=2};
/* Pinned TensorFold prompt16, a row-invariant 4-stage BF16 MMA path over
 * complete K. Tile 0 is the original default. All spans are GPU resident,
 * creator-owned and retained through completion on stream. */
typedef struct {
    uint32_t abi_version,struct_bytes,mode,tile,m,n,k,npad,x_stride,f32;
    double scale;void *stream;
    lie_cuda_span x,weight,block_scale,output;
} lie_cuda_nvfp4_prompt_args;
typedef struct {uint64_t x_bytes,weight_bytes,scale_bytes,output_bytes;uint32_t block_m,block_n;} lie_cuda_nvfp4_prompt_sizes;
lie_status lie_cuda_nvfp4_prompt_plan(const lie_cuda_nvfp4_prompt_args *,lie_cuda_nvfp4_prompt_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_prompt_validate(const lie_cuda_nvfp4_prompt_args *,lie_cuda_nvfp4_prompt_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_prompt_enqueue(const lie_cuda_nvfp4_prompt_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
