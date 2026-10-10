/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NVFP4_QMMF_H
#define LIE_CUDA_NVFP4_QMMF_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_CUDA_QMMF_FP4=0,LIE_CUDA_QMMF_FP8=1,LIE_CUDA_QMMF_MXFP8=2,LIE_CUDA_QMMF_FP8G=3};
/* The exact TensorFold qmmf lane kernel takes BF16 X [M,K] and fragment-order
 * weights. MXFP8 has E8M0 [Npad/64,K/64,64,2] scales; FP8G has F32
 * [Npad/64,K/64,64] scales; FP4 has E4M3 per-16 scales. It retains the
 * original shape-only split-K, row bucket, SM90 cluster path and ordered
 * noncluster slice reduction. Device tensors and stream are borrowed. */
typedef struct {
    uint32_t abi_version,struct_bytes,mode,m,n,k,npad,x_stride,compute_major,f32;
    double scale;void *stream;
    lie_cuda_span x,weight,block_scale,output,partials;
} lie_cuda_nvfp4_qmmf_args;
typedef struct {
    uint32_t split_k,bucket,cluster;
    uint64_t x_bytes,weight_bytes,scale_bytes,output_bytes,partial_bytes;
} lie_cuda_nvfp4_qmmf_sizes;
lie_status lie_cuda_nvfp4_qmmf_plan(const lie_cuda_nvfp4_qmmf_args *,lie_cuda_nvfp4_qmmf_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_qmmf_validate(const lie_cuda_nvfp4_qmmf_args *,lie_cuda_nvfp4_qmmf_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_qmmf_enqueue(const lie_cuda_nvfp4_qmmf_args *,lie_error *);
/* Original Fp4Linear.prefill8 weight staging: packed FP4 blocks and E4M3
 * scales become FP8 fragment bytes and BF16 [K/64,Npad] group scales on GPU. */
typedef struct {
    uint32_t abi_version,struct_bytes,npad,k_groups;double global_scale;void *stream;
    lie_cuda_span words,block_scale,fp8,group_scale;
} lie_cuda_nvfp4_stage_fp8_args;
typedef struct {uint64_t words,block_scale,fp8,group_scale;} lie_cuda_nvfp4_stage_fp8_sizes;
lie_status lie_cuda_nvfp4_stage_fp8_plan(const lie_cuda_nvfp4_stage_fp8_args *,lie_cuda_nvfp4_stage_fp8_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_stage_fp8_validate(const lie_cuda_nvfp4_stage_fp8_args *,lie_cuda_nvfp4_stage_fp8_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_stage_fp8_enqueue(const lie_cuda_nvfp4_stage_fp8_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
