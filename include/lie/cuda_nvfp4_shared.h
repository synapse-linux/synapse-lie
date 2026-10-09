/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NVFP4_SHARED_H
#define LIE_CUDA_NVFP4_SHARED_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* CUDA translation of pinned qwen4_exp/cuda/nvfp4.py::_fp4mm. X is BF16
 * [M,K]; W is either packed [N/64,K/64,32,64] U8 or pattern
 * [N/64,K/64,64,64] U16. Scales are [K/16,N] E4M3 U8 or F32, and S2 is
 * [N] F32. Partial storage is [SK,M,N] F32 when SK>1. All are GPU loans
 * retained until the creator-owned stream completes. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,n,k,x_stride,packed,f32;
    void *stream;
    lie_cuda_span x,weight,scale,scale2,output,partials;
} lie_cuda_nvfp4_shared_args;
/* stages records the pinned CONFIG hint. The default Python launch passes
 * num_stages=None, and the CUDA kernel's actual staging also depends on
 * packed format and input alignment; this field is not a measured pipeline. */
typedef struct {
    uint32_t split_k,bucket,gpi,warps,stages;
    uint64_t x_bytes,weight_bytes,scale_bytes,scale2_bytes,output_bytes,partial_bytes;
} lie_cuda_nvfp4_shared_sizes;
lie_status lie_cuda_nvfp4_shared_plan(const lie_cuda_nvfp4_shared_args *,lie_cuda_nvfp4_shared_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_shared_validate(const lie_cuda_nvfp4_shared_args *,lie_cuda_nvfp4_shared_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_shared_enqueue(const lie_cuda_nvfp4_shared_args *,lie_error *);
/* Original shared_act: BF16(g/(1+exp(-g))) widened to F32, multiplied by
 * widened BF16 up, then rounded to BF16. Input [rows,2*width], output
 * [rows,width], both contiguous and device-resident. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,width;
    void *stream;
    lie_cuda_span gate_up,activation;
} lie_cuda_nvfp4_shared_act_args;
lie_status lie_cuda_nvfp4_shared_act_validate(const lie_cuda_nvfp4_shared_act_args *,lie_error *);
lie_status lie_cuda_nvfp4_shared_act_enqueue(const lie_cuda_nvfp4_shared_act_args *,lie_error *);
/* The original MoE assigns each contiguous shared result into slot top_k
 * of [rows,slots,width]. scalar_bytes=2 (BF16) or 4 (F32). */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,slots,slot,width,scalar_bytes;
    void *stream;
    lie_cuda_span source,pairs;
} lie_cuda_nvfp4_slot_copy_args;
lie_status lie_cuda_nvfp4_slot_copy_validate(const lie_cuda_nvfp4_slot_copy_args *,lie_error *);
lie_status lie_cuda_nvfp4_slot_copy_enqueue(const lie_cuda_nvfp4_slot_copy_args *,lie_error *);
/* Tensor.copy_ casts a BF16 shared-face result into the decode buffer's
 * F32 slot. The prompt buffer is BF16 and uses slot_copy above. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,slots,slot,width;
    void *stream;
    lie_cuda_span source,pairs;
} lie_cuda_nvfp4_slot_bf16_f32_args;
lie_status lie_cuda_nvfp4_slot_bf16_f32_validate(const lie_cuda_nvfp4_slot_bf16_f32_args *,lie_error *);
lie_status lie_cuda_nvfp4_slot_bf16_f32_enqueue(const lie_cuda_nvfp4_slot_bf16_f32_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
