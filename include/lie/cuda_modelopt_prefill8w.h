/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_PREFILL8W_H
#define LIE_CUDA_MODELOPT_PREFILL8W_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* TensorFold v0.6.1 qmm_prefill8w: E4M3 activations in quantize_rows fragment
 * order, one F32 row scale, E4M3 weights in 64-input fragment order, and one
 * BF16 scale per (group, padded output column). All spans are GPU-resident and
 * borrowed for work submitted to stream. The group is 32 for MXFP8, 64 for
 * block-FP8. l64 selects MXFP8's 32-input groups in 64-input weight order. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,n,k,npad,group,tile,l64,f32;
    void *stream;
    lie_cuda_span x8,row_scale,weight,group_scale,output;
} lie_cuda_modelopt_prefill8w_args;
typedef struct {
    uint64_t x8_bytes,row_scale_bytes,weight_bytes,group_scale_bytes,output_bytes;
    uint32_t grid_x,threads,shared_bytes;
} lie_cuda_modelopt_prefill8w_sizes;
/* CUDA translation of qmm.py::_quantize_rows for the W8 consumer. Its group
 * sums are intentionally absent: qmm_prefill8w never reads xq[1]. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,k,input_stride;
    void *stream;
    lie_cuda_span input,x8,row_scale;
} lie_cuda_modelopt_quantize8_args;
typedef struct {uint64_t input_bytes,x8_bytes,row_scale_bytes;} lie_cuda_modelopt_quantize8_sizes;
lie_status lie_cuda_modelopt_quantize8_plan(const lie_cuda_modelopt_quantize8_args *,
    lie_cuda_modelopt_quantize8_sizes *,lie_error *);
lie_status lie_cuda_modelopt_quantize8_validate(const lie_cuda_modelopt_quantize8_args *,
    lie_cuda_modelopt_quantize8_sizes *,lie_error *);
lie_status lie_cuda_modelopt_quantize8_enqueue(const lie_cuda_modelopt_quantize8_args *,lie_error *);
enum {LIE_MODELOPT_FP8_GROUP_MX=1,LIE_MODELOPT_FP8_GROUP_BLOCK=2};
/* Original Mx8Linear/Fp8BlockLinear.prefill8 group-scale materialization:
 * tiled scale storage -> BF16 [K/group,Npad] consumed by qmm_prefill8w. */
typedef struct {
    uint32_t abi_version,struct_bytes,mode,npad,k;
    void *stream;
    lie_cuda_span source,groups;
} lie_cuda_modelopt_fp8_groups_args;
typedef struct {uint64_t source_bytes,group_bytes;} lie_cuda_modelopt_fp8_groups_sizes;
lie_status lie_cuda_modelopt_fp8_groups_plan(const lie_cuda_modelopt_fp8_groups_args *,
    lie_cuda_modelopt_fp8_groups_sizes *,lie_error *);
lie_status lie_cuda_modelopt_fp8_groups_validate(const lie_cuda_modelopt_fp8_groups_args *,
    lie_cuda_modelopt_fp8_groups_sizes *,lie_error *);
lie_status lie_cuda_modelopt_fp8_groups_enqueue(const lie_cuda_modelopt_fp8_groups_args *,lie_error *);
/* Adaptation of the TensorFold W8 prompt path to Antirez GGUF Q8_0 weights.
 * It decodes each pair of native K32 blocks, computes one E4M3 group scale
 * per output column/K64 group, and stages the FP8 matrix in qmm_prefill8w's
 * [N/64][K/64][8][32][2][8] fragment order. Original Q8_0 bytes are untouched. */
typedef struct {
    uint32_t abi_version,struct_bytes,n,npad,k;
    void *stream;
    lie_cuda_span q8_0,fp8,group_scale;
} lie_cuda_q8_0_stage_fp8_args;
typedef struct {uint64_t q8_0_bytes,fp8_bytes,group_scale_bytes;} lie_cuda_q8_0_stage_fp8_sizes;
lie_status lie_cuda_q8_0_stage_fp8_plan(const lie_cuda_q8_0_stage_fp8_args *,
    lie_cuda_q8_0_stage_fp8_sizes *,lie_error *);
lie_status lie_cuda_q8_0_stage_fp8_validate(const lie_cuda_q8_0_stage_fp8_args *,
    lie_cuda_q8_0_stage_fp8_sizes *,lie_error *);
lie_status lie_cuda_q8_0_stage_fp8_enqueue(const lie_cuda_q8_0_stage_fp8_args *,lie_error *);
lie_status lie_cuda_modelopt_prefill8w_plan(const lie_cuda_modelopt_prefill8w_args *,
    lie_cuda_modelopt_prefill8w_sizes *,lie_error *);
lie_status lie_cuda_modelopt_prefill8w_validate(const lie_cuda_modelopt_prefill8w_args *,
    lie_cuda_modelopt_prefill8w_sizes *,lie_error *);
lie_status lie_cuda_modelopt_prefill8w_enqueue(const lie_cuda_modelopt_prefill8w_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
