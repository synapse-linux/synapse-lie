/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_FACE_H
#define LIE_CUDA_MODELOPT_FACE_H
#include "lie/cuda_qwen_weight_prepare.h"
#include "lie/cuda_nvfp4_qmmf.h"
#include "lie/cuda_qwen_bf16_mm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Pinned weights.py::face / linear.py::Concat default-precision path.
 * Each run computes one contiguous [M,run.rows] BF16 result; mixed faces
 * copy runs into ordered columns of [M,face.rows]. Optional FP8 prompt
 * quantization is a separate path. All operands are borrowed GPU spans. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,x_stride,compute_major;
    const lie_cuda_qwen_modelopt_face_weights *face;
    void *stream;
    lie_cuda_span x,output,temporary,partials;
} lie_cuda_modelopt_face_args;
typedef struct {
    uint64_t x_bytes,output_bytes,temporary_bytes,partial_bytes;
} lie_cuda_modelopt_face_sizes;
lie_status lie_cuda_modelopt_face_plan(const lie_cuda_modelopt_face_args *,lie_cuda_modelopt_face_sizes *,lie_error *);
lie_status lie_cuda_modelopt_face_validate(const lie_cuda_modelopt_face_args *,lie_cuda_modelopt_face_sizes *,lie_error *);
lie_status lie_cuda_modelopt_face_enqueue(const lie_cuda_modelopt_face_args *,lie_error *);
/* Internal ordered Concat copy. The ABI is public so future C clients can
 * reuse it without binding an HTTP or benchmark layer. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,total_n,run_n,column;
    void *stream;
    lie_cuda_span source,output;
} lie_cuda_modelopt_column_copy_args;
lie_status lie_cuda_modelopt_column_copy_validate(const lie_cuda_modelopt_column_copy_args *,lie_error *);
lie_status lie_cuda_modelopt_column_copy_enqueue(const lie_cuda_modelopt_column_copy_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
