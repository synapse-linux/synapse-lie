/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_FACE_H
#define LIE_CUDA_MODELOPT_FACE_H
#include "lie/cuda_qwen_weight_prepare.h"
#include "lie/cuda_nvfp4_qmmf.h"
#include "lie/cuda_nvfp4_prompt.h"
#include "lie/cuda_modelopt_prefill8w.h"
#include "lie/cuda_qwen_bf16_mm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_FACE_ABI 2u
/* Pinned weights.py::face / linear.py::Concat precision paths.
 * Each run computes one contiguous [M,run.rows] BF16 result; mixed faces
 * copy runs into ordered columns of [M,face.rows]. The opt-in FP8 prompt
 * path quantizes BF16 X once per face, then consumes resident group scales
 * for MXFP8/block-FP8 runs. All operands are borrowed GPU spans. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,x_stride,compute_major,prefill,prefill_fp8;
    const lie_cuda_qwen_modelopt_face_weights *face;
    void *stream;
    lie_cuda_span x,output,temporary,partials,fp8_x,fp8_row_scale;
} lie_cuda_modelopt_face_args;
typedef struct {
    uint64_t x_bytes,output_bytes,temporary_bytes,partial_bytes,fp8_x_bytes,fp8_row_scale_bytes;
} lie_cuda_modelopt_face_sizes;
lie_status lie_cuda_modelopt_face_plan(const lie_cuda_modelopt_face_args *,lie_cuda_modelopt_face_sizes *,lie_error *);
lie_status lie_cuda_modelopt_face_validate(const lie_cuda_modelopt_face_args *,lie_cuda_modelopt_face_sizes *,lie_error *);
lie_status lie_cuda_modelopt_face_enqueue(const lie_cuda_modelopt_face_args *,lie_error *);
/* Original Mx8Linear.prefill lazy fold predicate over the complete tiled E8M0
 * scale buffer. Caller owns four-byte device scratch and a creator stream;
 * this deliberately synchronizes once to publish the host choice (1 or 2).
 * Run once for each prepared MXFP8 face, then retain the result in
 * mx_prompt_fold. Python does this lazily at first prefill; the C cold
 * preparation resolves it before publishing a face to the warm prompt. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    void *stream;
    lie_cuda_span scale,scratch;
    uint64_t scale_bytes;
} lie_cuda_modelopt_mx_fold_args;
lie_status lie_cuda_modelopt_mx_fold_validate(const lie_cuda_modelopt_mx_fold_args *,lie_error *);
lie_status lie_cuda_modelopt_mx_fold(const lie_cuda_modelopt_mx_fold_args *,uint32_t *out,lie_error *);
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
