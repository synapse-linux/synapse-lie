/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_Q8_PLANAR_H
#define LIE_HIP_QWEN_Q8_PLANAR_H
#include "lie/qwen_q8_planar.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed device spans/stream; enqueue-only, no allocation or host wait.
 * Pack and consume must be ordered on the same stream or by caller events.
 * All spans must be disjoint.0 success,-1 invalid without enqueue,-3 HIP error.
 * Input is original Q8_1, output is float32. Mirror scale bits are never cast
 * through floating point during packing, including NaN/sign bit patterns. */
int lie_hip_qwen_q8_planar_pack(const void *source,size_t source_bytes,
    void *mirror,size_t mirror_bytes,const lie_qwen_q8_planar_plan *,void *stream);
int lie_hip_qwen_q8_planar_vocabulary(const void *mirror,size_t mirror_bytes,
    const void *input,size_t input_bytes,float *output,size_t output_bytes,
    const lie_qwen_dense_request *,const lie_qwen_q8_planar_plan *,void *stream);
#ifdef __cplusplus
}
#endif
#endif
