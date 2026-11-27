/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_Q8_GEMM_H
#define LIE_HIP_QWEN_Q8_GEMM_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed device buffers and HIP stream, no allocation/synchronization/CPU
 * forward. true means enqueue, not completion. Existing owner handles errors.
 * HC output and pair output are F16; ordinary output is F32. No format guess.
 * Shared pair alone retains the original immediate hipGetLastError check. */
bool lie_hip_qwen_w8a8_gemm(const void *weights,const void *tiled_input,
    float *output,size_t batch,size_t m,size_t k,void *stream);
bool lie_hip_qwen_hc_down_q8_half(const void *weights,const void *tiled_input,
    void *output,uint32_t batch,void *stream);
/* Exact PP2048 Q4 shared-expert epilogue with register SwiGLU. */
bool lie_hip_qwen_q4_shared_q8_pair_half(const void *gate,const void *up,
    const void *x_tiled,void *half_out,uint32_t batch,size_t m,size_t k,void *stream);
bool lie_hip_qwen_shared_q8_pair_half(const void *gate,const void *up,
    const void *tiled_input,void *output,uint32_t batch,size_t m,size_t k,void *stream);
#ifdef __cplusplus
}
#endif
#endif
