/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_EXECUTION_H
#define LIE_CUDA_QWEN_EXECUTION_H
#include "lie/cuda_qwen_session.h"
#include "lie/generation.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_execution lie_cuda_qwen_execution;
/* Owns one CUDA session; borrows weights and shared creator-owned I/O. Session
 * options cover its storage, excluding this fixed wrapper (reported separately).
 * On failure a partial handle may remain; close it with the same checked rules.
 * Binding output is untouched on failure and borrowed until explicit close. */
size_t lie_cuda_qwen_execution_storage(void);
lie_status lie_cuda_qwen_execution_create(lie_cuda_qwen_weights *,lie_io *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_execution **,lie_execution *,lie_error *);
lie_status lie_cuda_qwen_execution_cycle_create(lie_cuda_qwen_weights *,lie_io *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_execution **,lie_execution *,lie_error *);
/* Retire generators/borrowers first. Does not close shared I/O or weight store.
 * IDLE/FAILED session only; active normal work must cancel/advance/resolve. */
lie_status lie_cuda_qwen_execution_close(lie_cuda_qwen_execution **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
