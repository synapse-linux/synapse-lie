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
/* Additive original model-wide PLE pipeline binding. Both descriptors are
 * assigned only on success; window drives known current+next prompt input and
 * the common I/O wake. Existing execution ABI3 and constructors stay intact. */
lie_status lie_cuda_qwen_execution_ahead_create(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_execution **,lie_execution *,lie_execution_prompt_window *,lie_error *);
/* Physical reserve never expands the ABI3 binding's logical capacity or
 * changes current/next-piece readiness and completion ownership. */
lie_status lie_cuda_qwen_execution_ahead_create_reserved(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,uint32_t reserve_positions,lie_cuda_qwen_execution **,lie_execution *,lie_execution_prompt_window *,lie_error *);
/* Shared dynamic original C1 AR execution. The admission descriptor prepares
 * the complete prompt at first credited dispatch, inside the measured flow;
 * the window descriptor retains actual next-piece PLE read-ahead. All three
 * descriptors are assigned only after success. Fixed constructors stay intact. */
lie_status lie_cuda_qwen_execution_ahead_dynamic_create_reserved(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,uint32_t reserve_positions,lie_cuda_qwen_execution **,lie_execution *,lie_execution_prompt_window *,lie_execution_admission *,lie_error *);
/* Same dynamic AR binding, retaining its slot after successful/cancelled
 * request retirement. Retirement resets/shrinks that retired context rather
 * than destroying its graph/state/completion owners. Failed slots close and
 * cannot rebind. This is one reusable slot; it does not supply the original
 * five-slot/shared-buffer/converged-batch scheduler or its MTP warmup. */
lie_status lie_cuda_qwen_execution_ahead_reusable_create_reserved(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,uint32_t reserve_positions,lie_cuda_qwen_execution **,lie_execution *,lie_execution_prompt_window *,lie_execution_admission *,lie_error *);
/* Reusable execution on the model-wide shared pool/compute queue. */
lie_status lie_cuda_qwen_execution_ahead_reusable_create_shared_reserved(lie_cuda_qwen_weights *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_session_options *,uint32_t,lie_cuda_memory *,lie_cuda_qwen_execution **,lie_execution *,lie_execution_prompt_window *,lie_execution_admission *,lie_error *);
/* After actual request retirement AND closing all generators/descriptor
 * borrowers, obtain a fresh binding to the retained empty slot. Outputs are
 * assigned together only on success. Active, failed and already rebound
 * owners refuse; ticket generations/cache epochs remain monotonic. */
lie_status lie_cuda_qwen_execution_rebind(lie_cuda_qwen_execution *,lie_execution *,lie_execution_prompt_window *,lie_execution_admission *,lie_error *);
lie_status lie_cuda_qwen_execution_cache_snapshot(lie_cuda_qwen_execution *,lie_cuda_qwen_cache_status *,lie_error *);
/* Retire generators/borrowers first. Does not close shared I/O or weight store.
 * IDLE/FAILED session only; active normal work must cancel/advance/resolve. */
lie_status lie_cuda_qwen_execution_close(lie_cuda_qwen_execution **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
