/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_DECODE_H
#define LIE_CUDA_QWEN_SERIAL_DECODE_H
#include "lie/cuda_qwen_serial_draft.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_decode lie_cuda_qwen_serial_decode;
typedef enum {
    LIE_QDEC_IDLE,LIE_QDEC_START,LIE_QDEC_DRAFT_BEGIN,LIE_QDEC_DRAFT,
    LIE_QDEC_LOOP,LIE_QDEC_MAIN_BEGIN,LIE_QDEC_MAIN,LIE_QDEC_ADVANCE,
    LIE_QDEC_EMIT,LIE_QDEC_END_PREPARE,LIE_QDEC_END_SYNC,LIE_QDEC_END_RETIRE,
    LIE_QDEC_FINAL_BEGIN,LIE_QDEC_FINAL,LIE_QDEC_DONE,LIE_QDEC_FAILED
} lie_cuda_qwen_serial_decode_phase;
/* Same callback ordering as original on_tokens(new). It sees only the bounded
 * newly emitted prefix, never the pending first token or unreturned overshoot.
 * stop1 terminates after this already committed/advanced round. Reentry into
 * mutable model/consumer/decode APIs during the callback is refused. */
typedef lie_status (*lie_cuda_qwen_serial_decode_emit)(void *,const int32_t *,uint32_t,uint32_t *,lie_error *);
typedef struct {
    uint32_t abi_version,struct_bytes,maximum_tokens,mtp,depth;
} lie_cuda_qwen_serial_decode_options;
typedef struct {
    uint32_t abi_version,struct_bytes,count,stop_eos;
    lie_cuda_qwen_serial_decode_emit on_tokens;
    void *userdata;
} lie_cuda_qwen_serial_decode_request;
typedef struct {
    uint32_t token_count,committed_count,rounds,internal_token_count;
    uint32_t source_pending,callback_stopped;
    const int32_t *tokens,*committed;
    const uint32_t *keeps,*widths;
    uint64_t drafted,accepted;
    double seconds,tokens_per_second;
} lie_cuda_qwen_serial_decode_result;
typedef struct {
    lie_cuda_qwen_serial_decode_phase phase;
    uint32_t count,internal_token_count,rounds,borrowed,poll_required;
    uint32_t io_pending,completion_pending,source_pending,callback_active,closing;
    uint64_t drafted,accepted,metadata_bytes;
} lie_cuda_qwen_serial_decode_status;
/* Shared core C17 original serial_decode/mtp_decode. Retains this State's actual
 * main consumer and, for MTP, draft owner. No new thread/queue/event. Storage is
 * admitted before request timing; startup/request integration is still WIP. */
lie_status lie_cuda_qwen_serial_decode_create(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_decode_options *,lie_cuda_qwen_serial_decode **,lie_error *);
/* Consumes the current DONE, unborrowed FIRST sampler result as pending. Return
 * any temporary first-result HOST loan with sample_unborrow, not sample_release,
 * to keep that producer eligible for the original initial draft. count>=1. */
lie_status lie_cuda_qwen_serial_decode_begin(lie_cuda_qwen_serial_decode *,const lie_cuda_qwen_serial_decode_request *,lie_error *);
/* Bounded control/model steps use existing stage/PLE/completion wakes. START
 * and END_SYNC perform the original cudaDeviceSynchronize HOST boundaries;
 * those two original boundaries are blocking, without a new worker. Final
 * unused MTP absorb is submitted AFTER the end clock; its source stays owned. */
lie_status lie_cuda_qwen_serial_decode_step(lie_cuda_qwen_serial_decode *,lie_error *);
lie_status lie_cuda_qwen_serial_decode_result_get(lie_cuda_qwen_serial_decode *,lie_cuda_qwen_serial_decode_result *,lie_error *);
lie_status lie_cuda_qwen_serial_decode_release(lie_cuda_qwen_serial_decode *,lie_error *);
lie_status lie_cuda_qwen_serial_decode_snapshot(lie_cuda_qwen_serial_decode *,lie_cuda_qwen_serial_decode_status *,lie_error *);
int lie_cuda_qwen_serial_decode_fd(const lie_cuda_qwen_serial_decode *,uint32_t io,uint32_t kind);
lie_status lie_cuda_qwen_serial_decode_abort(lie_cuda_qwen_serial_decode *,lie_error *);
lie_status lie_cuda_qwen_serial_decode_close(lie_cuda_qwen_serial_decode **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
