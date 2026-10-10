/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_FALLBACK_H
#define LIE_CUDA_QWEN_SERIAL_FALLBACK_H
#include "lie/cuda_qwen_serial_decode.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_fallback lie_cuda_qwen_serial_fallback;
typedef enum {
    LIE_QFB_IDLE,LIE_QFB_TWIN,LIE_QFB_SAMPLE,LIE_QFB_DECODER,LIE_QFB_PREFILL_BEGIN,
    LIE_QFB_PREFILL,LIE_QFB_FIRST_BEGIN,LIE_QFB_FIRST,LIE_QFB_PREFILL_SYNC,
    LIE_QFB_EMIT_FIRST,LIE_QFB_DECODE_BEGIN,LIE_QFB_DECODE,LIE_QFB_DONE,LIE_QFB_FAILED
} lie_cuda_qwen_serial_fallback_phase;
typedef struct {uint32_t abi_version,struct_bytes,maximum_tokens;} lie_cuda_qwen_serial_fallback_options;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,stop_eos;
    int64_t maximum_tokens; /* Original _limit clamps nonpositive requests to1. */
    const int32_t *tokens;
    lie_cuda_qwen_serial_sample_options sample;
    lie_cuda_qwen_serial_decode_emit on_tokens;
    void *userdata;
} lie_cuda_qwen_serial_fallback_request;
typedef struct {
    uint32_t token_count,cached,drafts,has_decode,callback_stopped;
    const int32_t *tokens;
    double prefill_seconds;
    lie_cuda_qwen_serial_decode_result decode;
} lie_cuda_qwen_serial_fallback_result;
typedef struct {
    lie_cuda_qwen_serial_fallback_phase phase;
    uint32_t twin,rows,count,borrowed,poll_required,io_pending,completion_pending;
    uint32_t callback_active,closing;
    uint64_t metadata_bytes;
} lie_cuda_qwen_serial_fallback_status;
/* Shared C17 original FlashNextEngine._serial, with one lazy retained
 * Engine.twin: independent full State, shared original weights/main/prompt
 * scratch, no graphs/MTP/prefix cache. Primary State/cache stay untouched.
 * Accepted waiting replies hold grammar/collector until the concrete sampler
 * takes ownership. Userdata/LSE artifacts outlive release/checked close.
 * Existing queue/wakes only; no new worker/event or CPU neural forward. */
lie_status lie_cuda_qwen_serial_fallback_create(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_fallback_options *,lie_cuda_qwen_serial_fallback **,lie_error *);
lie_status lie_cuda_qwen_serial_fallback_begin(lie_cuda_qwen_serial_fallback *,const lie_cuda_qwen_serial_fallback_request *,lie_error *);
lie_status lie_cuda_qwen_serial_fallback_step(lie_cuda_qwen_serial_fallback *,lie_error *);
lie_status lie_cuda_qwen_serial_fallback_result_get(lie_cuda_qwen_serial_fallback *,lie_cuda_qwen_serial_fallback_result *,lie_error *);
/* Drops this reply's decoder/profile/prefill, retaining the lazy twin. No
 * unused MTP tail exists here. Failure preserves every remaining handle. */
lie_status lie_cuda_qwen_serial_fallback_release(lie_cuda_qwen_serial_fallback *,lie_error *);
lie_status lie_cuda_qwen_serial_fallback_snapshot(lie_cuda_qwen_serial_fallback *,lie_cuda_qwen_serial_fallback_status *,lie_error *);
int lie_cuda_qwen_serial_fallback_fd(const lie_cuda_qwen_serial_fallback *,uint32_t io,uint32_t kind);
lie_status lie_cuda_qwen_serial_fallback_abort(lie_cuda_qwen_serial_fallback *,lie_error *);
lie_status lie_cuda_qwen_serial_fallback_close(lie_cuda_qwen_serial_fallback **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
