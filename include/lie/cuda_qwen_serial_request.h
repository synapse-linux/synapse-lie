/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_REQUEST_H
#define LIE_CUDA_QWEN_SERIAL_REQUEST_H
#include "lie/cuda_qwen_serial_fallback.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_request lie_cuda_qwen_serial_request;
typedef enum {
    LIE_QREQ_IDLE,LIE_QREQ_FALLBACK_CREATE,LIE_QREQ_FALLBACK_BEGIN,LIE_QREQ_FALLBACK,
    LIE_QREQ_SAMPLE,LIE_QREQ_DRAFT,LIE_QREQ_DECODER,LIE_QREQ_SELECT,
    LIE_QREQ_PREFILL_BEGIN,LIE_QREQ_PREFILL,LIE_QREQ_FIRST_BEGIN,LIE_QREQ_FIRST,
    LIE_QREQ_PREFILL_SYNC,LIE_QREQ_EMIT_FIRST,LIE_QREQ_DECODE_BEGIN,LIE_QREQ_DECODE,
    LIE_QREQ_DONE,LIE_QREQ_FAILED
} lie_cuda_qwen_serial_request_phase;
typedef struct {
    uint32_t abi_version,struct_bytes,maximum_tokens,maximum_points;
    double confidence; /* Original immutable Engine confidence. */
} lie_cuda_qwen_serial_request_options;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,stop_eos,drafts,points_provided,point_count;
    int64_t maximum_tokens;
    const int32_t *tokens;
    const int64_t *points; /* None versus explicit empty is preserved. */
    lie_cuda_qwen_serial_sample_options sample;
    lie_cuda_qwen_serial_decode_emit on_tokens;
    void *userdata;
} lie_cuda_qwen_serial_request_input;
typedef lie_cuda_qwen_serial_fallback_result lie_cuda_qwen_serial_request_result;
typedef struct {
    lie_cuda_qwen_serial_request_phase phase;
    uint32_t rows,count,drafts,cached,borrowed,poll_required,io_pending,completion_pending;
    uint32_t callback_active,closing,tail_pending,lazy_twin,io_waiting,position;
    uint64_t metadata_bytes;
} lie_cuda_qwen_serial_request_status;
/* Original single-GPU MLX text FlashNextEngine.generate/_decode/_serial.
 * Primary must have completed and closed synthetic startup warm. Original
 * four-prefix cache stays model-owned; draft=False uses one lazy full twin.
 * Metadata ceilings are admission limits, never silent output/point truncation.
 * Immutable prompt/points and held reply consumers survive waiting steps.
 * Numerical profiles are reply-owned; no HTTP policy/new queue/worker/event.
 * C17 source has local HOST build/lifetime controls; installed SDK/GPU and
 * whole-model numerical/performance parity remain unqualified. */
lie_status lie_cuda_qwen_serial_request_create(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_request_options *,const lie_cuda_qwen_serial_cache_markers *,lie_cuda_qwen_serial_request **,lie_error *);
lie_status lie_cuda_qwen_serial_request_begin(lie_cuda_qwen_serial_request *,const lie_cuda_qwen_serial_request_input *,lie_error *);
lie_status lie_cuda_qwen_serial_request_step(lie_cuda_qwen_serial_request *,lie_error *);
lie_status lie_cuda_qwen_serial_request_result_get(lie_cuda_qwen_serial_request *,lie_cuda_qwen_serial_request_result *,lie_error *);
/* HOST loan return and concrete reply cleanup. A fully submitted final unused
 * main-buffer absorb transfers to the model, without another explicit sync.
 * Same-queue reset/next consumer or checked cold shutdown retains its lifetime.
 * Userdata and immutable SDK LSE bundle outlive release/checked close. */
lie_status lie_cuda_qwen_serial_request_release(lie_cuda_qwen_serial_request *,lie_error *);
lie_status lie_cuda_qwen_serial_request_snapshot(lie_cuda_qwen_serial_request *,lie_cuda_qwen_serial_request_status *,lie_error *);
int lie_cuda_qwen_serial_request_fd(const lie_cuda_qwen_serial_request *,uint32_t io,uint32_t kind);
lie_status lie_cuda_qwen_serial_request_abort(lie_cuda_qwen_serial_request *,lie_error *);
lie_status lie_cuda_qwen_serial_request_close(lie_cuda_qwen_serial_request **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
