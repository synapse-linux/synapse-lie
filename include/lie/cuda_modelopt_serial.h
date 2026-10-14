/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_SERIAL_H
#define LIE_CUDA_MODELOPT_SERIAL_H
#include "lie/cuda_modelopt_prefill.h"
#include "lie/cuda_modelopt_decode.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_SERIAL_ABI 4u
typedef struct lie_cuda_modelopt_serial lie_cuda_modelopt_serial;
typedef enum {
    LIE_MODELOPT_SERIAL_IDLE,LIE_MODELOPT_SERIAL_PREFILL,
    LIE_MODELOPT_SERIAL_DECODE,LIE_MODELOPT_SERIAL_EMIT,
    LIE_MODELOPT_SERIAL_DONE,LIE_MODELOPT_SERIAL_FAILED
} lie_cuda_modelopt_serial_phase;
typedef struct {
    uint32_t abi_version,struct_bytes,max_tokens,stop_eos;
    const int32_t *prompt;
    uint32_t prompt_count;
    uint32_t sampling_override; /* 0 uses the model default */
    lie_draft_sampling sampling;
    const lie_cuda_modelopt_reply *reply; /* optional prepared controls */
} lie_cuda_modelopt_serial_request;
typedef struct {
    lie_cuda_modelopt_serial_phase phase;
    uint32_t emitted,max_tokens,stop_eos,failed;
} lie_cuda_modelopt_serial_state;
/* Nonblocking TP1 autoregressive request control, independent of HTTP and
 * benchmarks. It borrows the dedicated serial consumers and copies each sampled
 * token before their result loans retire. Each token waits for take() before
 * the next CUDA window, so client demand drives inference work.
 * The requested reply is capped by the original capacity-depth-1 prompt
 * reserve before prefill starts. The request can override sampling before
 * prefill; a changed profile rebuilds both idle sampler owners. Prepared
 * grammar and probability controls, when supplied, share that same queue.
 * Its first request creates an independent State while sharing the model's
 * weights, Buffers, scratch and CUDA queue; release reselects primary State.
 * MTP and kept-prefix policies are separate layers. */
lie_status lie_cuda_modelopt_serial_create(lie_cuda_modelopt_resources *,
    lie_cuda_modelopt_prefill *,lie_cuda_modelopt_decode *,
    const lie_draft_sampling *default_sampling,
    lie_cuda_modelopt_serial **,lie_error *);
lie_status lie_cuda_modelopt_serial_begin(lie_cuda_modelopt_serial *,
    const lie_cuda_modelopt_serial_request *,lie_error *);
lie_status lie_cuda_modelopt_serial_advance(lie_cuda_modelopt_serial *,
    uint32_t *ready,lie_error *);
lie_status lie_cuda_modelopt_serial_take(lie_cuda_modelopt_serial *,
    int32_t *token,uint32_t *done,lie_error *);
/* Original on_tokens callback can stop after any delivered token. Call after
 * take() and before the next advance(); no in-flight forward is cancelled. */
lie_status lie_cuda_modelopt_serial_stop(lie_cuda_modelopt_serial *,lie_error *);
lie_status lie_cuda_modelopt_serial_release(lie_cuda_modelopt_serial *,lie_error *);
lie_status lie_cuda_modelopt_serial_snapshot(lie_cuda_modelopt_serial *,
    lie_cuda_modelopt_serial_state *,lie_error *);
lie_status lie_cuda_modelopt_serial_close(lie_cuda_modelopt_serial **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
