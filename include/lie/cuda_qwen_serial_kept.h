/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_KEPT_H
#define LIE_CUDA_QWEN_SERIAL_KEPT_H
#include "lie/cuda_qwen_serial.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_kept lie_cuda_qwen_serial_kept;
typedef enum {LIE_QKEPT_PLANNED,LIE_QKEPT_PREPARED,LIE_QKEPT_READY} lie_cuda_qwen_serial_kept_phase;
typedef struct {uint64_t recurrent_bytes,convolution_bytes,ple_tail_bytes,tail_bytes,device_bytes,metadata_bytes;} lie_cuda_qwen_serial_kept_sizes;
typedef struct {
    uint32_t position,mtp_length,history_rows;
    lie_cuda_span recurrent,convolution,ple_tail,tail,guard;
    const int64_t *history;
    void *stream;
} lie_cuda_qwen_serial_kept_view;
typedef struct {
    lie_cuda_qwen_serial_kept_phase phase;
    uint32_t position,mtp_length,point,interior,layers,use_mtp,borrowed,failed,closing,pins;
    uint64_t window_generation,device_bytes,metadata_bytes;
} lie_cuda_qwen_serial_kept_status;
/* Metadata only: one original rec bank/conv/PLE-tail and optional residual
 * tail. No KV payload clone. Delta is checked against the complete controller
 * envelope; runtime also checks remaining whole-family reservations. */
lie_status lie_cuda_qwen_serial_kept_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_serial_options *,uint32_t twin,uint32_t use_mtp,lie_cuda_qwen_serial_kept_sizes *,lie_error *);
/* Bind one kept point to an admitted prompt window BEFORE embed/layers.
 * 1<=point<=rows; point<rows uses original Cut and lazy rec/conv allocation
 * after the first prefix back. Parent retains every handle and reservation.
 * Partial failure retains a closable owner; no GPU/HOST frontier is added. */
lie_status lie_cuda_qwen_serial_kept_begin(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_ticket,uint32_t point,uint32_t use_mtp,lie_cuda_qwen_serial_kept **,lie_error *);
/* After forward and caller's last/logits clones, BEFORE MTP/pbuf reuse:
 * clone optional point residual, then original cut PLE tail/history. Boundary
 * rec/conv/PLE snapshot stays deferred until after main commit. */
lie_status lie_cuda_qwen_serial_kept_prepare(lie_cuda_qwen_serial_kept *,lie_error *);
lie_status lie_cuda_qwen_serial_kept_finalize(lie_cuda_qwen_serial_kept *,lie_error *);
/* QUEUED DEVICE snapshot views; no completed numerical evidence. Same-queue
 * readers retain the loan until all their operations are queued, then release
 * eligibility below. Actual storage stays owned until checked close/retire. */
lie_status lie_cuda_qwen_serial_kept_get(lie_cuda_qwen_serial_kept *,lie_cuda_qwen_serial_kept_view *,lie_error *);
lie_status lie_cuda_qwen_serial_kept_retire_ordered(lie_cuda_qwen_serial_kept *,lie_error *);
/* Original State.restore: rec->bank0, cur0, conv/tail/history, pos, rope0,
 * drafted0 and MTP pos. Caller ensures KV prefix rows remain in this State:
 * snapshots intentionally do not contain KV payload. No replay/pending tree. */
lie_status lie_cuda_qwen_serial_kept_restore(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_kept *,lie_error *);
/* Original State.copy_prefix then restore into a distinct matching State on
 * the same model/allocator/queue. Copies K/V/scales/IK and FLOOR complete pools,
 * including optional MTP prefix. It uses no shared scratch or HOST wait. */
lie_status lie_cuda_qwen_serial_kept_copy_to(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_kept *,lie_error *);
lie_status lie_cuda_qwen_serial_kept_snapshot(lie_cuda_qwen_serial_kept *,lie_cuda_qwen_serial_kept_status *,lie_error *);
/* Parent close refuses remaining kept handles. A bound/incomplete point only
 * closes after checked parent abort/drain. Ordered allocator retirement retains
 * failed allocations/handles/reservations for retry. */
lie_status lie_cuda_qwen_serial_kept_close(lie_cuda_qwen_serial_kept **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
