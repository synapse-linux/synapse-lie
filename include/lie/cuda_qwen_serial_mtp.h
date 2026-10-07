/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_MTP_H
#define LIE_CUDA_QWEN_SERIAL_MTP_H
#include "lie/cuda_qwen_serial.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    LIE_QSER_MTP_FORWARD, /* Engine.mtp_forward: caller position unchanged. */
    LIE_QSER_MTP_PREFILL, /* Original prompt absorb: append all shifted rows. */
    LIE_QSER_MTP_ABSORB,  /* Trim prior drafted rows, then append kept rows. */
    LIE_QSER_MTP_DRAFT    /* Append one chained draft and count it as drafted. */
} lie_cuda_qwen_serial_mtp_kind;
typedef enum {LIE_QSER_MTP_IDLE,LIE_QSER_MTP_STAGE,LIE_QSER_MTP_RUNNABLE,LIE_QSER_MTP_OUTPUT} lie_cuda_qwen_serial_mtp_phase;
typedef struct {
    uint32_t abi_version,struct_bytes,prefill,last_only,logits,rows;
    lie_cuda_qwen_serial_mtp_kind kind;
    const int32_t *tokens;
    /* Actual borrowed BF16 DEVICE residuals, [rows,hc_streams*hidden]. Caller
     * retains this source until output retirement or checked abort/drain. */
    lie_cuda_span streams;
} lie_cuda_qwen_serial_mtp_window;
typedef struct {const lie_cuda_qwen_serial *owner;uint64_t generation;} lie_cuda_qwen_serial_mtp_ticket;
typedef struct {
    uint32_t rows,logit_rows,vocabulary,position,prefill,last_only;
    lie_cuda_span logits,streams,guard;
    void *stream;
} lie_cuda_qwen_serial_mtp_output;
typedef struct {
    lie_cuda_qwen_serial_mtp_phase phase;
    uint32_t position,drafted,rows,output_borrowed,poll_required,failed;
    uint64_t generation,forwards;
} lie_cuda_qwen_serial_mtp_status;
/* Shared resource/queue ownership, distinct immutable MTP IDs. Original twins
 * have no MTP execution. Main output consumers must retire before pbuf reuse;
 * final prompt outputs may retire after exact same-queue clones below. */
lie_status lie_cuda_qwen_serial_mtp_begin(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_mtp_window *,lie_cuda_qwen_serial_mtp_ticket *,uint32_t *accepted,lie_error *);
lie_status lie_cuda_qwen_serial_mtp_step(lie_cuda_qwen_serial *,lie_error *);
/* QUEUED DEVICE views, never HOST/numerical completion. Same original output
 * buffers/stream; mapped draft head or main head as original last_only selects. */
lie_status lie_cuda_qwen_serial_mtp_output_get(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_mtp_ticket,lie_cuda_qwen_serial_mtp_output *,lie_error *);
lie_status lie_cuda_qwen_serial_mtp_output_retire(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_mtp_ticket,lie_cuda_completion_ticket,uint32_t *ready,lie_error *);
/* logits=False only, after all DEVICE consumers are queued on the same stream.
 * Allocations/scratch remain retained until original final completion/drain. */
lie_status lie_cuda_qwen_serial_mtp_output_retire_ordered(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_mtp_ticket,lie_error *);
lie_status lie_cuda_qwen_serial_mtp_snapshot(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_mtp_status *,lie_error *);
/* Original final prefill clones logits/last residual/cut tail before MTP and
 * main commit. Caller queues ALL clones first and keeps the copies through the
 * later original sampler completion. This releases original pbuf eligibility
 * by queue order; no HOST wait or completed-copy evidence. Prefill only. */
lie_status lie_cuda_qwen_serial_output_retire_cloned(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_ticket,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
