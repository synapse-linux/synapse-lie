/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_DRAFT_H
#define LIE_CUDA_QWEN_SERIAL_DRAFT_H
#include "lie/cuda_qwen_serial_sample.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_draft lie_cuda_qwen_serial_draft;
typedef struct {uint32_t abi_version,struct_bytes;double confidence;} lie_cuda_qwen_serial_draft_options;
typedef enum {
    LIE_QSD_IDLE,LIE_QSD_ABSORB_BEGIN,LIE_QSD_MTP,LIE_QSD_MAP_BEGIN,
    LIE_QSD_MAP,LIE_QSD_PICK_BEGIN,LIE_QSD_PICK,LIE_QSD_RETIRE,
    LIE_QSD_CHAIN_BEGIN,LIE_QSD_DONE,LIE_QSD_FAILED
} lie_cuda_qwen_serial_draft_phase;
typedef struct {
    uint32_t count,source_pending;
    const int32_t *tokens; /* HOST physical proposal IDs; empty when count0 */
    lie_cuda_completion_ticket point; /* latest sampler point, no new fence */
} lie_cuda_qwen_serial_draft_result;
typedef struct {
    lie_cuda_qwen_serial_draft_phase phase;
    uint32_t count,limit,keep_rows,mapped,source_pending,borrowed,poll_required,closing;
    uint64_t chains,picks,map_frontiers,device_bytes,pinned_bytes,metadata_bytes;
} lie_cuda_qwen_serial_draft_status;
/* Shared C17 actual original absorb/draft, independent of MultiDecoder policy.
 * Retains this State's existing immutable main-sampling profile. Confidence0
 * uses Engine.sample(mapped DEVICE IDs, or unmapped sample_rows); confidence>0
 * uses the original single initial packet, including full positive top_k0.
 * Fresh model queues/events/workers and CPU neural forward are never created.
 * Partially failed startup retains exact family reservations and handles. */
lie_status lie_cuda_qwen_serial_draft_create(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_draft_options *,lie_cuda_qwen_serial_draft **,lie_error *);
/* Takes the concrete main consumer's current DONE first/main result as source.
 * Copies all kept physical IDs, retains initial prefill residuals when needed,
 * rewinds prior drafted MTP rows and absorbs before selecting ANY proposal.
 * count0 still runs the original absorb/head, discards logits by queue order
 * and retains the source until an actual later original frontier/cold drain.
 * Original caller position is State.pos+1, independent of MTP cache length. */
lie_status lie_cuda_qwen_serial_draft_begin(lie_cuda_qwen_serial_draft *,uint32_t count,lie_error *);
lie_status lie_cuda_qwen_serial_draft_step(lie_cuda_qwen_serial_draft *,lie_error *);
lie_status lie_cuda_qwen_serial_draft_result_get(lie_cuda_qwen_serial_draft *,lie_cuda_qwen_serial_draft_result *,lie_error *);
lie_status lie_cuda_qwen_serial_draft_release(lie_cuda_qwen_serial_draft *,lie_error *);
/* count0 source retirement only. Observes an ACTUAL latest checked later
 * original completion; never arms another event or retires a caller's ticket.
 * May be the original decode end point for initial count0, or a later existing
 * consumer after final post-timer absorb. Cold close may drain this queue. */
lie_status lie_cuda_qwen_serial_draft_source_retire(lie_cuda_qwen_serial_draft *,lie_cuda_completion_ticket,uint32_t *,lie_error *);
lie_status lie_cuda_qwen_serial_draft_snapshot(lie_cuda_qwen_serial_draft *,lie_cuda_qwen_serial_draft_status *,lie_error *);
lie_status lie_cuda_qwen_serial_draft_abort(lie_cuda_qwen_serial_draft *,lie_error *);
lie_status lie_cuda_qwen_serial_draft_close(lie_cuda_qwen_serial_draft **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
