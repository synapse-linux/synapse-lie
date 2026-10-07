/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_INTERNAL_H
#include "lie/cuda_qwen_serial.h"
#include "cuda_qwen_collective_internal.h"
#include "cuda_qwen_serial_resources_internal.h"
#include "cuda_qwen_serial_graphs_internal.h"
#include "lie/cuda_qwen_serial_mtp.h"
#include "lie/cuda_qwen_serial_warm.h"
#include "cuda_qwen_serial_kept_internal.h"
#include "cuda_qwen_serial_prefill_internal.h"
#include "cuda_qwen_serial_cache_internal.h"
#include "cuda_qwen_serial_sample_internal.h"
#include "cuda_qwen_serial_draft_internal.h"
#include "cuda_qwen_serial_decode_internal.h"
#include "cuda_qwen_serial_prompt_warm_internal.h"
#include "cuda_qwen_serial_fallback_internal.h"
#include "cuda_qwen_serial_request_internal.h"
#include "cuda_qwen_serial_engine_internal.h"
struct lie_cuda_qwen_serial {
    lie_cuda_qwen_collective compute;
    lie_cuda_qwen_serial_options options;
    lie_cuda_qwen_serial_sizes sizes;
    lie_cuda_qwen_serial_resources *resources;
    lie_cuda_qwen_serial_resource_ticket resource_ticket;
    struct lie_cuda_qwen_serial *parent,*children,*next;
    int32_t *tokens,*mtp_tokens;
    uint32_t children_count,resource_borrowed,pipeline_pinned,memory_pinned,weights_pinned,extra_charged,attached,closing,drained;
    lie_cuda_qwen_serial_phase phase;
    uint32_t role,rows,logits,ids_staged,output_borrowed,diagnostic_queued,finish_queued;
    uint64_t generation,windows,commits,ple_reads,prefetches,stage_queries;
    uint64_t frontier_generation,frontier_completed,commit_generation,commit_completed;
    uint64_t family_device_bytes,family_pinned_bytes,family_metadata_bytes;
    lie_qser_graphs *graphs;
    lie_cuda_qwen_serial_mtp_window mtp_window;
    lie_cuda_qwen_serial_mtp_phase mtp_phase;
    uint32_t mtp_base,mtp_output_borrowed,mtp_diagnostic_queued;
    uint64_t mtp_generation,mtp_forwards,mtp_frontier_generation,mtp_frontier_completed;
    lie_cuda_qwen_serial_warm_phase warm_phase;
    uint32_t warm_active,warm_rows,warm_next,warm_parity,warm_issued,warm_frontier_owned;
    uint32_t warm_cur[LIE_QWEN_MLX_LAYERS];
    uint64_t warm_before,warm_captures;
    lie_cuda_completion_ticket warm_frontier;
    lie_cuda_qwen_serial_kept *kept,*active_kept;
    uint32_t kept_count;
    lie_cuda_qwen_serial_prefill *prefill;
    uint32_t prefill_active,prefill_enter;
    lie_cuda_qwen_serial_cache *cache;
    uint32_t cache_active,cache_enter;
    lie_cuda_qwen_serial_sample *sample;
    uint32_t sample_active,sample_enter;
    lie_cuda_qwen_serial_draft *draft;
    uint32_t draft_active,draft_enter,draft_map_ready;
    lie_cuda_qwen_serial_decode *decode;
    uint32_t decode_active,decode_enter;
    lie_cuda_qwen_serial_prompt_warm *prompt_warm;
    uint32_t prompt_warm_active,prompt_warm_enter;
    lie_cuda_qwen_serial_fallback *fallback;
    lie_cuda_qwen_serial_request *request;
    lie_cuda_qwen_serial_engine *engine;
    uint32_t tail_pending;
    uint64_t tail_generation,tail_completed;
};
/* Capturable compute only; IDs/PLE/MTP staging remains outside the graph.
 * The original completion bridge is borrowed only at a missing-key warmup
 * boundary. ready0 retains all resources; hot replay adds no HOST frontier.
 * mtp selects the original mbuf last_only=True,logits=True compute. The full
 * serial request still has to adopt that private MTP dispatch. */
lie_status lie_qser_graph_step(lie_cuda_qwen_serial *,uint32_t mtp,uint32_t *ready,lie_error *);
lie_status lie_qser_graph_abort(lie_cuda_qwen_serial *,lie_error *);
lie_status lie_qser_graph_close(lie_cuda_qwen_serial *,lie_error *);
lie_status lie_qser_owner(lie_cuda_qwen_serial *,uint32_t failed,lie_error *);
int lie_qser_destination(lie_cuda_qwen_serial *,const void *,size_t,size_t);
lie_status lie_qser_poison(lie_cuda_qwen_serial *,lie_status);
lie_status lie_qser_completed(lie_cuda_qwen_serial *,lie_cuda_completion_ticket,uint64_t,uint64_t,uint32_t *,lie_error *);
lie_status lie_qser_reserve(lie_cuda_qwen_serial *,lie_qss_reservation,lie_error *);
void lie_qser_unreserve(lie_cuda_qwen_serial *,lie_qss_reservation *);
lie_status lie_qser_reserve_profile(lie_cuda_qwen_serial *,lie_qss_reservation *,lie_error *);
lie_status lie_qser_shrink(lie_cuda_qwen_serial *,lie_qss_reservation *,lie_qss_reservation,lie_error *);
/* Original absorb with discarded logits. Suppress the sampler diagnostic and
 * retire HOST eligibility by same-queue order, retaining all actual sources
 * and allocations until a later existing completion or checked cold drain. */
lie_status lie_qser_mtp_step_unused(lie_cuda_qwen_serial *,lie_error *);
lie_status lie_qser_mtp_discard_ordered(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_mtp_ticket,lie_error *);
/* Post-timer unused absorb has submitted every reader on the SAME queue.
 * Release only HOST scratch eligibility, retaining the draft/model allocations
 * and pending source until the next actual consumer frontier/cold drain. */
lie_status lie_qser_decode_final_ordered(lie_cuda_qwen_serial *,lie_error *);
/* Original warm.reset enqueues its zeros without another HOST fence. Retire
 * only same-queue HOST scratch eligibility; model allocations remain owned. */
lie_status lie_qser_prompt_warm_reset_ordered(lie_cuda_qwen_serial *,lie_error *);
/* Original early first-token stop follows the prefill HOST frontier and does
 * not call a decoder. Retire covered scratch at that existing actual point. */
lie_status lie_qser_first_finish(lie_cuda_qwen_serial *,lie_error *);
/* Transfer only a fully submitted, main-buffer-only final unused absorb to
 * the model allocation owner. Its existing sticky guard is read back on the
 * same queue and observed at the next actual sampler, with no extra fence. */
lie_status lie_qser_draft_tail_detach(lie_cuda_qwen_serial_draft *,lie_error *);
lie_status lie_qser_tail_observe(lie_cuda_qwen_serial *,lie_cuda_completion_ticket,lie_error *);
#endif
