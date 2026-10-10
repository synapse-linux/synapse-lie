/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_H
#define LIE_CUDA_QWEN_SERIAL_H
#include "lie/cuda_qwen_serial_resources.h"
#include "lie/cuda_completion.h"
#include "lie/qwen_ple_pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_SERIAL_ABI 1u
typedef struct lie_cuda_qwen_serial lie_cuda_qwen_serial;
typedef enum {
    LIE_QSER_IDLE,LIE_QSER_STAGE,LIE_QSER_PLE,LIE_QSER_RUNNABLE,
    LIE_QSER_OUTPUT,LIE_QSER_ACCEPTABLE,LIE_QSER_COMMITTED,LIE_QSER_FAILED
} lie_cuda_qwen_serial_phase;
typedef struct {
    uint32_t abi_version,struct_bytes;
    /* These are the entire family envelope, including controller controls,
     * temporary peak, pinned status and metadata; weights/runtime excluded. */
    lie_cuda_qwen_serial_resource_options resources;
    uint32_t prefetch;
} lie_cuda_qwen_serial_options;
typedef struct {
    lie_cuda_qwen_serial_resource_layout resources;
    uint64_t controls_bytes,temporary_bytes,device_bytes,pinned_bytes,metadata_bytes;
    uint32_t max_rows,twin;
} lie_cuda_qwen_serial_sizes;
typedef struct {const lie_cuda_qwen_serial *owner;uint64_t generation;} lie_cuda_qwen_serial_ticket;
typedef struct {
    uint32_t abi_version,struct_bytes,prefill,logits,rows,next_rows;
    const int32_t *tokens,*next_tokens;
} lie_cuda_qwen_serial_window;
typedef struct {
    uint32_t rows,logit_rows,vocabulary,position,prefill;
    lie_cuda_span logits,streams,guard;
    void *stream;
} lie_cuda_qwen_serial_output;
typedef struct {
    lie_cuda_qwen_serial_phase phase;
    uint32_t twin,children,rows,layer,position,output_borrowed,resource_borrowed,io_pending,closing,poll_required,kept,kept_active,prefill,prefill_active,cache,cache_active,cached_prefixes,sample,sample_active,draft,draft_active,draft_source_pending,decode,decode_active;
    uint32_t prompt_warm,prompt_warm_active,fallback,fallback_active,lazy_twin,request,request_active,tail_pending;
    uint64_t generation,windows,commits,ple_reads,prefetches,stage_queries;
    uint64_t device_bytes,pinned_bytes,metadata_bytes;
    uint64_t family_device_bytes,family_pinned_bytes,family_metadata_bytes;
} lie_cuda_qwen_serial_status;
/* Metadata only: complete resources plus exact controller reservations and
 * maximum original prefill/preparation temporary request. No payload/SDK/GPU.
 * twin owns only State and controller; main/prompt buffers remain shared. */
lie_status lie_cuda_qwen_serial_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_serial_options *,uint32_t twin,lie_cuda_qwen_serial_sizes *,lie_error *);
/* Original world1 MLX text Engine resources and private common compute owner.
 * Borrowed model/catalogue/direct/pipeline/completion outlive checked close. Existing queue and
 * completion are used exclusively for actual sampling/frontiers: no new queue,
 * completion event or inference worker. Partial failure retains a closable owner.
 * This primitive owner does not yet implement the full request/graph startup. */
lie_status lie_cuda_qwen_serial_create(lie_cuda_qwen_weights *,lie_cuda_memory *,lie_io *,lie_qwen_ple_pipeline *,lie_cuda_completion *,const lie_cuda_qwen_serial_options *,lie_cuda_qwen_serial **,lie_error *);
lie_status lie_cuda_qwen_serial_twin(lie_cuda_qwen_serial *,lie_cuda_qwen_serial **,lie_error *);
/* Whole-window admission before State/staging changes. accepted0 retains no
 * new loan. IDs are copied into finite owner storage on acceptance. Original
 * prompt read-ahead precedes current stage/gather, with history after all rows.
 * Only original prompt windows may forecast a next prompt piece. */
lie_status lie_cuda_qwen_serial_begin(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_window *,lie_cuda_qwen_serial_ticket *,uint32_t *accepted,lie_error *);
/* One bounded owner step: query previous original stage event, transfer IDs,
 * observe PLE, enqueue embed/one layer/final head. All numerical work stays on
 * the original queue. STAGE requires a reactor polling deadline (1ms); PLE
 * waits use the shared pipeline wake. No busy wait or per-layer host frontier. */
lie_status lie_cuda_qwen_serial_step(lie_cuda_qwen_serial *,lie_error *);
/* OUTPUT loans are QUEUED DEVICE views, never completed HOST/model evidence.
 * Mask/capture/sampling consumers use the exact queue and supplied guard.
 * logits=True queues diagnostic readback before the original sampler frontier;
 * it does not arm or wait on a separate forward event. */
lie_status lie_cuda_qwen_serial_output_get(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_ticket,lie_cuda_qwen_serial_output *,lie_error *);
/* Retire after all consumers using the original completion's latest checked
 * later generation. A READY point is observed without retiring another owner's
 * completion; already retired IDLE points remain valid only at that generation.
 * For a no-logits output requiring an explicit HOST qualification frontier,
 * first call on IDLE queues its diagnostic and returns ready0; record a later
 * original completion before retry. ready0 retains the output loan. Fault
 * retains every loan for checked abort. */
lie_status lie_cuda_qwen_serial_output_retire(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_ticket,lie_cuda_completion_ticket,uint32_t *ready,lie_error *);
/* Original intermediate prefill has no sampling HOST frontier. Only logits=False:
 * caller has queued all DEVICE clones/MTP consumers on the same stream before
 * releasing the output. This releases HOST eligibility only; actual allocations
 * and exclusive scratch remain retained through final completion/drain. */
lie_status lie_cuda_qwen_serial_output_retire_ordered(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_ticket,lie_error *);
lie_status lie_cuda_qwen_serial_commit(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_ticket,uint32_t keep,lie_error *);
/* Reset original conv/rec/tail/history/positions; do not clear attention KV.
 * Retains family scratch and orders reset before following compute. */
lie_status lie_cuda_qwen_serial_reset(lie_cuda_qwen_serial *,lie_error *);
/* Final own-queue consumer retirement: IDLE/COMMITTED with no output/I/O loan.
 * First call queues final guard readback and returns ready0; caller records the
 * existing completion after that (original end-of-generation HOST frontier).
 * Later call observes that exact fresh point, covering final commit/readback.
 * No hot-path wait. The completion point is borrowed, never retired here. */
lie_status lie_cuda_qwen_serial_finish(lie_cuda_qwen_serial *,lie_cuda_completion_ticket,uint32_t *ready,lie_error *);
lie_status lie_cuda_qwen_serial_snapshot(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_status *,lie_error *);
int lie_cuda_qwen_serial_fd(const lie_cuda_qwen_serial *,uint32_t io,uint32_t kind);
/* Fault/cancellation shutdown only: callers first abort external sampler/mask/
 * capture users. Refuse an externally ARMED/READY bridge or another twin's loan.
 * Cancel/observe/release own I/O; drain only this borrowed queue before releasing
 * retained output/resources. Pending I/O/failing drain retains the owner. */
lie_status lie_cuda_qwen_serial_abort(lie_cuda_qwen_serial *,lie_error *);
lie_status lie_cuda_qwen_serial_close(lie_cuda_qwen_serial **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
