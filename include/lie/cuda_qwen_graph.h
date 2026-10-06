/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_GRAPH_H
#define LIE_CUDA_QWEN_GRAPH_H
#include "lie/cuda_qwen_weights.h"
#include "lie/cuda_qwen_state.h"
#include "lie/cuda_hc_prompt.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_graph lie_cuda_qwen_graph;
/* Requested fixed host metadata, excluding allocator/runtime overhead. */
size_t lie_cuda_qwen_graph_storage(void);
/* logits_rows bounds simultaneous vocabulary rows, independently of decoder
 * max_rows. Zero preserves full-window storage; AR sessions request one. */
typedef struct { uint32_t max_rows,capacity,kv_bits,logits_rows;uint64_t device_budget_bytes; } lie_cuda_qwen_graph_options;
typedef struct { uint64_t device_bytes,working_bytes,residual_bytes,logits_bytes; } lie_cuda_qwen_graph_sizes;
typedef enum { LIE_QWEN_HEAD_ALL,LIE_QWEN_HEAD_LAST,LIE_QWEN_HEAD_NONE } lie_cuda_qwen_head_mode;
typedef enum { LIE_QWEN_GRAPH_MORE,LIE_QWEN_GRAPH_PLE,LIE_QWEN_GRAPH_SEALED } lie_cuda_qwen_graph_progress;
typedef struct { lie_cuda_qwen_graph_progress progress;uint32_t layer,ple_ordinal;uint64_t ple_bytes; } lie_cuda_qwen_graph_next;
/* Pure C17 working-set plan from a bound catalogue. Maximum of each stage in
 * PP/TG at max_rows (head at logits_rows), one shared arena, two residual/status
 * banks and logits. logits_rows must be <= max_rows; zero means max_rows.
 * Excludes weights, session state, I/O staging and CUDA/host runtime overhead.
 * QSA/attention scratch is bounded to 256 rows; projections remain wide.
 * Original HC prompt qualification peak also uses the shared working arena.
 * No payload/CUDA access. */
lie_status lie_cuda_qwen_graph_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_graph_options *,lie_cuda_qwen_graph_sizes *,lie_error *);
/* Additive original multi attention graph. Decode scratch covers all admitted
 * rows; prefill retains original 256-row windows. Includes separate immutable
 * DEVICE row/cache tables and pinned HOST staging. Existing size/options
 * layouts and legacy planner are unchanged. No CUDA access in this plan. */
typedef struct { lie_cuda_qwen_graph_sizes graph;uint64_t pinned_bytes; } lie_cuda_qwen_graph_multi_sizes;
lie_status lie_cuda_qwen_graph_multi_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_graph_options *,lie_cuda_qwen_graph_multi_sizes *,lie_error *);
/* Explicit physical cache reserve. options.capacity stays logical; cache
 * loans and numerical strides use capacity + reserve_positions. begin checks
 * both extents before a state hold or table mutation. Legacy reserve is zero. */
lie_status lie_cuda_qwen_graph_multi_plan_reserved(const lie_qwen_model_weights *,const lie_cuda_qwen_graph_options *,uint32_t reserve_positions,lie_cuda_qwen_graph_multi_sizes *,lie_error *);
lie_status lie_cuda_qwen_graph_multi_create_reserved(lie_cuda_qwen_weights *,const lie_cuda_qwen_graph_options *,uint32_t reserve_positions,uint64_t pinned_budget_bytes,lie_cuda_qwen_graph **,lie_error *);
/* Additive dynamic cache selection. Workspace capacity remains the physical
 * limit; ACTIVE state cache loans may have a smaller exact actual capacity.
 * Decode queues the current capacity with the used integer table prefix in
 * the same upload, then current cache pointers in a second upload. No extra
 * stream, allocation or wait at begin/step. State growth must precede begin.
 * Existing fixed-cache constructors and public size layouts are unchanged. */
lie_status lie_cuda_qwen_graph_multi_storage_plan_reserved(const lie_qwen_model_weights *,const lie_cuda_qwen_graph_options *,uint32_t reserve_positions,lie_cuda_qwen_graph_multi_sizes *,lie_error *);
lie_status lie_cuda_qwen_graph_multi_storage_create_reserved(lie_cuda_qwen_weights *,const lie_cuda_qwen_graph_options *,uint32_t reserve_positions,uint64_t pinned_budget_bytes,lie_cuda_qwen_graph **,lie_error *);
/* Same numerical graph, shared arena/queue owner pinned through checked close.
 * Preparation and attached state must use this exact ordered queue. */
lie_status lie_cuda_qwen_graph_multi_storage_create_shared_reserved(lie_cuda_qwen_weights *,const lie_cuda_qwen_graph_options *,uint32_t,uint64_t,lie_cuda_memory *,lie_cuda_qwen_graph **,lie_error *);
/* All text groups must be resident. Owns a weight-store pin until close.
 * Creator thread/device only. Eligible GB10 prompt models qualify HC once per
 * device on a temporary private preparation stream; no inference thread.
 * This blocking startup uses only the admitted arena. Step/begin never wait.
 * Partial initialization failure may retain a poisoned handle for close. */
lie_status lie_cuda_qwen_graph_create(lie_cuda_qwen_weights *,const lie_cuda_qwen_graph_options *,lie_cuda_qwen_graph **,lie_error *);
/* Original-cycle sessions explicitly select this constructor. Check device
 * and pinned budgets before resource creation. Owns one pinned table staging
 * allocation, charged by multi_plan; no additional inference stream/worker.
 * Each original decode begin repacks current cache loans without GPU work.
 * First step queues exact table prefixes on the borrowed state stream before
 * embedding. Every HOST/DEVICE/cache loan stays immutable through READY or
 * failure drain; retire permits reuse. No step allocation or CPU wait. */
lie_status lie_cuda_qwen_graph_multi_create(lie_cuda_qwen_weights *,const lie_cuda_qwen_graph_options *,uint64_t pinned_budget_bytes,lie_cuda_qwen_graph **,lie_error *);
/* Owner/device-only observability, without CUDA payload reads or waits.
 * upmix_submissions counts eligible HC enqueue selections, not completed work
 * or measured speedup. Preparation failure decisions disclose fallback. */
typedef struct { lie_cuda_hc_upmix_qualification upmix;uint64_t upmix_submissions; } lie_cuda_qwen_graph_hc_status;
lie_status lie_cuda_qwen_graph_hc_snapshot(lie_cuda_qwen_graph *,lie_cuda_qwen_graph_hc_status *,lie_error *);
/* Additive write/norm observation; existing upmix status layout is unchanged.
 * Counter covers the HC selections in successfully submitted decoder layers. */
lie_status lie_cuda_qwen_graph_write_norm_snapshot(lie_cuda_qwen_graph *,lie_cuda_hc_write_norm_qualification *,uint64_t *,lie_error *);
/* Attach one ACTIVE state transaction, retaining an external state hold.
 * State geometry/capacity/KV must match. Text RoPE only; mode0 decode/mode1 PP.
 * head selects all/last/no vocabulary rows. NONE is valid only for PP; it
 * runs the final selected HC readout, seals its status and provides no logits
 * loan; vocabulary projection is omitted.
 * ALL refuses a window larger than the admitted logits capacity before holding
 * state. LAST supports the full decoder window with one vocabulary row.
 * No GPU work or publication at begin; caller must eventually seal/retire. */
lie_status lie_cuda_qwen_graph_begin(lie_cuda_qwen_graph *,lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t mode,uint32_t head,lie_error *);
/* One ordered stage per call: embedding, optional PLE, decoder layer, head.
 * No GPU wait or allocation. A PLE stage with NULL/0 input returns PLE without
 * submitting it; resume with its raw gathered triplet in pinned host memory.
 * Keep this host loan immutable through state completion, including failure.
 * This permits caller-owned bounded I/O read-ahead while preceding GPU stages
 * run. A preceding MoE branch stays pinned during PLE waits and is consumed
 * before PLE scratch is overwritten. Decoder layers share mutable HC scratch
 * and defer each new MoE to the next HC. The terminal step copies final streams,
 * folds the last branch and always runs the mixer; requested vocabulary rows
 * alone receive projection. The head/terminal step seals the transaction with
 * the propagated final status. NONE does not bypass decoder error checks.
 * Success means submission/progress, never completed inference. */
lie_status lie_cuda_qwen_graph_step(lie_cuda_qwen_graph *,const void *ple_host,size_t ple_bytes,lie_cuda_qwen_graph_next *,lie_error *);
/* Stops future stages and seals an aborted transaction. Does not cancel or
 * release external I/O loans. Can follow a partial stage-submission failure. */
lie_status lie_cuda_qwen_graph_abort(lie_cuda_qwen_graph *,lie_error *);
/* Logits loan only after READY, zero status and no cancellation. BF16 rows by
 * vocabulary. Valid until retirement; consumer transfers must complete first. */
lie_status lie_cuda_qwen_graph_logits(lie_cuda_qwen_graph *,lie_cuda_span *,uint32_t *rows,lie_error *);
/* READY only: caller has finished all graph-output uses. Releases the graph's
 * state hold, allowing explicit accept/discard. Does not commit by itself. */
lie_status lie_cuda_qwen_graph_retire(lie_cuda_qwen_graph *,lie_error *);
/* Normally inactive only. A poisoned graph with FAILED state may drain its
 * borrowed stream before releasing the hold; failed drains retain everything.
 * All PLE/input/output consumers must be quiescent. Free failure retains the
 * handle/weight pin. Failed preparation-stream retirement also retains the
 * arena/pin/handle. Never destroys a borrowed stream or resets the device. */
lie_status lie_cuda_qwen_graph_close(lie_cuda_qwen_graph **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
