/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_STATE_H
#define LIE_CUDA_QWEN_STATE_H
#include "lie/qwen_mlx.h"
#include "lie/qwen_ngram.h"
#include "lie/cuda_qmm.h"
#include "lie/cuda_memory.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_state lie_cuda_qwen_state;
typedef struct {
    uint32_t capacity,max_rows,kv_bits,rope_axes; /* kv_bits: 0=BF16, 4=packed U4, 8=I8. */
    uint64_t device_budget_bytes,pinned_budget_bytes;
} lie_cuda_qwen_state_options;
typedef struct {
    uint64_t device_bytes,pinned_bytes,metadata_bytes;
    uint64_t recurrent_bytes,cache_bytes,ple_bytes,control_bytes;
    uint32_t linear_layers,attention_layers,ple_layers;
} lie_cuda_qwen_state_sizes;
typedef struct { lie_cuda_span recurrent[2],convolution[2],k,v,k_scales,v_scales,index_keys,pooled; } lie_cuda_qwen_layer_state;
typedef struct { lie_cuda_span tail[2]; } lie_cuda_qwen_ple_state;
typedef enum { LIE_QWEN_STATE_IDLE,LIE_QWEN_STATE_ACTIVE,LIE_QWEN_STATE_SEALED,LIE_QWEN_STATE_READY,LIE_QWEN_STATE_FAILED,LIE_QWEN_STATE_COMMITTING } lie_cuda_qwen_state_phase;
typedef struct { const lie_cuda_qwen_state *owner;uint64_t generation; } lie_cuda_qwen_state_ticket;
typedef struct {
    uint32_t position,rows,current,holds,cancelled,numerical_status;
    uint64_t generation;
    lie_cuda_qwen_state_phase phase;
} lie_cuda_qwen_state_status;
/* Borrowed views, valid only until resolve/close. The caller's same-stream
 * kernels may read current recurrent/conv/PLE banks and write bank 1-current.
 * KV/index/pooled writes are append-only above the committed frontier (pooled:
 * above floor(position/4)); never change the accepted prefix. Cache planes are
 * zero-initialized at construction; dynamic growth also zeroes new rows.
 * Dynamic cache views also end on successful cache_ensure growth. This is text
 * state, not MTP/vision.
 * With the original cycle constructor, current is PLE parity; decode uses the
 * cycle-owned selected recurrent/conv loans rather than deriving them from it.
 * Device IDs/position are staged by begin. Host tokens/history are immutable
 * and ordered from oldest to newest.
 * Consumer work on another stream/thread (including PLE I/O) requires hold;
 * release only after that consumer completes. Raw CUDA spans are not owned
 * allocations and must never be freed or used after the loan ends. */
typedef struct {
    void *stream;
    lie_cuda_span position,ids,rope;
    const lie_cuda_qwen_layer_state *layers;
    const lie_cuda_qwen_ple_state *ple;
    const int32_t *tokens,*history;
    uint32_t rows,current,history_tokens;
} lie_cuda_qwen_state_view;
/* Pure C17 size calculation; no allocation, payload read or CUDA call. These
 * requested allocations exclude weights, scratch, CUDA context/runtime and
 * allocator overhead. Capacity through 1M is accounting, not context quality.
 * Budgets are checked by create before host/CUDA resource creation. */
lie_status lie_cuda_qwen_state_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,lie_cuda_qwen_state_sizes *,lie_error *);
/* Additive physical reserve; options.capacity remains the logical token limit.
 * KV/index/pool/RoPE storage uses capacity + reserve_positions (0..16).
 * Old constructors/planners use zero reserve and keep their public layouts. */
lie_status lie_cuda_qwen_state_plan_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t reserve_positions,lie_cuda_qwen_state_sizes *,lie_error *);
/* Additive original-profile dynamic cache: initial min(256,physical limit),
 * growth8192 and per-layer zero/copy/retirement on the compute queue. Plans
 * admit fixed state plus maximum cache relocation/pool overhead, not an actual
 * resident-memory measurement. BF16 owns two fixed dummy scale allocations;
 * they stay hidden from numerical descriptors which do not consume scales. */
lie_status lie_cuda_qwen_state_plan_dynamic_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t reserve_positions,lie_cuda_qwen_state_sizes *,lie_error *);
lie_status lie_cuda_qwen_state_create_dynamic_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t reserve_positions,lie_cuda_qwen_state **,lie_error *);
/* Additive shared original-profile owner. Fixed arena and cache planes use
 * this allocator/queue. The state pins memory until checked close; it never
 * closes a borrowed allocator or queue. Its cache allocated/reserved snapshot
 * reports the shared pool scope; accounted/payload remain this slot's cache.
 * Existing constructor and option/status layouts remain unchanged. */
lie_status lie_cuda_qwen_state_create_dynamic_shared_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t,lie_cuda_memory *,lie_cuda_qwen_state **,lie_error *);
/* Dynamic original-profile state physically owns an additional head cache
 * when model configuration has MTP layers, even with drafting disabled.
 * Index0 borrows that auxiliary cache under the same queue/hold/growth loan
 * contract as the main view. Its accepted frontier remains zero in this AR
 * executor; no MTP computation, draft acceptance or prefix commit is exposed.
 * No auxiliary cache is present in legacy fixed constructors or without a
 * model head. The layer's recurrent/convolution loans are empty. */
lie_status lie_cuda_qwen_state_auxiliary_cache_borrow(lie_cuda_qwen_state *,uint32_t index,lie_cuda_qwen_layer_state *,lie_error *);
typedef struct {
    uint32_t capacity,limit;
    uint64_t version,accounted_bytes,payload_bytes,allocated_bytes,reserved_bytes;
} lie_cuda_qwen_cache_status;
/* Owner/device metadata only. capacity/version are published extents; a
 * failed dynamic construction before initial publication reports capacity0.
 * accounted_bytes follows original State.cache_bytes including any owned
 * auxiliary head cache (BF16 dummy scales
 * excluded); payload includes all currently owned/partial cache allocations.
 * allocated/reserved are pool block/segment bytes, excluding fixed state,
 * graph, weights and CUDA runtime. No whole-process resident-memory claim. */
lie_status lie_cuda_qwen_state_cache_snapshot(lie_cuda_qwen_state *,lie_cuda_qwen_cache_status *,lie_error *);
/* IDLE/no holds. Caller chooses whole-prompt/decode-round admission need as in
 * Core._grow; this must not be substituted with per-chunk prefill growth.
 * Actual growth empties wholly idle pool segments after ordered submission.
 * No per-layer device wait/event/worker or accepted-frontier change. Logical
 * begin limits stay unchanged. Current borrowed cache views end on growth. */
lie_status lie_cuda_qwen_state_cache_ensure(lie_cuda_qwen_state *,uint32_t needed,lie_error *);
/* Exact explicit State.resize: IDLE/no loans, capacity in initial..limit and
 * at least the accepted frontier. Same-size resize changes the actual epoch.
 * Does not reset, empty the allocator, wait or publish accepted history. */
lie_status lie_cuda_qwen_state_cache_resize(lie_cuda_qwen_state *,uint32_t capacity,lie_error *);
/* Original complete-cache and one-layer geometry, no allocation/forward. */
lie_status lie_cuda_qwen_state_cache_bytes(lie_cuda_qwen_state *,uint32_t capacity,uint64_t *total,uint64_t *layer,lie_error *);
/* Retired IDLE/no holds only. Reset accepted recurrent/conv/PLE state and
 * history on the same compute queue, retaining cache allocations and their
 * version. Pending decode operands of the retired context are explicitly
 * abandoned; scratch parity and monotonic ticket generations are preserved.
 * No allocation, device drain, worker or new completion source is added.
 * Previously borrowed state views expire. CUDA failure poisons the handle. */
lie_status lie_cuda_qwen_state_reset(lie_cuda_qwen_state *,lie_error *);
/* Original MultiDecoder._shrink for a retired dynamic slot: reset first,
 * then resize to min(256,physical limit) iff capacity>256. Version changes
 * only on an actual resize. Ordered retirement retains idle pool segments;
 * unlike growth it does not call empty_cache. Fixed constructors refuse this
 * operation. Final retained operands/views must no longer have consumers. */
lie_status lie_cuda_qwen_state_recycle(lie_cuda_qwen_state *,lie_error *);
/* All methods are creator-thread/current-device only. Private nondefault
 * compute stream, one fixed-state arena and one pinned control/token allocation.
 * The dynamic constructor also owns its cache pool segments.
 * Initialization zeros recurrent/conv/PLE banks and drains before returning.
 * On partial creation failure, a nonnull poisoned handle must be closed.
 * No inference worker or completion thread is created. */
lie_status lie_cuda_qwen_state_create(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,lie_cuda_qwen_state **,lie_error *);
lie_status lie_cuda_qwen_state_create_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t reserve_positions,lie_cuda_qwen_state **,lie_error *);
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *,lie_cuda_qwen_state_status *,lie_error *);
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *,lie_cuda_qwen_state_view *,lie_error *);
/* Immutable geometry/options loans under the same owner/lifetime contract. */
lie_status lie_cuda_qwen_state_configuration(lie_cuda_qwen_state *,const lie_qwen_mlx_config **,const lie_cuda_qwen_state_options **,lie_error *);
/* Creator/current-device observation under the configuration loan contract. */
lie_status lie_cuda_qwen_state_cache_capacity(lie_cuda_qwen_state *,uint32_t *,lie_error *);
lie_status lie_cuda_qwen_state_hold(lie_cuda_qwen_state *,lie_error *);
lie_status lie_cuda_qwen_state_release(lie_cuda_qwen_state *,lie_error *);
/* Copies/validates IDs, forms private raw PLE history, then stages IDs/frontier
 * asynchronously. No allocation or publication. The ticket never wraps.
 * Success means submitted; all state and external work remain pinned. */
lie_status lie_cuda_qwen_state_begin(lie_cuda_qwen_state *,const int32_t *,uint32_t,lie_cuda_qwen_state_ticket *,lie_error *);
lie_status lie_cuda_qwen_state_cancel(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,lie_error *);
/* After the full graph and candidate PLE tails have been enqueued on the
 * borrowed stream, copy its final propagated U32 status and record completion.
 * Empty status explicitly seals an aborted submission without reading status.
 * The scalar loan lasts through completion. No commit or synchronous wait.
 * The model owner must ensure this status covers every candidate producer. */
lie_status lie_cuda_qwen_state_seal(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,lie_cuda_span,lie_error *);
/* Nonblocking device-event observation. Not an eventfd/reactor bridge: the
 * future model reactor must arrange notification and error observation.
 * Numerical failure and cancellation retain READY candidates for discard;
 * CUDA failures poison the owner and retain allocations for close. */
lie_status lie_cuda_qwen_state_poll(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t *done,lie_error *);
/* READY only, no external holds. accept=1 publishes the whole window, swapping
 * every recurrent/conv/PLE bank and advancing history/frontier together for
 * the old eager constructor. Original cycle decode instead admits COMMITTING;
 * poll completes acceptance before publishing history/PLE/frontier, retaining
 * selected recurrent/conv banks and pending scratch as documented in
 * cuda_qwen_cycle.h. No next window or close is allowed during COMMITTING.
 * accept=0 discards it. Prefix acceptance/MTP replay is a separate operation,
 * not implemented by treating a partial window as fully accepted. */
lie_status lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t accept,lie_error *);
/* IDLE or FAILED, without external holds. Drain before freeing resources;
 * failed drain/free/destroy retains the handle for retirement. No implicit
 * cancellation of live I/O, stream destruction or device reset. */
lie_status lie_cuda_qwen_state_close(lie_cuda_qwen_state **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
