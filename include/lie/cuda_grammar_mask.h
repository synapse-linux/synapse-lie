/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GRAMMAR_MASK_H
#define LIE_CUDA_GRAMMAR_MASK_H
#include "lie/grammar_constraint.h"
#include "lie/cuda_memory.h"
#include "lie/cuda_completion.h"
#include "lie/cuda_grammar_ops.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_grammar_mask lie_cuda_grammar_mask;
typedef struct {
    uint32_t abi_version,struct_bytes,vocabulary,maximum_rows,maximum_columns;
    uint64_t device_budget_bytes,pinned_budget_bytes;
    size_t metadata_budget_bytes;
} lie_cuda_grammar_mask_options;
typedef struct {uint64_t device_bytes,pinned_bytes;size_t metadata_bytes;uint32_t vocabulary,words,maximum_rows,maximum_columns;} lie_cuda_grammar_mask_sizes;
typedef enum {LIE_GMASK_IDLE,LIE_GMASK_BITS,LIE_GMASK_ROWS,LIE_GMASK_SUBMITTED,LIE_GMASK_FAILED} lie_cuda_grammar_mask_phase;
typedef struct {
    lie_cuda_grammar_mask_phase phase;
    uint32_t holds,needs_drain,shifts_cached,partial,rows,constrained_rows,columns;
    uint64_t calls,skipped,kernel_submissions,device_copy_submissions,host_frontiers,completed_masks;
    uint64_t handoff_generation;
    uint64_t device_bytes_allocated,pinned_bytes_allocated;
    uint32_t allocator_pinned;
} lie_cuda_grammar_mask_status;
/* Original TensorFold Constraint._mask_torch, BF16 logits, nonnegative vocab
 * offset, little-endian I32 words. One reusable owner PER constraint/device,
 * preserving its lazy cached arange8. Uses the SAME allocator stream and
 * completion bridge as inference. No added worker/event/queue or model op.
 * Finite private arena/pinned/metadata ceilings; no C allocation in begin/step.
 * The optional XGrammar matcher and its unknown opaque bytes are separate.
 * A partial create may return a closable poisoned owner. */
lie_status lie_cuda_grammar_mask_plan(const lie_cuda_grammar_mask_options *,lie_cuda_grammar_mask_sizes *,lie_error *);
lie_status lie_cuda_grammar_mask_create(lie_cuda_memory *,lie_cuda_completion *,const lie_cuda_grammar_mask_options *,lie_cuda_grammar_mask **,lie_error *);
lie_status lie_cuda_grammar_mask_sizes_get(lie_cuda_grammar_mask *,lie_cuda_grammar_mask_sizes *,lie_error *);
/* Copy HOST grammar metadata privately, then original lazy arange, bits H2D,
 * checked original .to(device) HOST frontier, unpack/AND/cast/pad. Partial masks
 * retain the separate original row-index H2D HOST frontier, gather -> invert ->
 * contiguous clone -> masked_fill_ -> scatter. Full masks invert -> fill in place.
 * No-mask windows submit nothing. All operators validate before any submission.
 * Structural refusal is atomic; uncertain runtime failure retains poisoned loans.
 * Window bits/indices can expire after begin; DEVICE logits/guard must survive
 * take or checked abort, and callers serialize every user of this completion. */
lie_status lie_cuda_grammar_mask_begin(lie_cuda_grammar_mask *,lie_cuda_span logits,uint32_t columns,uint32_t offset,
    const lie_grammar_constraint_window *,lie_cuda_span guard,lie_error *);
/* Nonblocking. submitted=1 means original mask operators ENQUEUED, not GPU
 * completion. Parent may now sample on the SAME queue and existing bridge. */
lie_status lie_cuda_grammar_mask_observe(lie_cuda_grammar_mask *,uint32_t *submitted,lie_error *);
/* No extra final mask event. Refuses until the SAME bridge is IDLE after a
 * strictly newer successfully checked/retired generation, covering all ordered
 * mask submissions (normally parent sampling). Caller assertions alone do not
 * retire GPU loans. No-mask take needs no parent generation. */
lie_status lie_cuda_grammar_mask_take(lie_cuda_grammar_mask *,lie_error *);
lie_status lie_cuda_grammar_mask_snapshot(lie_cuda_grammar_mask *,lie_cuda_grammar_mask_status *,lie_error *);
lie_status lie_cuda_grammar_mask_hold(lie_cuda_grammar_mask *,lie_error *);
lie_status lie_cuda_grammar_mask_release(lie_cuda_grammar_mask *,lie_error *);
/* Failure/shutdown drains only this borrowed queue. Retires ONLY its own
 * transfer ticket, never a parent's sampling ticket; no rollback of already
 * mutated logits. A failed drain retains all resources. Permanently poisoned. */
lie_status lie_cuda_grammar_mask_abort(lie_cuda_grammar_mask *,lie_error *);
lie_status lie_cuda_grammar_mask_close(lie_cuda_grammar_mask **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
