/* SPDX-License-Identifier: MIT */
#ifndef LIE_GRAMMAR_CONSTRAINT_H
#define LIE_GRAMMAR_CONSTRAINT_H
#include "lie/executor.h"
#include "lie/stream.h"
#include "lie/grammar_spec.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GRAMMAR_CONSTRAINT_ABI 1u
typedef struct lie_grammar_constraint_compiler lie_grammar_constraint_compiler;
typedef struct lie_grammar_constraint lie_grammar_constraint;
typedef struct {
    uint32_t abi_version,struct_bytes,vocabulary;
    const char *tokenizer_info_json;
    size_t tokenizer_info_bytes,maximum_spec_bytes,metadata_budget_bytes;
} lie_grammar_constraint_compiler_options;
typedef struct {
    uint32_t abi_version,struct_bytes,maximum_rows;
    int32_t think_end; /* -1: active from the first generated token. */
    size_t metadata_budget_bytes;
} lie_grammar_constraint_options;
typedef struct {
    uint32_t rows,constrained_rows,words;
    const int32_t *tokens,*parents;
    const uint32_t *indices; /* constrained rows, in kept window order */
    const int32_t *bits; /* contiguous [constrained_rows,words], original I32 bits */
    uint64_t generation;
} lie_grammar_constraint_window;
typedef struct {
    uint32_t vocabulary,words,maximum_rows,active,finished,failed,holds;
    size_t metadata_bytes;
    uint64_t windows,input_rows,kept_rows,constrained_rows,advanced_tokens;
    uint64_t compiled_grammar_estimated_bytes;
    uint32_t external_matcher_exact_bytes_known; /* 0: upstream does not expose it. */
} lie_grammar_constraint_status;
typedef struct {
    uint32_t vocabulary,constraints,max_threads;
    size_t metadata_bytes,serialized_tokenizer_bytes,maximum_spec_bytes;
    uint64_t cache_limit_bytes,cache_estimated_bytes;
    uint32_t external_runtime_exact_bytes_known;
} lie_grammar_constraint_compiler_status;
/* Shared model-independent C17 control, optional original XGrammar v0.2.8.
 * The serialized TokenizerInfo must come from the SAME original HF tokenizer,
 * logits width and stop IDs. No reconstructed toy grammar or tokenizer.
 * Compilation is mutex serialized, original max_threads8/cache256MiB;
 * JSON is object-schema and max_whitespace32, with original compiler defaults.
 * Runtime owns no Python, CUDA queue, inference worker or model forward.
 * Finite metadata ceilings cover first-party C storage ONLY. XGrammar exposes
 * cache/compiled estimates, not exact tokenizer/matcher live allocation bytes;
 * the separate unknown flag prevents claiming an exact aggregate memory fit. */
lie_status lie_grammar_constraint_compiler_create(const lie_grammar_constraint_compiler_options *,lie_grammar_constraint_compiler **,lie_error *);
size_t lie_grammar_constraint_compiler_storage(void);
lie_status lie_grammar_constraint_compiler_snapshot(lie_grammar_constraint_compiler *,lie_grammar_constraint_compiler_status *,lie_error *);
/* Verify this original TokenizerInfo's stop IDs against the checkpoint's
 * ordered original list, before a reply is created. No matcher or CUDA work. */
lie_status lie_grammar_constraint_compiler_stops(lie_grammar_constraint_compiler *,const int32_t *,uint32_t,lie_error *);
/* Original refusal preflight: compile/cache the same spec without constructing
 * a matcher/reply/window. Actual reply creation reuses this model compiler. */
lie_status lie_grammar_constraint_compiler_validate_spec(lie_grammar_constraint_compiler *,const lie_grammar_spec *,lie_error *);
lie_status lie_grammar_constraint_compiler_close(lie_grammar_constraint_compiler **,lie_error *);
lie_status lie_grammar_constraint_plan(const lie_grammar_constraint_options *,uint32_t vocabulary,size_t *,lie_error *);
lie_status lie_grammar_constraint_create(lie_grammar_constraint_compiler *,const lie_grammar_spec *,const lie_grammar_constraint_options *,lie_grammar_constraint **,lie_error *);
/* Exact Constraint._window DFS: pending root is already accepted; inactive
 * paths activate AFTER think_end; each accepted draft is rolled back once,
 * including a terminating stop draft which is NOT retained. Children retain
 * original sibling order, final rows/parents/bits original ascending order.
 * No TraverseDraftTree shortcut. Valid parent-first trees, <=maximum_rows.
 * All scratch is admitted once; no C allocation while walking/advancing.
 * Upstream matcher may allocate internally, as in the reference.
 * An upstream failure poisons this reply only, including partial mutations.
 * Output loans expire on the next window/advance/close. */
lie_status lie_grammar_constraint_prepare(lie_grammar_constraint *,const int32_t *tokens,const int32_t *parents,uint32_t,lie_grammar_constraint_window *,lie_error *);
/* Check a borrowed prepared window's owner, exact descriptors and generation.
 * Any later prepare/advance invalidates it. No matcher operation or mutation. */
lie_status lie_grammar_constraint_window_validate(lie_grammar_constraint *,const lie_grammar_constraint_window *,lie_error *);
/* Concrete original Stream pending+draft preparation. Trims its proposal list
 * BEFORE any forward. On matcher failure, marks only this Stream failed and
 * returns failed=1/LIE_OK, preserving the original per-request failure scope.
 * Caller must remove that request's held GDN rows and finish its physical slot.
 * Structural/lifetime/Stream errors are returned, never mislabeled grammar
 * failures. No CUDA mask is applied by this HOST metadata operation. */
lie_status lie_grammar_constraint_stream_prepare(lie_grammar_constraint *,lie_stream *,lie_grammar_constraint_window *,uint32_t *failed,lie_error *);
lie_status lie_grammar_constraint_advance(lie_grammar_constraint *,const int32_t *,uint32_t,lie_error *);
lie_status lie_grammar_constraint_snapshot(lie_grammar_constraint *,lie_grammar_constraint_status *,lie_error *);
lie_status lie_grammar_constraint_hold(lie_grammar_constraint *,lie_error *);
lie_status lie_grammar_constraint_release(lie_grammar_constraint *,lie_error *);
lie_status lie_grammar_constraint_close(lie_grammar_constraint **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
