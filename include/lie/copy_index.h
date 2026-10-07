/* SPDX-License-Identifier: MIT */
#ifndef LIE_COPY_INDEX_H
#define LIE_COPY_INDEX_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_COPY_INDEX_ABI 1u
typedef struct lie_copy_index lie_copy_index;
typedef struct {
    uint32_t abi_version,struct_bytes,max_context,min_match,max_nodes;
    size_t metadata_budget_bytes;
} lie_copy_index_options;
typedef struct {
    uint32_t min_match,max_context,max_nodes,indexed,unique_grams;
    size_t metadata_bytes;
} lie_copy_index_status;
/* TensorFold17c73e18 qwen3_5/cuda/decode.py CopyIndex. Exclusive caller,
 * bounded HOST token metadata only. Frozen tuple keys and chronological
 * occurrences implement the original index, not its backward-scan alternative.
 * Positive min_match is the admitted domain. No allocation after create,
 * model/HTTP/GPU operation, thread, implicit clock or RNG. Token equality is
 * signed I32 equality; the enclosing Stream owns vocabulary validation. */
lie_status lie_copy_index_plan(const lie_copy_index_options *,size_t *,lie_error *);
lie_status lie_copy_index_create(const lie_copy_index_options *,lie_copy_index **,lie_error *);
/* Index starts [indexed,len(context)-min_match), excluding the trailing query.
 * Shortening/mutating context never rewinds indexed or rewrites frozen keys. */
lie_status lie_copy_index_update(lie_copy_index *,const int32_t *,uint32_t,lie_error *);
/* Short contexts return before update. Visit matching starts newest first,
 * choose strictly longer continuations, stop at max_nodes, then require at
 * least min_match tokens. Borrowed output expires on propose/close. */
lie_status lie_copy_index_propose(lie_copy_index *,const int32_t *,uint32_t,uint32_t max_nodes,const int32_t **,uint32_t *,lie_error *);
lie_status lie_copy_index_snapshot(lie_copy_index *,lie_copy_index_status *,lie_error *);
void lie_copy_index_close(lie_copy_index **);
#ifdef __cplusplus
}
#endif
#endif
