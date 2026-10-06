/* SPDX-License-Identifier: MIT */
#ifndef LIE_SAMPLING_GROUPS_H
#define LIE_SAMPLING_GROUPS_H
#include "lie/draft.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SAMPLING_GROUPS_ABI 1u
typedef struct {
    uint32_t candidates,rows,count;
    uint32_t members[LIE_DRAFT_MAX_SLOTS],row_offsets[LIE_DRAFT_MAX_SLOTS+1];
} lie_sampling_group;
typedef struct {
    uint32_t abi_version,struct_bytes,streams,source_rows,vocabulary;
    const int32_t *starts;
    const lie_draft_sampling *sampling;
} lie_sampling_groups_args;
typedef struct {
    uint32_t streams,groups,nucleus_count;
    uint32_t starts[LIE_DRAFT_MAX_SLOTS+1],nucleus[LIE_DRAFT_MAX_SLOTS];
    lie_sampling_group group[LIE_DRAFT_MAX_SLOTS];
} lie_sampling_groups;
/* Original cuda.sampling.sample_streams insertion order. Nucleus streams
 * execute first in stream order; then every group launches before any group
 * readback. candidates0 means BF16 greedy argmax; vocabulary means full F32;
 * otherwise original unsorted top-k. Each group's members and packed offsets
 * preserve original concatenation and per-stream positions/sampling slices.
 * A sole member borrows its source slice; multiple members require original
 * BF16 concatenation. Metadata only, no allocation/device/sample execution.
 * Success copies descriptors; invalid/aliased inputs leave output unchanged. */
lie_status lie_sampling_groups_plan(const lie_sampling_groups_args *,lie_sampling_groups *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
