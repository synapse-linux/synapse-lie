/* SPDX-License-Identifier: MIT */
#ifndef LIE_WEIGHT_RUNS_H
#define LIE_WEIGHT_RUNS_H
#include "lie/weights.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_WEIGHT_AHEAD_WORKERS 8u
#define LIE_WEIGHT_AHEAD_RUN (128ull*1024u*1024u)
#define LIE_WEIGHT_AHEAD_GAP (1ull*1024u*1024u)
typedef struct {uint64_t key;lie_weight_source source;} lie_weight_run_item;
typedef struct {uint32_t first,count;lie_weight_source source;} lie_weight_run;
/* Metadata-only original ReadAhead grouping. The caller has already removed
 * keys that are queued. Files follow first occurrence; each file is sorted
 * stably by offset, then split at gap>1 MiB or incoming end-first begin>128 MiB.
 * A single larger tensor remains one run, exactly as in the original.
 * Each file object denotes one original shard path and stays borrowed.
 * Workspace/output/input must be disjoint. No allocation, worker or payload
 * read occurs here. max_items bounds the complete metadata envelope. */
lie_status lie_weight_runs_workspace(uint32_t max_items,size_t *,lie_error *);
lie_status lie_weight_runs_build(const lie_weight_run_item *,uint32_t count,
    uint32_t max_items,void *workspace,size_t workspace_bytes,
    lie_weight_run_item *ordered,lie_weight_run *runs,uint32_t *run_count,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
