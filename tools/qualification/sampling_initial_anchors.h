/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SAMPLING_INITIAL_ANCHORS_H
#define LIE_QUALIFICATION_SAMPLING_INITIAL_ANCHORS_H
#include "lie/core_sampling_observer.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SAMPLING_INITIAL_ANCHOR_ABI 1u
#define LIE_SAMPLING_INITIAL_ANCHOR_FILE "sampling-initial-targets.jsonl"
#define LIE_SAMPLING_INITIAL_ANCHOR_MAX_JOBS 65536u
typedef struct lie_sampling_initial_anchors lie_sampling_initial_anchors;
typedef struct {
  uint32_t abi_version, struct_bytes, max_jobs;
  uint64_t max_bytes, max_source_events;
} lie_sampling_initial_anchor_options;
typedef struct {
  uint32_t abi_version, struct_bytes;
  uint64_t bytes_written, source_events, jobs, anchors;
  uint64_t late_targets, deferred_targets, forced_targets;
  uint32_t failed, limit_reached, finished, source_coverage;
  int32_t system_error;
} lie_sampling_initial_anchor_info;
void lie_sampling_initial_anchor_options_init(lie_sampling_initial_anchor_options *);
void lie_sampling_initial_anchor_info_init(lie_sampling_initial_anchor_info *);
/* Qualification-only prototype, not a production caller. Exclusive private
 * metadata file; no full logit/history rows, model calls or sampler changes.
 * One bounded synchronous observation is saved for each job's first TARGET.
 * RNG words/token IDs are PRIVATE. FNV hashes are fingerprints, not integrity
 * authentication; bind artifacts with the qualification SHA256 inventory.
 * Optional forward is copied, invoked exactly once for every callback, even
 * after this sink fails. Its context must outlive this object. The caller must
 * qualify BOTH sinks independently. max_events is the tighter source bound.
 * Installation is allowed only on an idle core; remove/join it before close. */
lie_status lie_sampling_initial_anchors_openat(int directory_fd,
    const lie_sampling_initial_anchor_options *,
    const lie_core_sampling_observer *forward,
    lie_sampling_initial_anchors **, lie_error *);
lie_status lie_sampling_initial_anchors_observer(lie_sampling_initial_anchors *,
    lie_core_sampling_observer *, lie_error *);
lie_status lie_sampling_initial_anchors_snapshot(lie_sampling_initial_anchors *,
    lie_sampling_initial_anchor_info *, lie_error *);
/* Same source/lifetime preconditions as the existing sampling trace writer.
 * Failed/capped/missing/late/deferred/forced initial observations remain
 * failures, never numerical retries. Source coverage is distinct from final
 * fsync/close: inspect the actual return, producer exit and final inventory.
 * A successful empty file is not inference qualification. Invalid arguments
 * preserve handle/output; valid close frees the writer even on I/O failure. */
lie_status lie_sampling_initial_anchors_close(lie_sampling_initial_anchors **,
    const lie_core_sampling_info *, lie_sampling_initial_anchor_info *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
