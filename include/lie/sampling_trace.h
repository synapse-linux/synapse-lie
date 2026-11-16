/* SPDX-License-Identifier: MIT */
#ifndef LIE_SAMPLING_TRACE_H
#define LIE_SAMPLING_TRACE_H
#include "lie/core_sampling_observer.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SAMPLING_TRACE_ABI 1u
#define LIE_SAMPLING_TRACE_FILE "sampling.trace"
#define LIE_SAMPLING_SELECTION_FILE "sampling-selection.json"
#define LIE_SAMPLING_SELECTION_MAX_TOKENS 16u
#define LIE_SAMPLING_TRACE_MAX_BYTES (UINT64_C(64) * 1024 * 1024 * 1024)
#define LIE_SAMPLING_TRACE_MAX_RECORD (64u * 1024u * 1024u)
#define LIE_SAMPLING_TRACE_MAX_EVENTS (4u * 1024u * 1024u)
typedef struct lie_sampling_trace lie_sampling_trace;
typedef struct {
  uint32_t abi_version, struct_bytes;
  uint64_t max_bytes, max_events;
  uint32_t max_record_bytes;
} lie_sampling_trace_options;
typedef struct {
  uint32_t abi_version, struct_bytes;
  uint64_t bytes_written, events_seen, events_written, decisions_written, dropped;
  uint32_t failed, limit_reached, finished, complete;
  int32_t system_error;
} lie_sampling_trace_info;
void lie_sampling_trace_options_init(lie_sampling_trace_options *);
void lie_sampling_trace_info_init(lie_sampling_trace_info *);
/* Create an exclusive 0600 file under an existing owner-only directory FD.
 * No overwrite, symlink following, model access, process or worker is created.
 * Scratch is allocated once and bounded by max_record_bytes (default 8 MiB).
 * Only this writer's synchronous callback borrows sampler data. Its limits or
 * I/O failures never throw, retry inference or alter a numerical result.
 * The trace includes private IDs/history/rows; keep it private. FNV framing is
 * truncation/error detection, not cryptographic authentication. Bind collected
 * artifacts with the qualification inventory's cryptographic hash as usual. */
lie_status lie_sampling_trace_openat(int directory_fd,
    const lie_sampling_trace_options *, lie_sampling_trace **, lie_error *);
/* Opt-in partial capture. An immutable 1..16 unique token-ID policy is copied
 * before observer installation. Only matching DECISION events are serialized;
 * all source callbacks are counted, up to LIE_CORE_SAMPLING_MAX_EVENTS. The
 * options bound selected records/bytes. A separate exclusive private policy
 * sidecar declares partial coverage. No EOS constants or sampler changes.
 * Use close_selected: the full-trace complete flag is ALWAYS false. */
lie_status lie_sampling_trace_open_selectedat(int directory_fd,
    const lie_sampling_trace_options *, const uint32_t *tokens, size_t count,
    lie_sampling_trace **, lie_error *);
/* Same partial capture with an explicit 1..LIE_CORE_SAMPLING_MAX_EVENTS source
 * callback budget. It does not change the record/byte/scratch limits or allocate
 * per callback. The ordinary selected opener uses the full source ceiling.
 * A source-budget failure remains an incomplete capture at close. */
lie_status lie_sampling_trace_open_selected_boundedat(int directory_fd,
    const lie_sampling_trace_options *, const uint32_t *tokens, size_t count,
    uint64_t max_source_events, lie_sampling_trace **, lie_error *);
/* Copy this configuration into an idle core before admitting work. The trace
 * must outlive every callback. A live snapshot is synchronized; no raw sampler
 * rows or request text are returned through this API. */
lie_status lie_sampling_trace_observer(lie_sampling_trace *,
    lie_core_sampling_observer *, lie_error *);
lie_status lie_sampling_trace_snapshot(lie_sampling_trace *,
    lie_sampling_trace_info *, lie_error *);
/* Caller must first remove the observer on an idle core, or join/destroy the
 * stopped core owner. Supply its final sampling snapshot taken before destroy.
 * This call writes a terminal record, fsyncs/closes the owned FD and frees the
 * writer even on I/O failure; output retains the failure, never a false success.
 * Invalid arguments preserve handle/output. A readable complete trace requires
 * decisions, matching callback counts and no missing/capped/failed scope. A
 * healthy empty trace is well framed but does not qualify any inference.
 * Capture timings include overhead and never qualify throughput. */
lie_status lie_sampling_trace_close(lie_sampling_trace **,
    const lie_core_sampling_info *, lie_sampling_trace_info *, lie_error *);
/* Selection completeness is distinct from full-inference coverage and may
 * include zero matching decisions (which proves no inference). Both artifacts
 * plus successful final I/O and the physical witness need independent binding.
 * Source gaps/caps/count mismatches are failures. Calling the wrong close API
 * refuses without consuming the handle or modifying output. */
lie_status lie_sampling_trace_close_selected(lie_sampling_trace **,
    const lie_core_sampling_info *, lie_sampling_trace_info *,
    bool *selection_complete, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
