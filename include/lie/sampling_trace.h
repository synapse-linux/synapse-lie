/* SPDX-License-Identifier: MIT */
#ifndef LIE_SAMPLING_TRACE_H
#define LIE_SAMPLING_TRACE_H
#include "lie/core_sampling_observer.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SAMPLING_TRACE_ABI 1u
#define LIE_SAMPLING_TRACE_FILE "sampling.trace"
#define LIE_SAMPLING_TRACE_MAX_BYTES (UINT64_C(64) * 1024 * 1024 * 1024)
#define LIE_SAMPLING_TRACE_MAX_RECORD (64u * 1024u * 1024u)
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
#ifdef __cplusplus
}
#endif
#endif
