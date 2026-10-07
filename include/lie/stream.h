/* SPDX-License-Identifier: MIT */
#ifndef LIE_STREAM_H
#define LIE_STREAM_H
#include "lie/executor.h"
#include "lie/copy_index.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_STREAM_ABI 1u
typedef struct lie_stream lie_stream;
typedef int (*lie_stream_emit)(void *,const int32_t *,uint32_t);
typedef struct {
    uint32_t abi_version,struct_bytes,prompt_rows,count,depth,vocabulary,draft,stop_eos;
    const int32_t *prompt;
    lie_stream_emit emit;
    void *user;
    size_t metadata_budget_bytes;
} lie_stream_options;
typedef struct {
    uint64_t rounds,drafted,accepted,prefill_ns,decode_ns;
    uint32_t min_rows,cached;
} lie_stream_stats;
typedef struct {
    double prefill_s,decode_s;
    uint64_t rounds,drafted,accepted;
    uint32_t drafts,cached,min_rows;
} lie_stream_original_stats;
typedef struct {
    uint32_t prompt_rows,count,depth,vocabulary,draft,stop_eos;
    uint32_t outputs,context_rows,committed,proposals,owed,started,done,error;
    lie_stream_stats stats;
} lie_stream_status;
typedef struct {size_t metadata_bytes;lie_copy_index_status copies;} lie_stream_resources;
/* Original CUDA Stream bookkeeping, shared by every client. Bounded HOST
 * metadata only; prompt is copied at admission. No model forward, sampling,
 * worker, device, allocation during take/count/commit/window or implicit clock.
 * Exclusive caller; supplied timestamps are monotonic nanoseconds. */
lie_status lie_stream_plan(const lie_stream_options *,size_t *,lie_error *);
lie_status lie_stream_create(const lie_stream_options *,lie_stream **,lie_error *);
/* Optional original CopyIndex, prepared once before admission timing/start.
 * Plan returns TOTAL Stream+index storage; prepare uses the Stream's existing
 * total metadata ceiling. Disabled Streams allocate no index. continued()
 * deliberately starts with no index, as the original newly admitted Stream. */
lie_status lie_stream_copy_plan(const lie_stream_options *,uint32_t min_match,size_t *,lie_error *);
lie_status lie_stream_copy_prepare(lie_stream *,uint32_t min_match,lie_error *);
lie_status lie_stream_resources_get(lie_stream *,lie_stream_resources *,lie_error *);
/* After first collective MTP absorption, before take: temporarily append fresh
 * accepted tokens to context, propose(max(room,min_match)), clip to room, then
 * remove the temporary context extension. Preserves the original minimum-match
 * rule even when room<min_match. Output is borrowed until propose/close; no
 * output/count/context publication, callback, allocation or model operation. */
lie_status lie_stream_copy_propose(lie_stream *,const int32_t *fresh,uint32_t,uint32_t room,const int32_t **,uint32_t *,lie_error *);
lie_status lie_stream_start(lie_stream *,uint64_t now_ns,lie_error *);
/* Same original out/context extension, accepted count, owed-prefix check,
 * fresh-only emission and error/stop/count/EOS completion order. Validation
 * precedes mutation; callback output cannot be rolled back or replayed.
 * Original MultiDecoder supplies at most remaining count and depth+1 rows. */
lie_status lie_stream_take(lie_stream *,const int32_t *,uint32_t,const int32_t *,uint32_t,uint64_t now_ns,lie_error *);
lie_status lie_stream_counted(lie_stream *,uint32_t rows,lie_error *);
lie_status lie_stream_commit(lie_stream *,const int32_t *,uint32_t,lie_error *);
lie_status lie_stream_propose(lie_stream *,const int32_t *,uint32_t,lie_error *);
/* Original pending+draft linear window, or pending only for draft0. Borrowed
 * HOST loan expires on the next window/propose/take/close; no state mutation. */
lie_status lie_stream_window(lie_stream *,const int32_t **,uint32_t *,lie_error *);
lie_status lie_stream_outputs(lie_stream *,const int32_t **,uint32_t *,lie_error *);
lie_status lie_stream_context(lie_stream *,const int32_t **,uint32_t *,lie_error *);
lie_status lie_stream_committed(lie_stream *,const int32_t **,uint32_t *,lie_error *);
lie_status lie_stream_snapshot(lie_stream *,lie_stream_status *,lie_error *);
/* Original admission/_joined accounting, before Stream.start. Caller supplies
 * one admission duration, then each pass's shared wall seconds / piece count.
 * Keeps their original ordered double additions; cached is immutable after
 * the first account. Raw snapshot projects their sum to whole nanoseconds.
 * No implicit clock, model/HTTP types or allocation. */
lie_status lie_stream_prefill(lie_stream *,double spent_s,uint32_t cached,lie_error *);
/* Original Stream.stats(): round own durations to four decimal places first,
 * then add an already rounded continued() carry and round again; counters
 * add, cached comes from carry, and min_rows ignores zero. Ties to even uses
 * the actual binary64 value, without a locale/decimal string or scaled-double
 * tie approximation. Raw nanosecond snapshot remains separately available. */
lie_status lie_stream_stats_original(lie_stream *,lie_stream_original_stats *,lie_error *);
/* Grammar failure after accepted commit: no take/emit; original round marks
 * done without setting its normal take completion timestamp. */
lie_status lie_stream_fail(lie_stream *,lie_error *);
/* Original continued(): new empty out/context, same prompt/options/callback,
 * accumulated stats and owed=old out+remaining owed. Does not restart a model. */
lie_status lie_stream_continued(lie_stream *,size_t budget,lie_stream **,lie_error *);
/* A core round retains each borrowed stream until DONE or checked close.
 * Callback reentry and closing retained streams are refused. */
lie_status lie_stream_hold(lie_stream *,lie_error *);
lie_status lie_stream_release(lie_stream *,lie_error *);
lie_status lie_stream_close(lie_stream **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
