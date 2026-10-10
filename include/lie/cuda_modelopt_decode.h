/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_DECODE_H
#define LIE_CUDA_MODELOPT_DECODE_H
#include "lie/cuda_modelopt_resources.h"
#include "lie/cuda_modelopt_flow.h"
#include "lie/cuda_sampling_streams.h"
#include "lie/cuda_modelopt_reply.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_DECODE_ABI 5u
typedef struct lie_cuda_modelopt_decode lie_cuda_modelopt_decode;
typedef enum {
    LIE_MODELOPT_DECODE_IDLE,LIE_MODELOPT_DECODE_FORWARD,
    LIE_MODELOPT_DECODE_MASK,LIE_MODELOPT_DECODE_SAMPLE,
    LIE_MODELOPT_DECODE_CAPTURE,LIE_MODELOPT_DECODE_COMMIT,
    LIE_MODELOPT_DECODE_DONE,LIE_MODELOPT_DECODE_FAILED
} lie_cuda_modelopt_decode_phase;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_draft_sampling sampling;
    /* Private sampler and HOST descriptors; excludes already-owned model,
     * State, Buffers, scratch, table pipeline and shared CUDA memory. */
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
    uint32_t disable_graphs; /* 0 follows the original graph-enabled recipe */
} lie_cuda_modelopt_decode_options;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,remaining,stop_eos;
    const int32_t *tokens; /* pending, then the actual draft chain */
    const lie_cuda_modelopt_reply *reply; /* optional, rows=1 */
    uint32_t disable_graphs; /* serial Engine.twin() uses eager decode */
} lie_cuda_modelopt_decode_window;
typedef struct {
    uint32_t rows,kept,emitted,start_position;
    const int32_t *picks; /* HOST picks[:rows], borrowed until release */
} lie_cuda_modelopt_decode_result;
typedef struct {
    lie_cuda_modelopt_decode_phase phase;
    uint32_t rows,kept,emitted,borrowed,failed;
    uint64_t rounds;
    uint32_t graphs;
    uint64_t captures,graph_warmups,graph_replays;
    uint32_t warm_active,warm_done,warm_rows,warm_next,warm_parity;
} lie_cuda_modelopt_decode_state;
/* One serial text State, one ordered CUDA queue and the original single-stream
 * sample_rows profile. The resource ticket is held only for an active window,
 * so prompt and decode can alternate on the same State. The caller keeps cold
 * weights, mapped tables, memory, completion and resource owner alive. This
 * core inference consumer is independent of HTTP and benchmark clients; it
 * introduces no worker or extra stream. */
lie_status lie_cuda_modelopt_decode_create(lie_cuda_modelopt_resources *,
    lie_cuda_memory *,lie_cuda_completion *,lie_qwen_ple_pipeline *,
    const lie_cuda_modelopt_decode_options *,lie_cuda_modelopt_decode **,lie_error *);
/* Rebuilds only when the idle sampler profile changes. On a rebuild failure
 * the owner is poisoned and can only be closed. */
lie_status lie_cuda_modelopt_decode_set_sampling(lie_cuda_modelopt_decode *,
    const lie_draft_sampling *,lie_error *);
/* Admit one decode window. disable_graphs selects the pinned serial twin's
 * eager forward even when direct decode graphs were warmed at startup.
 * Optional prepared reply controls are borrowed
 * through release; the caller handles their abort on failure. A serial
 * request retains them itself. accepted=0 means the bounded table pipeline
 * declined it and no GPU work was submitted. Caller tokens are copied on
 * acceptance, so the model uses stable HOST storage through completion. */
lie_status lie_cuda_modelopt_decode_begin(lie_cuda_modelopt_decode *,
    const lie_cuda_modelopt_decode_window *,uint32_t *accepted,lie_error *);
/* One nonblocking transition. After forward, an optional grammar mask runs
 * before sample_rows; optional raw-logprob capture precedes State commit.
 * Both use the same CUDA queue and completed fault seal. The first mismatched draft (or
 * EOS when requested) decides the accepted prefix, then commit is observed
 * before ready=1. The caller may poll the shared table/CUDA wake FDs. */
lie_status lie_cuda_modelopt_decode_advance(lie_cuda_modelopt_decode *,
    uint32_t *ready,lie_error *);
/* Original Graphs.warm text path: forward zero windows 1..rows at each GDN
 * parity without sampling or committing State. This dirties GPU State; run
 * the synthetic prompt/reset before any client request. One bounded flow
 * transition is advanced per call and ready=1 only after all windows retire. */
lie_status lie_cuda_modelopt_decode_graph_warm_begin(lie_cuda_modelopt_decode *,
    uint32_t rows,lie_error *);
lie_status lie_cuda_modelopt_decode_graph_warm_advance(lie_cuda_modelopt_decode *,
    uint32_t *ready,lie_error *);
lie_status lie_cuda_modelopt_decode_graph_warm_release(lie_cuda_modelopt_decode *,
    lie_error *);
lie_status lie_cuda_modelopt_decode_result_get(lie_cuda_modelopt_decode *,
    lie_cuda_modelopt_decode_result *,lie_error *);
/* Retire a borrowed result or deliberately drop an unread DONE result. */
lie_status lie_cuda_modelopt_decode_release(lie_cuda_modelopt_decode *,lie_error *);
lie_status lie_cuda_modelopt_decode_snapshot(lie_cuda_modelopt_decode *,
    lie_cuda_modelopt_decode_state *,lie_error *);
/* Checked teardown. An unfinished normal window is refused. A failed owner
 * cancels only its own sampler/table/CUDA frontiers before resource release. */
lie_status lie_cuda_modelopt_decode_close(lie_cuda_modelopt_decode **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
