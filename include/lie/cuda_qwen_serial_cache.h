/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_CACHE_H
#define LIE_CUDA_QWEN_SERIAL_CACHE_H
#include "lie/cuda_qwen_serial_prefill.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QSER_KEEP_SERIAL 4u
#define LIE_QSER_MIN_GAP 256u
typedef struct lie_cuda_qwen_serial_cache lie_cuda_qwen_serial_cache;
typedef struct {
    uint32_t abi_version,struct_bytes,opener_count,assistant_count;
    const int32_t *openers,*assistant; /* Actual original tokenizer/template IDs. */
} lie_cuda_qwen_serial_cache_markers;
typedef struct {uint64_t metadata_bytes,kept_peak_device_bytes,kept_peak_metadata_bytes;} lie_cuda_qwen_serial_cache_sizes;
typedef enum {LIE_QSCACHE_IDLE,LIE_QSCACHE_PREFILL,LIE_QSCACHE_READY,LIE_QSCACHE_BORROWED,LIE_QSCACHE_DONE,LIE_QSCACHE_FAILED} lie_cuda_qwen_serial_cache_phase;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,points_provided,point_count;
    const int32_t *tokens;
    const int64_t *points; /* None uses original markers; explicit empty is empty. */
} lie_cuda_qwen_serial_cache_prompt;
typedef struct {
    lie_cuda_qwen_serial_cache_phase phase;
    uint32_t entries,cached,point,prefill,poll_required,closing,deferred;
    uint64_t lookups,hits,remembers,invalidations,metadata_bytes;
} lie_cuda_qwen_serial_cache_status;
/* Metadata and original four-cache-plus-one-inflight snapshot envelope only.
 * Snapshot payload is charged lazily by kept owners, not allocated here. */
lie_status lie_cuda_qwen_serial_cache_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_serial_options *,const lie_cuda_qwen_serial_cache_markers *,lie_cuda_qwen_serial_cache_sizes *,lie_error *);
/* Primary State only. NULL markers preserves original unavailable-template
 * fallback (no intermediate points); final prefix reuse stays enabled. Copies
 * IDs and finite cache key/matcher storage; no KV clone/new queue/event/worker. */
lie_status lie_cuda_qwen_serial_cache_create(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_cache_markers *,lie_cuda_qwen_serial_cache **,lie_error *);
/* Original longest strict prefix, _start_from branch invalidation, MIN_GAP
 * stop filter and prefill(keep_at=max(1,len-1),emit_kept1). Cached lengths/hits
 * are HOST ownership observations, not qualified DEVICE state or throughput. */
lie_status lie_cuda_qwen_serial_cache_begin(lie_cuda_qwen_serial_cache *,const lie_cuda_qwen_serial_cache_prompt *,lie_error *);
lie_status lie_cuda_qwen_serial_cache_step(lie_cuda_qwen_serial_cache *,lie_error *);
lie_status lie_cuda_qwen_serial_cache_output_get(lie_cuda_qwen_serial_cache *,lie_cuda_qwen_serial_prefill_output *,lie_error *);
/* After actual first grammar/sampler/logprob/advance consumers, preserves
 * original final _remember/reorder. Observes, never retires foreign completion. */
lie_status lie_cuda_qwen_serial_cache_output_retire(lie_cuda_qwen_serial_cache *,lie_cuda_completion_ticket,uint32_t *,lie_error *);
/* DONE only; caller retains residuals through initial draft readers. Closes
 * the prefill owner and deferred evicted resume; keeps four cache entries. */
lie_status lie_cuda_qwen_serial_cache_release(lie_cuda_qwen_serial_cache *,lie_error *);
lie_status lie_cuda_qwen_serial_cache_clear(lie_cuda_qwen_serial_cache *,lie_error *);
lie_status lie_cuda_qwen_serial_cache_snapshot(lie_cuda_qwen_serial_cache *,lie_cuda_qwen_serial_cache_status *,lie_error *);
lie_status lie_cuda_qwen_serial_cache_abort(lie_cuda_qwen_serial_cache *,lie_error *);
/* Refuses active consumers before latching cleanup. Failures retain exact
 * records/pins/reservations. Parent must outlive every cache/kept/prefill handle. */
lie_status lie_cuda_qwen_serial_cache_close(lie_cuda_qwen_serial_cache **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
