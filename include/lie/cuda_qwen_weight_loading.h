/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_WEIGHT_LOADING_H
#define LIE_CUDA_QWEN_WEIGHT_LOADING_H
#include "lie/cuda_qwen_weight_prepare.h"
#include "lie/cuda_weight_window.h"
#include "lie/qwen_ple_pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    lie_weight_ahead_options ahead;lie_weight_ahead_sizes ahead_sizes;
    lie_cuda_weight_source_options source;
    lie_cuda_qwen_weight_reader_sizes reader;
    uint64_t metadata_bytes,host_bytes,resident_bytes,device_bytes;
    uint64_t read_host_bound,read_device_bound,packet_metadata_bytes,preparation_device_bound;
    uint32_t scratch_items,max_events;
    uint32_t resident_arrays;
    uint64_t resident_metadata_bytes;
} lie_cuda_qwen_weight_loading_sizes;
typedef struct {
    lie_cuda_weight_source_state source;lie_weight_ahead_state ahead;
    lie_cuda_weight_window_state window;lie_direct_reader_state reader;
    uint64_t calibration_ns,load_ns,page_release_calls,page_release_advised,cache_releases;
    uint32_t active,retired,failed;
} lie_cuda_qwen_weight_loading_state;
/* Metadata-only conservative admission, no SDK device query, worker, weight
 * payload or hash. Includes every original queued run's complete HOST/raw/cut
 * envelope (independent layer domains), not just embedding fallback. The sum
 * of all run lifetimes is a safe bound, NOT the original capacity estimator
 * nor an inference memory-fit/performance claim. Shared pool segment overhead
 * and serving State/capture allocations are separate. */
lie_status lie_cuda_qwen_weight_loading_plan(const lie_qwen_model_weights *,lie_cuda_qwen_weight_loading_sizes *,lie_error *);
/* Native exclusive cold-loader store: borrows the mutable metadata catalogue,
 * revokes prior verification, and requires native queued shared memory. No CPU
 * calibration or packing. Legacy loading entry points refuse this store.
 * In the existing weight_options, staging_budget_bytes admits the complete
 * native HOST bound returned by loading_plan, not a CPU weight staging array. */
lie_status lie_cuda_qwen_weights_create_native(lie_qwen_model_weights *,const lie_cuda_qwen_weight_options *,
    lie_cuda_memory *,lie_cuda_qwen_weights **,lie_error *);
/* Full original MLX single-device loading order, including GPU calibration,
 * Reader/ReadAhead, two-layer window, typed preparation, touched shard/cache
 * release, draft/global RoPE and configured MTP. All groups are published only
 * after successful checked cold-resource closure and calibration acceptance.
 * Borrowed notice outlives checked store close on failure; no serving worker.
 * PLE callback runs AFTER its GPU constant checks, before conv/projections. */
lie_status lie_cuda_qwen_weights_load_native(lie_cuda_qwen_weights *,lie_wake *,
    const lie_cuda_qwen_weight_load_control *,lie_error *);
/* Shared table startup facade: requires deferred pipeline, starts its original
 * maps/page readers at the checked PLE point, seals success/failure. Caller must
 * retire every started page read BEFORE constructing State, also on failure. */
lie_status lie_cuda_qwen_weights_load_native_tables(lie_cuda_qwen_weights *,lie_qwen_ple_pipeline *,
    const lie_cuda_qwen_weight_load_control *,lie_error *);
lie_status lie_cuda_qwen_weights_loading_snapshot(lie_cuda_qwen_weights *,lie_cuda_qwen_weight_loading_state *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
