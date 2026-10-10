/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_COLD_H
#define LIE_CUDA_MODELOPT_COLD_H
#include "lie/cuda_modelopt_text_load.h"
#include "lie/cuda_resident_store.h"
#include "lie/cuda_weight_window.h"
#include "lie/qwen_ple_pipeline.h"
#include "lie/wake.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_COLD_ABI 2u
typedef struct lie_cuda_modelopt_cold lie_cuda_modelopt_cold;
typedef struct {
    uint32_t abi_version,struct_bytes,resident_arrays;
    uint64_t resident_bytes,host_metadata_bytes,reader_bytes;
    uint64_t ahead_bytes,backend_bytes,source_bytes;
    uint32_t prefill_fp8;
} lie_cuda_modelopt_cold_options;
typedef struct {
    uint32_t abi_version,struct_bytes;
    void *context;
    /* Map a verified n-gram table, start its page prefetch and optionally load
     * a separately owned draft. These are cold-load callbacks, never reactor
     * callbacks. The table/draft owner must remain alive through consumers. */
    lie_status (*phase)(void *,lie_cuda_modelopt_load_phase,uint32_t,lie_error *);
} lie_cuda_modelopt_cold_hooks;
typedef struct {
    uint32_t loaded,failed,layer_cursor,queued_current;
    lie_cuda_resident_store_state resident;
    lie_weight_ahead_state ahead;
    lie_cuda_weight_source_state source;
    lie_cuda_weight_window_state window;
} lie_cuda_modelopt_cold_state;
/* Creator/current-device, one-shot original text cold load. Borrows the
 * immutable catalogue, queued CUDA memory parent and wake until checked
 * close. Creates one shared compute/upload ownership chain and no model
 * forward, HTTP or benchmark policy. A partial create returns a nonnull
 * owner for checked close. The caller attaches a mapped-table pipeline or
 * supplies explicit PLE hooks, then retires forward/table borrowers before close. */
lie_status lie_cuda_modelopt_cold_create(const lie_qwen_modelopt_text_weights *,
    lie_cuda_memory *,lie_wake *,const lie_cuda_modelopt_cold_options *,
    const lie_cuda_modelopt_cold_hooks *,lie_cuda_modelopt_cold **,lie_error *);
/* Attach an already-created deferred ModelOpt mapped-table pipeline after its
 * startup has been enabled. The array and bindings are borrowed through load;
 * the pipeline remains caller-owned through checked retirement. GPU-checked
 * hash bytes are passed directly to each binding before map/start. */
lie_status lie_cuda_modelopt_cold_attach_tables(lie_cuda_modelopt_cold *,
    lie_qwen_ple_pipeline *,lie_qwen_ple_weights *const *,lie_error *);
lie_status lie_cuda_modelopt_cold_load(lie_cuda_modelopt_cold *,lie_error *);
const lie_cuda_modelopt_text_weights *lie_cuda_modelopt_cold_weights(const lie_cuda_modelopt_cold *);
lie_status lie_cuda_modelopt_cold_snapshot(lie_cuda_modelopt_cold *,lie_cuda_modelopt_cold_state *,lie_error *);
lie_status lie_cuda_modelopt_cold_close(lie_cuda_modelopt_cold **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
