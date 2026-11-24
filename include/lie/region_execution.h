/* SPDX-License-Identifier: MIT */
#ifndef LIE_REGION_EXECUTION_H
#define LIE_REGION_EXECUTION_H
#include "lie/expert_cache.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_REGION_EXECUTION_ABI 2u
#define LIE_MODEL_LOAD_ABI 1u
/* Additive, versioned load envelope. model MUST be the first member. Existing
 * resident callers keep sizeof(lie_model_options) and the current executor ABI.
 * A capable normal backend_open_batch accepts this exact larger extent and
 * opens metadata/source owners only: no streamed weight payload may be read or
 * resident expert arena allocated. Core validates/prices resources before admit.
 * Unknown envelopes/modes refuse before payload I/O; never ignore struct_bytes.
 * This is a generic loading mode, not a provider-owned streaming policy. */
typedef struct {
    lie_model_options model;
    uint32_t abi_version,struct_bytes,core_managed_weights;
} lie_model_load_options;
/* Pure link-time capability (no files/device calls). Default false. This does
 * not claim support for a particular model; its metadata catalogue still has
 * to satisfy the common-core admission contract before payload initialization. */
int lie_backend_region_execution_supported(void);
typedef enum { LIE_REGION_PREFILL, LIE_REGION_DECODE } lie_region_phase;
typedef struct {
    lie_region_phase phase;
    uint32_t rows;
    lie_sequence *sequences[LIE_DECODE_MAX_ROWS];
    const int32_t *prefix;size_t prefix_count; /* PREFILL, rows==1; borrowed. */
} lie_region_call;
typedef struct {
    uint64_t serial; /* Strictly increasing, nonzero inside this operation. */
    uint32_t complete; /* One only after the full logical call is complete. */
    const uint32_t *keys;uint32_t count; /* Exact ordered catalogue bundle IDs. */
    uintptr_t consumer_queue; /* Opaque queue identity, no vendor type. */
    uint32_t prefetch_next,current_stage,next_stage;
} lie_region_region;
typedef struct {
    lie_status status;
    uint32_t rows,position; /* position is the completed PREFILL frontier. */
    lie_decode_outcome decode[LIE_DECODE_MAX_ROWS];
} lie_region_result;
typedef struct {
    uint32_t abi_version,struct_bytes;
    const lie_expert_source *catalogue;
    uint32_t source_count,part_count,max_keys,max_calls,minimum_live_bundles;
    /* Maximum ordered keys in one submit, as priced in the provider's scratch.
     * Zero permits a window as large as the complete region. */
    uint32_t max_window_keys;
    lie_expert_topology topology;
    uint64_t model_domain;
    /* Metadata-only physical envelopes: complete fixed weights, model state,
     * scratch and runtime/OS reserves have already been priced in reserved.
     * Core also charges fixed RAM-prefix budgets on UMA. AUTO retains its
     * capture-time room check. Availability is a witnessed admission input,
     * never a reservation/OOM or RSS guarantee. */
    uint64_t recommended_bytes,available_bytes,reserved_bytes;
    uint64_t host_metadata_budget,host_staging_budget;
    lie_expert_cache_backend memory;
    /* Typed, model-domain-bound data, no executable hooks/human labels. Zero
     * automatic_seed_limit means no automatic seed for this model catalogue.
     * Explicit positive preload with no seed data is refused, not ignored. */
    const uint32_t *seed_keys;uint32_t seed_count,automatic_seed_limit;
    const uint32_t *resident_layers;uint32_t resident_layer_count,automatic_resident_layers;
} lie_region_resources;
/* Metadata/resource declarations stay borrowed through model close. All API
 * callbacks belong to the one core owner and may not reenter core/model calls.
 * They create no inference scheduler, filesystem worker or cache. No kernel
 * knows this API. All file payload work for streamed bundles is core-owned.
 * ready_fd belongs to model until close; progress drains BEFORE checking device
 * events. Every completion transition must notify it (no polling/log thread).
 * Model/sequence/prefix lifetimes remain pinned through call release. Runtime
 * numerical enqueue belongs only to submit: next/poll/advance/finish/cancel/
 * release/progress must not hide new numerical work or replay a window. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    int ready_fd;
    /* Called after core has admitted/allocated its finite cache. Initializes
     * only non-streamed numerical resources; no forward or cache policy.
     * Completed-return initialization: fixed operands are ready on success. */
    lie_status (*admit)(lie_model *,lie_error *);
    lie_status (*begin)(lie_model *,const lie_region_call *,uint64_t *,lie_error *);
    /* No mutation/forward. Descriptors borrowed only until the next callback;
     * core copies keys before waiting. serial identifies numerical dependencies,
     * never clients. A COMPLETE descriptor has no keys or consumer queue. */
    lie_status (*next)(lie_model *,uint64_t,lie_region_region *,lie_error *);
    /* One bounded numerical window using only supplied ready weights; no file,
     * cache, routing-policy or scheduling discovery. start/count retain original
     * route order. Must support windows without changing logical chunk/top-k,
     * reduction/combination order or numerical values. A zero-key region gets
     * NULL view and count0 for an independent/resident numerical stage.
     * Failure can follow submission: core retains the view and drains; NO replay. */
    lie_status (*submit)(lie_model *,uint64_t,uint64_t serial,uint32_t start,
        uint32_t count,const lie_expert_view *,lie_error *);
    lie_status (*poll)(lie_model *,uint64_t,uint64_t serial,uint32_t start,uint32_t *done,lie_error *);
    /* Called after numerical completion and last-consumer cache retirement.
     * After cancel, retire the submitted window without committing logical
     * progress and return LIE_CANCELLED. */
    lie_status (*advance)(lie_model *,uint64_t,uint64_t serial,uint32_t start,uint32_t count,lie_error *);
    lie_status (*finish)(lie_model *,uint64_t,lie_region_result *,lie_error *);
    /* cancel is a latch, never completion/free. release follows actual retirement
     * and must detach borrowed sequence/prefix pointers even on error. */
    lie_status (*cancel)(lie_model *,uint64_t,lie_error *);
    lie_status (*release)(lie_model *,uint64_t,lie_error *);
    lie_status (*progress)(lie_model *,lie_error *);
    /* Explicit failure/shutdown fence, not a hot-path wait. Success proves ALL
     * submitted numerical/copy uses retired, including failed enqueue/events.
     * Failure retains owners/inputs and must never be represented as ready. */
    lie_status (*drain)(lie_model *,lie_error *);
} lie_region_api;
/* Called only on a catalogue-only model opened with the validated load envelope.
 * Outputs are initialized by caller; unsupported leaves them unchanged. The
 * default returns UNSUPPORTED. This supplies data/device ops, not core policy. */
lie_status lie_model_region_execution(lie_model *,lie_region_api *,lie_region_resources *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
