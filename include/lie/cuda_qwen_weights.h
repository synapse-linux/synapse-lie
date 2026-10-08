/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_WEIGHTS_H
#define LIE_CUDA_QWEN_WEIGHTS_H
#include "lie/cuda_memory.h"
#include "lie/qwen_model_weights.h"
#include "lie/cuda_qmm.h"
#include "lie/direct_reader.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_weights lie_cuda_qwen_weights;
typedef struct { lie_affine4_layout layout;lie_cuda_span words,scales,biases; } lie_cuda_qwen_matrix;
/* down/up retain fragment layout for the existing public HC operators.
 * Separate original tiled loans are resident and selected by eligible original
 * text decode; prefill/legacy retain their distinct fragment selection.
 * All consuming objects must be rebuilt against this extended structure. */
typedef struct { lie_cuda_qwen_matrix down,up;lie_cuda_span scale;lie_cuda_qwen_matrix down_tiled,up_tiled; } lie_cuda_qwen_hc_weights;
/* Native arrays0..3 are GDN conv/A_log/dt_bias/norm, or attention q/k/index-q/
 * index-k scales. Attention array4 aliases the one resident global RoPE array.
 * Legacy composite parameters remain supported with separate_parameters=0.
 * All consumers rebuild these extended unqualified layouts together. */
typedef struct {
    lie_cuda_qwen_matrix input,output;lie_cuda_span parameters;
    uint32_t separate_parameters;lie_cuda_span parameter_arrays[5];
} lie_cuda_qwen_branch_weights;
typedef struct {
    lie_cuda_qwen_hc_weights hc[2];lie_cuda_qwen_branch_weights branch;
    lie_cuda_span router,gate_up,down;
} lie_cuda_qwen_layer_weights;
typedef struct { lie_cuda_qwen_matrix embedding,head;lie_cuda_qwen_hc_weights mixer;lie_cuda_span inv_freq; } lie_cuda_qwen_global_weights;
typedef struct {
    lie_cuda_qwen_matrix key,value;lie_cuda_span parameters;
    uint32_t separate_parameters;float embedding_scale;lie_cuda_span parameter_arrays[4];
} lie_cuda_qwen_ple_weights;
/* Metadata-only consumer projection. Native returns the actual independent
 * array; legacy returns its checked composite slice. No copy or allocation. */
static inline lie_cuda_span lie_cuda_qwen_parameter_view(lie_cuda_span composite,const lie_cuda_span *arrays,
    uint32_t separate,uint32_t count,uint32_t index,uint64_t legacy_offset,uint64_t bytes) {
    lie_cuda_span empty={0},result={0};
    if(index>=count || separate>1 || (separate && !arrays))return empty;
    lie_cuda_span s=separate?arrays[index]:composite;
    uint64_t at=separate?0:legacy_offset;
    uintptr_t p=(uintptr_t)s.data;
    if(!p || at>s.bytes || bytes>s.bytes-at || at>UINTPTR_MAX-p || bytes>UINTPTR_MAX-p-at)
        return empty;
    result.data=(void*)(p+(uintptr_t)at);result.bytes=bytes;return result;
}
static inline lie_cuda_span lie_cuda_qwen_branch_parameter(const lie_cuda_qwen_branch_weights *w,uint32_t index,uint64_t offset,uint64_t bytes) {
    lie_cuda_span empty={0};
    return w?lie_cuda_qwen_parameter_view(w->parameters,w->parameter_arrays,w->separate_parameters,5,index,offset,bytes):empty;
}
static inline lie_cuda_span lie_cuda_qwen_ple_parameter(const lie_cuda_qwen_ple_weights *w,uint32_t index,uint64_t offset,uint64_t bytes) {
    lie_cuda_span empty={0};
    return w?lie_cuda_qwen_parameter_view(w->parameters,w->parameter_arrays,w->separate_parameters,4,index,offset,bytes):empty;
}
typedef struct {
    lie_cuda_qwen_matrix fc[2];
    lie_cuda_span norms[2];
    lie_cuda_qwen_layer_weights layer;
    lie_cuda_qwen_hc_weights mixer;
} lie_cuda_qwen_mtp_weights;
typedef struct { lie_cuda_qwen_matrix head;lie_cuda_span ids; } lie_cuda_qwen_draft_weights;
typedef struct { uint64_t device_budget_bytes,staging_budget_bytes; } lie_cuda_qwen_weight_options;
/* Requested allocations, not total CUDA context/process memory. Source bytes
 * count successful loads cumulatively (reloads count again), excluding metadata,
 * calibration/constants and failed/partial attempts. Failed stores retain their
 * allocations for close; failed drains retain host staging too. */
typedef struct { uint64_t device_bytes,peak_device_bytes,peak_staging_bytes,source_bytes;uint32_t loaded_groups,total_groups,pins,failed,ready; } lie_cuda_qwen_weight_state;
/* Loading-owner store for the text-backbone catalogue. Borrows verified host
 * catalogue until close; creates a private nondefault transfer stream on the
 * caller's current device. All calls, pins and queries belong to that thread
 * and device. No HTTP types, extra threads, model forward or CPU dequantization.
 * Explicit load groups permit bounded preparation/testing. READY means every
 * catalogue group is resident, including configured MTP weights; this is not
 * numerical MTP/vision/full-inference qualification. */
lie_status lie_cuda_qwen_weights_create(const lie_qwen_model_weights *,const lie_cuda_qwen_weight_options *,lie_cuda_qwen_weights **,lie_error *);
/* Resident/loading allocations on one pinned model-wide native pool/queue. */
lie_status lie_cuda_qwen_weights_create_shared(const lie_qwen_model_weights *,const lie_cuda_qwen_weight_options *,lie_cuda_memory *,lie_cuda_qwen_weights **,lie_error *);
/* Blocking initialization only: uploads drain before staging reuse/publication.
 * Full packed matrices remain bit-preserving; shared router row expands only
 * on GPU. Table rows stay on disk. Budget/pin/already-loaded refusals precede
 * mutation; source/CUDA execution failure poisons the store (no retry).
 * Group 0 = embedding/head/mixer; 1..layers = decoder; layers+1.. = PLE ordinal;
 * a configured MTP module is the final additional group. Existing IDs persist. */
lie_status lie_cuda_qwen_weights_load(lie_cuda_qwen_weights *,uint32_t group,lie_error *);
typedef enum {
    LIE_QW_LOAD_EMBEDDING,LIE_QW_LOAD_DECODER,LIE_QW_LOAD_PLE,
    LIE_QW_LOAD_MIXER,LIE_QW_LOAD_HEAD,LIE_QW_LOAD_MTP,
    LIE_QW_LOAD_CALIBRATION,LIE_QW_LOAD_DRAFT,LIE_QW_LOAD_ROPE,LIE_QW_LOAD_RETIRE,
    LIE_QW_LOAD_PLE_MAP /* Native: maps precede table scale; PLE starts page I/O after it. */
} lie_cuda_qwen_weight_load_phase;
typedef struct {
    uint32_t abi_version,struct_bytes;
    void *context;
    lie_status (*before)(void *,lie_cuda_qwen_weight_load_phase,uint32_t ordinal,lie_error *);
} lie_cuda_qwen_weight_load_control;
/* Whole text-backbone loading order from original weights.load: embedding,
 * each decoder and its attached PLE, final mixer, head and optional MTP.
 * The embedding's global arena remains unpublished through later loading.
 * Existing group IDs/arena byte layouts remain unchanged. Requires a fresh,
 * unpinned store; admits the complete resident/staging envelope before reads.
 * Optional creator callback supports startup cancellation/observability and
 * submitting table page I/O immediately before a PLE load. It must not mutate,
 * pin or close this store; independent I/O loans outlive their actual reads.
 * This is blocking initialization, not inference. It still uses the bounded
 * group reader/packing/upload path; original O_DIRECT/read-ahead and two-layer
 * GPU overlap are separate remaining work, not implied by loading order. */
lie_status lie_cuda_qwen_weights_load_text(lie_cuda_qwen_weights *,const lie_cuda_qwen_weight_load_control *,lie_error *);
typedef struct {lie_direct_reader_sizes reader;uint64_t fallback_bytes,total_bytes;} lie_cuda_qwen_weight_reader_sizes;
/* Metadata-only plan: two original pinned slots plus the largest complete
 * embedding-plane fallback. It is additional to the legacy weight/staging
 * plan; CUDA context/event/allocator overhead is separate. */
lie_status lie_cuda_qwen_weights_reader_plan(const lie_qwen_model_weights *,lie_cuda_qwen_weight_reader_sizes *,lie_error *);
/* Actual original Reader upload for embedding's words/scales/biases. Remaining
 * components still select bounded preparation; complete weight read-ahead,
 * GPU packing and two-layer overlap are not implied. Requires reader_budget
 * at least the full metadata-only plan, before allocation or source reads. */
lie_status lie_cuda_qwen_weights_load_text_direct(lie_cuda_qwen_weights *,const lie_cuda_qwen_weight_load_control *,uint64_t reader_budget,lie_error *);
typedef struct lie_qwen_ple_pipeline lie_qwen_ple_pipeline;
/* Shared cold loader facade. Starts complete-table page reads at each PLE
 * point and seals startup on success/failure. Caller then waits/polls the
 * pipeline on its existing wake BEFORE State construction, also on failure.
 * Read errors are consumed after all started reads retire; this function does
 * not cancel those reads or move this engine policy into a bench/HTTP client. */
lie_status lie_cuda_qwen_weights_load_text_tables(lie_cuda_qwen_weights *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_weight_load_control *,lie_error *);
lie_status lie_cuda_qwen_weights_unload(lie_cuda_qwen_weights *,uint32_t group,lie_error *);
lie_status lie_cuda_qwen_weights_snapshot(lie_cuda_qwen_weights *,lie_cuda_qwen_weight_state *,lie_error *);
/* Concrete native allocation ownership, including partial failed retirement.
 * Slots include failed acquisitions; live arrays/bytes count nonnull retained
 * entries only. RoPE aliases are borrowed bindings, never additional arrays.
 * Legacy arena stores report native=0 and no array-registry allocations. */
typedef struct {
    uint32_t native,allocated_slots,live_arrays,capacity,shared_rope_bindings;
    uint64_t metadata_bytes,live_device_bytes;
} lie_cuda_qwen_weight_array_state;
lie_status lie_cuda_qwen_weights_arrays_snapshot(lie_cuda_qwen_weights *,lie_cuda_qwen_weight_array_state *,lie_error *);
/* A pin prevents load/unload/close. Release only after every consuming GPU
 * stream/event has completed, including cancellation/failure. CUDA Graphs do
 * not own these spans. Queries return immutable loans until unpin; no ownership
 * of individual allocations is transferred. Multiple sessions may share a pin
 * count, but their model/device owner serializes these calls. */
lie_status lie_cuda_qwen_weights_pin(lie_cuda_qwen_weights *,lie_error *);
lie_status lie_cuda_qwen_weights_unpin(lie_cuda_qwen_weights *,lie_error *);
const lie_cuda_qwen_global_weights *lie_cuda_qwen_weights_global(const lie_cuda_qwen_weights *);
/* Immutable host catalogue loan, creator/device only, valid until store close.
 * No resident allocation is borrowed; querying metadata does not require a pin. */
const lie_qwen_model_weights *lie_cuda_qwen_weights_catalogue(const lie_cuda_qwen_weights *);
const lie_cuda_qwen_layer_weights *lie_cuda_qwen_weights_layer(const lie_cuda_qwen_weights *,uint32_t layer);
const lie_cuda_qwen_ple_weights *lie_cuda_qwen_weights_ple(const lie_cuda_qwen_weights *,uint32_t ordinal);
const lie_cuda_qwen_mtp_weights *lie_cuda_qwen_weights_mtp(const lie_cuda_qwen_weights *);
/* Exact default reduced head and little-endian I64 ID map, whole final-group
 * ready and pinned, creator/device only. Full global lm_head stays independent.
 * Loading this loan does not enable draft execution or acceptance. */
const lie_cuda_qwen_draft_weights *lie_cuda_qwen_weights_draft(const lie_cuda_qwen_weights *);
/* Effective MTP projection above uses main head with ids=NULL for ALL.
 * This HOST selection loan comes from the same immutable source catalogue;
 * NULL map means direct physical columns. Loading and map bytes are distinct. */
lie_status lie_cuda_qwen_weights_draft_map_host(const lie_cuda_qwen_weights *,const uint32_t **,uint32_t *,lie_error *);
/* Refuses pinned users. Drains own transfers even after failed initialization.
 * Failed drain/free retains the handle and remaining allocations for retirement;
 * it must not release possibly in-flight host storage or silently retry work. */
lie_status lie_cuda_qwen_weights_close(lie_cuda_qwen_weights **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
