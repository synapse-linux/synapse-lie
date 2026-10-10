/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_SCRATCH_H
#define LIE_CUDA_MODELOPT_SCRATCH_H
#include "lie/cuda_modelopt_text_load.h"
#include "lie/cuda_resident_store.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_SCRATCH_ABI 5u
typedef enum {
    LIE_MODELOPT_SCRATCH_DOWN_F32,
    LIE_MODELOPT_SCRATCH_HC_DOWN_PARTIALS,
    LIE_MODELOPT_SCRATCH_HC_UP_PARTIALS,
    LIE_MODELOPT_SCRATCH_FACE_TEMPORARY_A,
    LIE_MODELOPT_SCRATCH_FACE_PARTIALS_A,
    LIE_MODELOPT_SCRATCH_FACE_TEMPORARY_B,
    LIE_MODELOPT_SCRATCH_FACE_PARTIALS_B,
    LIE_MODELOPT_SCRATCH_SHARED_GATE_UP,
    LIE_MODELOPT_SCRATCH_SHARED_ACTIVATION,
    LIE_MODELOPT_SCRATCH_SHARED_DOWN,
    LIE_MODELOPT_SCRATCH_ENDS_I64,
    LIE_MODELOPT_SCRATCH_SELECTED_H,
    LIE_MODELOPT_SCRATCH_SELECTED_PSS,
    LIE_MODELOPT_SCRATCH_GATHER_STATUS,
    LIE_MODELOPT_SCRATCH_EMBEDDING_STATUS,
    LIE_MODELOPT_SCRATCH_MOE_COUNTS,
    LIE_MODELOPT_SCRATCH_FAULT_WORK,
    LIE_MODELOPT_SCRATCH_GDN_Q,
    LIE_MODELOPT_SCRATCH_GDN_K,
    LIE_MODELOPT_SCRATCH_GDN_V,
    LIE_MODELOPT_SCRATCH_GDN_G,
    LIE_MODELOPT_SCRATCH_GDN_BETA,
    LIE_MODELOPT_SCRATCH_GDN_Y,
    LIE_MODELOPT_SCRATCH_FP8_X,
    LIE_MODELOPT_SCRATCH_FP8_ROW_SCALE,
    LIE_MODELOPT_SCRATCH_COUNT
} lie_cuda_modelopt_scratch_id;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,max_ends,prefill,moe_prefill,compute_major,prefill_fp8;
    uint64_t device_budget_bytes;
} lie_cuda_modelopt_scratch_options;
typedef struct {
    lie_cuda_modelopt_scratch_options options;
    uint64_t bytes[LIE_MODELOPT_SCRATCH_COUNT],total_bytes;
} lie_cuda_modelopt_scratch_layout;
typedef struct lie_cuda_modelopt_scratch lie_cuda_modelopt_scratch;
typedef struct {
    const lie_cuda_modelopt_scratch_layout *layout;
    void *stream;
    lie_cuda_span span[LIE_MODELOPT_SCRATCH_COUNT];
} lie_cuda_modelopt_scratch_view;
/* ModelOpt-only numerical scratch supplement to the shared State/Buffers
 * owner. Plans the max original BF16 HC, mixed face, PLE projection and plain
 * shared-FP4 partials for one rows-sized window. The two face banks remain
 * disjoint for one MoE's gate/up and down descriptors. Three further arrays
 * hold shared gate/up, activation and down results; PLE key/value use the face
 * bank partials at their earlier stage. Sequential layers reuse the arrays.
 * One 16-byte-aligned counts cell per decoder layer retains each routed
 * expert fault until completion, despite the numerical plan's per-call reset.
 * A separate status region retains PLE and attention faults per ordinal;
 * decoder layers cannot overwrite each other's diagnostics before sealing.
 * Prompt GDN Q/K/V/gate/beta/Y work is allocated once for the row window
 * and reused sequentially across its linear decoder layers.
 * moe_prefill=2 follows prefill; 0/1 selects the original independent MoE
 * pair format. The serial decode Buffer uses prefill=0, moe_prefill=1.
 * MXFP8 prompt runs conservatively plan their lane fallback if
 * the one-time exponent predicate has not yet been resolved. No weight or
 * cache allocation is included. Parent physical-pool overhead is separate. */
lie_status lie_cuda_modelopt_scratch_plan(const lie_qwen_modelopt_text_weights *,
    const lie_cuda_modelopt_text_weights *,const lie_cuda_modelopt_scratch_options *,
    lie_cuda_modelopt_scratch_layout *,lie_error *);
/* Creator-owned GPU arrays on the shared compute queue. Partial creation
 * returns a nonnull handle for checked close. Consumers retain the view until
 * actual stream completion; close refuses to fabricate completion. */
lie_status lie_cuda_modelopt_scratch_create(const lie_qwen_modelopt_text_weights *,
    const lie_cuda_modelopt_text_weights *,const lie_cuda_modelopt_scratch_options *,
    lie_cuda_memory *,lie_cuda_modelopt_scratch **,lie_error *);
lie_status lie_cuda_modelopt_scratch_borrow(lie_cuda_modelopt_scratch *,
    lie_cuda_modelopt_scratch_view *,lie_error *);
lie_status lie_cuda_modelopt_scratch_close(lie_cuda_modelopt_scratch **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
