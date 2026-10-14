/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_WEIGHTS_H
#define LIE_CUDA_QWEN4EXP_WEIGHTS_H
#include "lie/cuda_weight_source.h"
#include "lie/cuda_qmm.h"
#include "lie/qwen4exp_norm_scale.h"
#include "lie/cuda_qwen4exp_profile.h"
#include "lie/qwen4exp_expert_pack.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN4EXP_WEIGHTS_ABI 12u
typedef struct lie_cuda_qwen4exp_weights lie_cuda_qwen4exp_weights;
/* Encoded device bytes plus their validated GGUF interpretation. CUDA kernels
 * dispatch on type/rank/dimensions; callers never infer format from byte size. */
typedef struct {
    lie_cuda_span encoded;
    uint32_t type,rank;
    uint64_t dimensions[LIE_GGUF_RANK_LIMIT];
    /* Present only on an original resident view. These let an explicitly
     * budgeted prefill adapter request a retained derivative without guessing
     * a tensor from its address or dimensions. A joined view retains its
     * origin; the owner admits only its exact registered Q8 projection bundle. */
    lie_cuda_qwen4exp_weights *owner;
    const lie_qwen4exp_tensor *source;
    uint64_t fp8_prefill_budget_bytes;
    /* Borrowed owner diagnostics, also retained by joined typed views. */
    lie_qwen4exp_dispatch_profile *profile;
    /* Zero is original storage. Packed-only expert views carry shape/type
     * metadata and an empty encoded span; the matching MoE packed loan is
     * mandatory. Values use lie_expert_pack_kind. */
    uint32_t packed_only;
    /* Decode-only lossless Q8 planes; original encoded stays available for
     * prefill, joined projections and the independent K64 candidate. */
    lie_cuda_span packed_q8_codes,packed_q8_scales;
    /* First child of an admitted adjacent projection bundle may also carry
     * the complete Q8 prefix for a decode-only joint projection. */
    lie_cuda_span packed_joint_q8_codes,packed_joint_q8_scales;
    uint32_t packed_joint_q8_columns;
    /* Optional lossy HC derivative; bit0 decode, bit1 prefill. Original
     * encoded/type remain authoritative outside explicitly selected phases. */
    lie_cuda_span hc_q8;
    uint32_t hc_q8_phase_mask;
} lie_cuda_qwen4exp_tensor_view;
uint32_t lie_cuda_qwen4exp_hc_q8_variant(void);
static inline lie_cuda_qwen4exp_tensor_view lie_cuda_qwen4exp_hc_weight_phase(
    lie_cuda_qwen4exp_tensor_view v,uint32_t mode) {
    const uint32_t bit=mode==LIE_CUDA_QMM_DECODE?1u:mode==LIE_CUDA_QMM_PREFILL?2u:0u;
    if(v.hc_q8_phase_mask&bit) {
        v.encoded=v.hc_q8;v.type=LIE_GGUF_Q8_0;
        /* Derived weights cannot masquerade as an original Q8 FP8 source. */
        v.owner=NULL;v.source=NULL;v.fp8_prefill_budget_bytes=0;
        v.packed_q8_codes=(lie_cuda_span){0};v.packed_q8_scales=(lie_cuda_span){0};
        v.packed_joint_q8_codes=(lie_cuda_span){0};v.packed_joint_q8_scales=(lie_cuda_span){0};
        v.packed_joint_q8_columns=0;v.hc_q8_phase_mask=0;v.hc_q8=(lie_cuda_span){0};
    }
    return v;
}
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint64_t resident_budget_bytes,metadata_budget_bytes,fp8_prefill_budget_bytes;
    /* Gate/up bit0, down bit1: load lossless packed storage directly. Set
     * only when every consumer phase has selected the corresponding loader. */
    uint32_t packed_resident;
    /* Retain one exact planar Q8 sidecar for each eligible dense matrix,
     * including the tied vocabulary head; explicit zero keeps raw only. */
    uint32_t packed_dense_decode;
    /* bit0 GDN, bit1 QSA: admit packed Q8 bundle prefixes for selected
     * decode fusion. A mask bit requires packed_dense_decode. */
    uint32_t packed_joint_decode;
    /* Zero/original or explicit expanded IQ2 pair representation. */
    uint32_t packed_gate_up_kind;
} lie_cuda_qwen4exp_weights_options;
typedef struct {
    uint32_t tensor_count,resident_tensor_count;
    uint32_t cscale_tensor_count,bf16_tensor_count;
    /* source_bytes are original encoded tensor sizes; cscale_bytes are derived F32
     * gammas; bf16_view_bytes count only extra storage for non-BF16 sources.
     * bf16_tensor_count covers all GDN/PLE runtime views; resident_bytes
     * includes lossless packed replacements but excludes the optional FP8
     * ceiling and duplicate packed sidecars needed by mixed-phase consumers.
     * packed_resident_bytes is the original expert storage replaced by packing;
     * packed_dense_decode_bytes and packed_joint_decode_bytes are additive
     * decode-only Q8 storage. */
    uint64_t source_bytes,cscale_bytes,bf16_view_bytes,resident_bytes;
    uint64_t ple_file_bytes,metadata_bytes,max_tensor_bytes,fp8_prefill_budget_bytes;
    uint64_t packed_resident_bytes;
    uint64_t packed_dense_decode_bytes;
    uint64_t packed_joint_decode_bytes;
    /* Actual replacement allocation, distinct from original replaced bytes. */
    uint64_t packed_resident_storage_bytes;
    uint64_t hc_q8_bytes;
    uint32_t hc_q8_phase_mask;
} lie_cuda_qwen4exp_weights_sizes;
typedef struct {
    uint32_t loaded,failed,loaded_tensors,resident_tensors;
    uint32_t cscale_ready,cscale_mode,cscale_tensors,bf16_tensors;
    uint32_t bf16_views_ready,reserved0,reserved1,reserved2;
    /* loaded_bytes includes original tensors, derived arenas, packed dense
     * and joint planes, staged FP8 sidecars and packed expert views. */
    uint64_t resident_bytes,loaded_bytes,cscale_bytes,bf16_view_bytes,ple_file_bytes;
    uint64_t fp8_prefill_budget_bytes,fp8_prefill_bytes;
    uint64_t packed_expert_bytes;
    uint32_t packed_resident;
    uint64_t packed_dense_decode_bytes;
    uint64_t packed_joint_decode_bytes;
    uint64_t hc_q8_bytes;
    uint32_t hc_q8_phase_mask;
} lie_cuda_qwen4exp_weights_state;
/* Metadata-only plan for the 48-layer AR working set. The original BF16 PLE
 * remains file-backed; the separate MTP block is not loaded by this AR owner.
 * resident_budget_bytes must cover the resident set after packed replacement
 * (including any expanded IQ2 storage), plus the
 * opt-in fp8_prefill_budget_bytes and selected packed dense/joint bytes before any
 * payload read. A zero FP8 budget preserves native Q8 prefill. */
uint32_t lie_cuda_qwen4exp_weights_gate_up_kind(const lie_cuda_qwen4exp_weights *);
/* Creator-only borrowed cuBLAS handle, prepared during model startup in the
 * source-bound DS4 prefill build. NULL means that variant is not compiled. */
lie_status lie_cuda_qwen4exp_weights_dense_prefill_handle(
    lie_cuda_qwen4exp_weights *,void **,lie_error *);
lie_status lie_cuda_qwen4exp_weights_plan(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen4exp_weights_options *,lie_cuda_qwen4exp_weights_sizes *,lie_error *);
/* Creator/device-only blocking startup. Reads each admitted original tensor
 * through the shared direct-reader/O_DIRECT fallback and detaches its raw bytes
 * into the shared CUDA allocator. It reads small norm/control tensors to
 * reproduce TensorFold cscale detection and the BF16 casts used for GDN and
 * PLE convolutions, retaining derived arenas and original GGUF encodings
 * except experts explicitly replaced by lossless packed residency. A partial
 * handle is returned for checked close on failure. No CPU
 * forward or PLE preload occurs. Each eligible GDN Q8 qkv/z plus Q8/F32
 * beta/alpha group and each QSA Q8 q/k/v/index-q/index-k group share one raw
 * adjacent parent, uploaded directly into exact child views; no
 * new resident copy, quantization or device repack is introduced by the
 * default Q8-only profile. An explicit FP8 prefill budget enables separate,
 * lazy Q8_0 sidecars without modifying original views. Model, reader and
 * memory outlive this owner. */
lie_status lie_cuda_qwen4exp_weights_create(const lie_qwen4exp_gguf *,
    lie_direct_reader *,lie_cuda_memory *,const lie_cuda_qwen4exp_weights_options *,
    lie_cuda_qwen4exp_weights **,lie_error *);
lie_status lie_cuda_qwen4exp_weights_load(lie_cuda_qwen4exp_weights *,lie_error *);
/* Immutable device span for a bound AR tensor, valid after load until close.
 * A missing/foreign descriptor or a packed-only expert returns an empty span;
 * weights_view retains the latter's validated type and dimensions. Kernels retain
 * their consumers on the same ordered CUDA queue before owner close. */
lie_cuda_span lie_cuda_qwen4exp_weights_span(const lie_cuda_qwen4exp_weights *,
    const lie_qwen4exp_tensor *);
lie_status lie_cuda_qwen4exp_weights_view(const lie_cuda_qwen4exp_weights *,
    const lie_qwen4exp_tensor *,lie_cuda_qwen4exp_tensor_view *,lie_error *);
/* Derived F32 gamma view for an original cscale norm tensor. The raw view
 * remains separately available through weights_view; original bytes are never
 * changed. */
lie_status lie_cuda_qwen4exp_weights_norm_view(const lie_cuda_qwen4exp_weights *,
    const lie_qwen4exp_tensor *,lie_cuda_qwen4exp_tensor_view *,lie_error *);
/* TensorFold-compatible BF16 runtime view for GDN and PLE convolutions: an
 * original BF16 source is reused, while other supported source types get a
 * derived cast. The original GGUF view remains available through weights_view. */
lie_status lie_cuda_qwen4exp_weights_bf16_view(const lie_cuda_qwen4exp_weights *,
    const lie_qwen4exp_tensor *,lie_cuda_qwen4exp_tensor_view *,lie_error *);
typedef struct {
    lie_cuda_span fp8_weights,group_scales;
    uint32_t n,npad,k;
} lie_cuda_qwen4exp_fp8_prefill_view;
/* Lazily stages an original Q8_0 matrix once into an owner-retained E4M3
 * sidecar. The opt-in fp8_prefill_budget_bytes is reserved at plan time;
 * calls beyond that ceiling fail before allocation. The same stream must be
 * used to retrieve/reuse a staged view and for its dependent prefill MMA. */
lie_status lie_cuda_qwen4exp_weights_fp8_prefill_view(
    lie_cuda_qwen4exp_weights *,const lie_qwen4exp_tensor *,void *stream,
    lie_cuda_qwen4exp_fp8_prefill_view *,lie_error *);
/* Original tensor or registered homogeneous-Q8 projection bundle. The bundle
 * cache is distinct from each child cache; native F32 rates are excluded. */
lie_status lie_cuda_qwen4exp_weights_fp8_prefill_projection_view(
    const lie_cuda_qwen4exp_tensor_view *,void *stream,
    lie_cuda_qwen4exp_fp8_prefill_view *,lie_error *);
typedef struct {
    lie_cuda_span gate_up,down;
    lie_expert_pack_layout gate_up_layout,down_layout;
    uint32_t experts,layer;
} lie_cuda_qwen4exp_packed_experts_view;
/* Lossless, owner-retained packed storage for one layer, loaded at startup
 * when it replaces raw residency, otherwise lazy. Each expert's gate/up pair
 * and down matrix use Geo tile order; mixed-phase owners retain original views
 * for fallback. Reserved FP8 bytes are excluded from the
 * available resident budget. No stage is attempted if the sidecar will not
 * fit. Only packed SP03/04/06 loaders consume this view.
 * Release only after all dependent work on the ordered CUDA queue completes. */
lie_status lie_cuda_qwen4exp_weights_packed_experts_view(
    lie_cuda_qwen4exp_weights *,uint32_t layer,
    lie_cuda_qwen4exp_packed_experts_view *,lie_error *);
lie_status lie_cuda_qwen4exp_weights_packed_experts_release(
    lie_cuda_qwen4exp_weights *,uint32_t layer,lie_error *);
/* Gate/up-only resident view for SP03: avoids charging the Q2 down sidecar
 * until a down consumer is selected. Shares the same lossless pair layout. */
lie_status lie_cuda_qwen4exp_weights_packed_gate_up_view(
    lie_cuda_qwen4exp_weights *,uint32_t layer,lie_cuda_span *,lie_error *);
lie_status lie_cuda_qwen4exp_weights_packed_gate_up_release(
    lie_cuda_qwen4exp_weights *,uint32_t layer,lie_error *);
/* Independent down-only sidecar avoids retaining a duplicate gate/up pair
 * when SP03 and SP04 are enabled together. */
lie_status lie_cuda_qwen4exp_weights_packed_down_view(
    lie_cuda_qwen4exp_weights *,uint32_t layer,lie_cuda_span *,lie_error *);
lie_status lie_cuda_qwen4exp_weights_packed_down_release(
    lie_cuda_qwen4exp_weights *,uint32_t layer,lie_error *);
lie_status lie_cuda_qwen4exp_weights_snapshot(const lie_cuda_qwen4exp_weights *,
    lie_cuda_qwen4exp_weights_state *,lie_error *);
/* Creator-thread cumulative host dispatch/cache counters. Reset only between
 * retired trials; does not discard retained FP8 sidecars. Capture scope only
 * labels host records and never changes numerical phase or dispatch. */
lie_status lie_cuda_qwen4exp_weights_profile_snapshot(const lie_cuda_qwen4exp_weights *,
    lie_qwen4exp_dispatch_profile *,lie_error *);
lie_status lie_cuda_qwen4exp_weights_profile_reset(lie_cuda_qwen4exp_weights *,lie_error *);
lie_status lie_cuda_qwen4exp_weights_profile_capture(lie_cuda_qwen4exp_weights *,uint32_t,lie_error *);
/* Retires every resident allocation and reader/memory loan; failures preserve
 * the owner and exact remaining spans for a checked retry. */
lie_status lie_cuda_qwen4exp_weights_close(lie_cuda_qwen4exp_weights **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
