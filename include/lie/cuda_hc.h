/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_H
#define LIE_CUDA_HC_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_HC_ABI 1u
enum { LIE_HC_WEIGHT_FRAGMENT=0u,LIE_HC_WEIGHT_TILED=1u };
typedef enum {
    LIE_HC_H,LIE_HC_PSS,LIE_HC_SCALE,LIE_HC_NORMED,LIE_HC_NORM_SUMS,
    LIE_HC_DOWN,LIE_HC_ACT,LIE_HC_ACT_SUMS,LIE_HC_INJECT,LIE_HC_UP,
    LIE_HC_MIXED,LIE_HC_MIX_SUMS,LIE_HC_DOWN_WORDS,LIE_HC_DOWN_SCALES,LIE_HC_DOWN_BIASES,
    LIE_HC_UP_WORDS,LIE_HC_UP_SCALES,LIE_HC_UP_BIASES,LIE_HC_BUFFER_COUNT
} lie_cuda_hc_buffer;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,dims,streams,low,has_inject,prefill;
    float epsilon;void *stream;
    lie_cuda_span buffers[LIE_HC_BUFFER_COUNT];
    lie_kernel_setup *kernel_setup; /* Same borrowed parent as its projections. */
    /* Additive source layout; every containing ABI1 consumer must rebuild.
     * TILED selects the original eligible decode representation/branch only.
     * Zero retains the fragment projection/prefill and legacy contracts. TILED
     * omits global NORM_SUMS and UP, which must have empty spans. */
    uint32_t weight_layout;
} lie_cuda_hc_args;
typedef struct { uint32_t down_parts;uint64_t bytes[LIE_HC_BUFFER_COUNT]; } lie_cuda_hc_sizes;
/* BF16 H/normed/act/inject/up/mixed; F32 scale, PSS [rows,dims/256,streams]
 * and group32 sums. Decode DOWN is F32 [parts,rows,low+inject*streams];
 * prefill DOWN is BF16 [rows,low+inject*streams]. Fragment weights retain
 * padded parameters. Tiled decode weights are [ceil(N/64),K/32,64,4] raw words with
 * group-major unpadded BF16 parameters [K/32,N], matching the original loader.
 * Stream count is 1,2,4,8; dims multiple 512, low multiple 32. */
lie_status lie_cuda_hc_layout(const lie_cuda_hc_args *,lie_cuda_hc_sizes *,lie_error *);
lie_status lie_cuda_hc_validate(const lie_cuda_hc_args *,lie_cuda_hc_sizes *,lie_error *);
/* Original fused text decode: rows1..16, D2560/S4/LOW320, with/without injection.
 * Pure C17 selection; no backend query, payload read or qualification implied. */
int lie_cuda_hc_tiled_decode_eligible(const lie_cuda_hc_args *);
/* C17 norm -> down -> activation/injection -> up -> mix. No allocation, thread
 * creation, host wait or publication. All buffers are borrowed and disjoint.
 * Eligible decode windows up to 16 rows fuse norm/down and up/mix; prefill
 * and generic shapes retain the separate path. Fragment intermediates stay
 * valid; the explicit tiled branch omits global NORM_SUMS and UP like upstream.
 * Complete normalized BF16 producers supply NORMED, MMA and ordered group
 * sums; retained mixed BF16 supplies output and its group sums. Submission
 * is not completion; stream/span loans stay borrowed through completion/drain
 * and remain retained if draining fails. */
lie_status lie_cuda_hc_enqueue(const lie_cuda_hc_args *,lie_error *);
/* Immutable device U32 guard, aligned4/disjoint from every used HC span.
 * Nonzero suppresses all reads/writes, including both projections/partials.
 * Guard and operands stay pinned and ordered on the borrowed stream. */
lie_status lie_cuda_hc_guard_validate(const lie_cuda_hc_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *,lie_cuda_span,lie_error *);
/* Apply none (0), BF16 branch (1), ordered MoE slots (2), or F32 partials (3).
 * H/HOUT may be exactly equal (mutable working activation), otherwise disjoint.
 * All other spans must be disjoint. mode 0 copies H if needed and computes PSS.
 * INJECT is BF16 [rows,streams]; Y BF16/F32 [rows,slots,dims], WEIGHTS F32
 * [rows,slots]; BRANCH BF16 [rows,dims] or F32 [parts,rows,dims]. The combined
 * branch rounds to BF16; blending uses one BF16 FMA(branch,inject,H), matching
 * the original compiled instruction contract, then computes ordered PSS. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,dims,streams,mode,slots,parts,y_f32;
    void *stream;lie_cuda_span h,hout,pss,branch,inject,y,weights;
} lie_cuda_hc_writeback_args;
typedef struct { uint64_t h,pss,branch,inject,y,weights; } lie_cuda_hc_writeback_sizes;
lie_status lie_cuda_hc_writeback_layout(const lie_cuda_hc_writeback_args *,lie_cuda_hc_writeback_sizes *,lie_error *);
lie_status lie_cuda_hc_writeback_validate(const lie_cuda_hc_writeback_args *,lie_cuda_hc_writeback_sizes *,lie_error *);
lie_status lie_cuda_hc_writeback_enqueue(const lie_cuda_hc_writeback_args *,lie_error *);
/* Additive guarded submission. fault is a disjoint, aligned device U32 span:
 * nonzero suppresses every output write and branch read. The same stream must
 * order the fault producer before this call. Success still means submitted. */
lie_status lie_cuda_hc_writeback_guard_validate(const lie_cuda_hc_writeback_args *,lie_cuda_span fault,lie_error *);
lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *,lie_cuda_span fault,lie_error *);
/* Success means submitted, not complete. Owner validates completed numerical/
 * fault state before publishing. Even cancelled/failed calls retain all spans. */
#ifdef __cplusplus
}
#endif
#endif
