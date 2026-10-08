/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_WRITE_NORM_H
#define LIE_CUDA_HC_WRITE_NORM_H
#include "lie/cuda_hc.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_HC_WRITE_NORM_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_hc_writeback_args writeback;
    float epsilon;
    lie_cuda_span scale,normed,sums;
} lie_cuda_hc_write_norm_args;
typedef struct {
    lie_cuda_hc_writeback_sizes writeback;
    uint64_t scale,normed,sums;
} lie_cuda_hc_write_norm_sizes;
/* Original write_norm: one row/four warps, ordered 256-column square sums,
 * whole-tensor producers before blend/normalization/reduction consumers,
 * rounded BF16 stores and group32 sums from those same retained values.
 * Modes0..4; mode4 is the
 * original K-slice form of mode3, accepted only by this additive contract.
 * H/HOUT can be exactly equal or disjoint; every other consumed loan and the
 * immutable aligned U32 guard is disjoint. Mode0 also copies a disjoint HOUT
 * to preserve the immutable-input C owner. Success is submission only.
 * All operands/outputs and stream remain borrowed through completion/drain.
 * No allocation, host wait, guard reset, thread or state publication. */
lie_status lie_cuda_hc_write_norm_layout(const lie_cuda_hc_write_norm_args *,lie_cuda_hc_write_norm_sizes *,lie_error *);
lie_status lie_cuda_hc_write_norm_validate(const lie_cuda_hc_write_norm_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_write_norm_guard_enqueue(const lie_cuda_hc_write_norm_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_write_norm_released_guard_enqueue(const lie_cuda_hc_write_norm_args *,lie_cuda_span,lie_error *);
typedef struct { uint32_t passed,checked,cached,mismatch,backend_failed; } lie_cuda_hc_write_norm_qualification;
/* Private original seed1927/rows7/D2560/streams4/slots9/parts3, modes0..4.
 * Blocking setup only. Once-per-device decision, released fallback on an
 * exact mismatch or drained exception; an undrained failure remains fatal.
 * Admitted scratch/stream remain borrowed until completion. No model RNG
 * mutation, GPU allocation or retained device/model/stream loans. */
uint64_t lie_cuda_hc_write_norm_scratch_bytes(void);
lie_status lie_cuda_hc_write_norm_prepare(int,int,int,uint32_t,uint32_t,void *,lie_cuda_span,
                                        lie_cuda_hc_write_norm_qualification *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
