/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NUCLEUS_MASS_H
#define LIE_CUDA_NUCLEUS_MASS_H
#include "lie/cuda_pointwise.h"
#include "lie/cuda_reduce.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_NUCLEUS_MASS_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns;
    double temperature;
    lie_cuda_row_reduce_device device;
    void *stream;
    lie_cuda_span logits,cast_f32,lane_a,lane_b,scaled,row_top,top,indices,mass,scratch,guard;
} lie_cuda_nucleus_mass_args;
typedef struct {
    lie_cuda_pointwise_sizes pointwise[8];
    lie_cuda_reduce_sizes row_max,world_max;
    uint64_t scratch_bytes;
    double denominator;
} lie_cuda_nucleus_mass_sizes;
/* Original TensorFold nucleus_rows one_rank flow: BF16->F32->F64,
 * HOST reciprocal/GPU multiply, row max AND singleton-world max (both retain
 * discarded I64 indices), subtract, exp, MASS multiply, floor, I64 cast.
 * Original operation order/typed kernels remain separate. Positive finite
 * temperature is clamped with max(T,1e-6), exactly as the original HOST rule.
 * All stages validate BEFORE any submission. No payload read or allocation.
 * Used extents are disjoint except temporal reuse: cast_f32 MAY bind exactly
 * lane_b's full loan (its prefix is used); mass MAY bind exactly lane_a.
 * Indices/reduction scratch are reused in queue order. Scaled/mass survive
 * for subsequent shares; no input logits/guard/accepted State alias allowed.
 * Multi-rank gather is not implemented by this one_rank composition. */
lie_status lie_cuda_nucleus_mass_validate(const lie_cuda_nucleus_mass_args *,lie_cuda_nucleus_mass_sizes *,lie_error *);
/* Enqueues all ten original operations on the borrowed ordered stream.
 * No query, readback, event, worker, wait, RNG or State publication is added.
 * All loans remain PRIVATE through caller completion/drain, also after partial
 * submission failure; outputs are not atomic. Caller owns failed retirement. */
lie_status lie_cuda_nucleus_mass_enqueue(const lie_cuda_nucleus_mass_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
