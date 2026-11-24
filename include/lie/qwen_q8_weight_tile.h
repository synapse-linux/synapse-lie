/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q8_WEIGHT_TILE_H
#define LIE_QWEN_Q8_WEIGHT_TILE_H
#include "lie/qwen_vector.h"
#include "lie/qwen_q8_weight_tile_layout.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Pure immutable format/loan planning. Original Q8_0 codes and half-scale bits
 * are permuted, never requantized. A partial last tile retains unused bytes.
 * This descriptor is not a resource owner, runtime registration or admission. */
typedef struct {
    uint32_t abi_version,blocks,tiles,pack_grid;
    size_t source_bytes,mirror_bytes;
} lie_qwen_q8_weight_tile_plan;
typedef struct {
    const void *source;
    void *mirror;
    size_t source_bytes,mirror_bytes;
} lie_qwen_q8_weight_tile_pack_binding;
typedef struct {
    const void *mirror,*input;
    float *output;
    size_t mirror_bytes,input_bytes,output_bytes;
} lie_qwen_q8_weight_tile_binding;
bool lie_qwen_q8_weight_tile_plan_make(size_t blocks,size_t budget,
                                      lie_qwen_q8_weight_tile_plan *);
bool lie_qwen_q8_weight_tile_plan_valid(const lie_qwen_q8_weight_tile_plan *);
bool lie_qwen_q8_weight_tile_pack_bind(const lie_qwen_q8_weight_tile_pack_binding *,
                                      const lie_qwen_q8_weight_tile_plan *);
bool lie_qwen_q8_weight_tile_bind(const lie_qwen_q8_weight_tile_binding *,
    const lie_qwen_dense_request *,bool ordinary_decode,
    const lie_qwen_q8_weight_tile_plan *,lie_qwen_vector_plan *);
#if defined(LIE_QWEN_Q8_WEIGHT_TILE_DIAGNOSTIC) && LIE_QWEN_Q8_WEIGHT_TILE_DIAGNOSTIC
/* Borrowed enqueue-only spans. Caller orders pack before consume, retains the
 * immutable mirror through all graphs, then retires users before destruction.
 * No allocation, ownership, CPU forward or stream synchronization here.
 * 0 success,-1 invalid before enqueue,-3 HIP enqueue failure. */
int lie_hip_qwen_q8_weight_tile_pack(const lie_qwen_q8_weight_tile_pack_binding *,
    const lie_qwen_q8_weight_tile_plan *,void *stream);
int lie_hip_qwen_q8_weight_tile(const lie_qwen_q8_weight_tile_binding *,
    const lie_qwen_dense_request *,bool ordinary_decode,
    const lie_qwen_q8_weight_tile_plan *,void *stream);
#endif
#ifdef __cplusplus
}
#endif
#endif
