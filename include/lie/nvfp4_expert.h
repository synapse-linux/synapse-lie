/* SPDX-License-Identifier: MIT AND Apache-2.0 */
#ifndef LIE_NVFP4_EXPERT_H
#define LIE_NVFP4_EXPERT_H
#include "lie/weights.h"
#ifdef __cplusplus
extern "C" {
#endif

/* TensorFold cuda/nvfp4/experts.py::pack layout: one 32-output x 32-input
 * block has 128 little-endian code words followed by 16 scale words. Gate
 * and up use adjacent slots, down uses one slot. This is a checked byte
 * permutation only: no dequantization, model forward or GPU allocation. */
#define LIE_NVFP4_EXPERT_BLOCK_BYTES 576u
lie_status lie_nvfp4_expert_bytes(uint32_t rows,uint32_t columns,uint32_t matrices,
                                 size_t *bytes,lie_error *);
lie_status lie_nvfp4_expert_pack(uint32_t rows,uint32_t columns,uint32_t matrices,uint32_t slot,
                                const void *codes,size_t codes_bytes,
                                const void *scales,size_t scales_bytes,
                                void *out,size_t out_bytes,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
