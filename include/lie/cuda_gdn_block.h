/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_BLOCK_H
#define LIE_CUDA_GDN_BLOCK_H
#include "lie/cuda_gdn.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GDN_BLOCK_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_qmm_args input,output;
    lie_cuda_gdn_args gdn;
} lie_cuda_gdn_block_args;
/* Stacked affine32 input -> DeltaNet -> affine32 output, one sequence.
 * Both projections produce BF16. Required identities: input.output = GDN P,
 * output.x = GDN output, output.sums = GDN sums, one stream/mode/row count.
 * All other extents are disjoint. Replay uses the lower-level state primitive.
 * No allocation, host wait or publication; all buffers stay pinned even on a
 * failed enqueue. Candidates require completed-device and numerical validation.
 * Pre/post hyper-connections and the full model graph are outside this block. */
lie_status lie_cuda_gdn_block_validate(const lie_cuda_gdn_block_args *,lie_error *);
lie_status lie_cuda_gdn_block_enqueue(const lie_cuda_gdn_block_args *,lie_error *);
/* Same branch with input.sums supplied by upstream BF16 input production. */
lie_status lie_cuda_gdn_block_enqueue_summed(const lie_cuda_gdn_block_args *,lie_error *);
/* Immutable aligned upstream U32, disjoint from all canonical spans. Nonzero
 * suppresses numerical operand reads/writes; guard is never reset.
 * Keep guard and operands alive/immutable through device completion. */
lie_status lie_cuda_gdn_block_guard_validate(const lie_cuda_gdn_block_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_block_guard_enqueue(const lie_cuda_gdn_block_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_block_guard_enqueue_summed(const lie_cuda_gdn_block_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
