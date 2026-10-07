/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_WEIGHT_PACK_H
#define LIE_CUDA_WEIGHT_PACK_H
#include "lie/cuda_qmm.h"
#include "lie/weights.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_CUDA_WEIGHT_FRAGMENT=1,LIE_CUDA_WEIGHT_TILED=2};
/* GPU-resident U32 words and BF16 scale/bias planes. Preparation rearranges
 * original bits; it never dequantizes, requantizes or reads back to the CPU.
 * All outputs are disjoint from each other and the borrowed source planes.
 * stream/buffers belong to the current CUDA creator, retained through actual
 * completion even after partially submitted failure. No allocation or wait. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns,layout;void *stream;
    lie_cuda_span words,scales,biases,out_words,out_scales,out_biases;
} lie_cuda_weight_pack_args;
typedef struct {lie_affine4_layout raw,packed;} lie_cuda_weight_pack_sizes;
lie_status lie_cuda_weight_pack_plan(const lie_cuda_weight_pack_args *,lie_cuda_weight_pack_sizes *,lie_error *);
lie_status lie_cuda_weight_pack_validate(const lie_cuda_weight_pack_args *,lie_cuda_weight_pack_sizes *,lie_error *);
lie_status lie_cuda_weight_pack_enqueue(const lie_cuda_weight_pack_args *,lie_error *);
/* Original cscale: BF16 -> F32, optionally add 1.0 in binary32 round-to-nearest.
 * Finite classification/calibration is separate. No host conversion/readback,
 * allocation or wait; input/output disjoint and retained through enqueue. */
typedef struct {
    uint32_t abi_version,struct_bytes,count,add_one;void *stream;
    lie_cuda_span input,output;
} lie_cuda_weight_norm_args;
lie_status lie_cuda_weight_norm_validate(const lie_cuda_weight_norm_args *,lie_error *);
lie_status lie_cuda_weight_norm_enqueue(const lie_cuda_weight_norm_args *,lie_error *);
/* Original stack_q4: cat words first, then scales, then biases, in supplied
 * matrix order; packing is a separate subsequent operation. Parts are HOST
 * descriptors for GPU spans, borrowed only until enqueue returns. */
typedef struct {uint32_t rows;lie_cuda_span words,scales,biases;} lie_cuda_weight_stack_part;
typedef struct {
    uint32_t abi_version,struct_bytes,columns,count;void *stream;
    const lie_cuda_weight_stack_part *parts;
    lie_cuda_span words,scales,biases;
} lie_cuda_weight_stack_args;
lie_status lie_cuda_weight_stack_plan(const lie_cuda_weight_stack_args *,lie_affine4_layout *,lie_error *);
lie_status lie_cuda_weight_stack_validate(const lie_cuda_weight_stack_args *,lie_affine4_layout *,lie_error *);
lie_status lie_cuda_weight_stack_enqueue(const lie_cuda_weight_stack_args *,lie_error *);
/* Original experts_pack.cu kernel, complete E,N,K arrays, group32/group64.
 * Outputs [E,N/32,K/group,128*(group/32)+32] U32. The original make() packs
 * gate and up separately, then stacks them along dimension3. */
typedef struct {
    uint32_t abi_version,struct_bytes,experts,rows,columns,group;void *stream;
    lie_cuda_span words,scales,biases,output;
} lie_cuda_expert_pack_args;
typedef struct {uint64_t words,parameters,output,blocks;uint32_t block_bytes;} lie_cuda_expert_pack_sizes;
lie_status lie_cuda_expert_pack_plan(const lie_cuda_expert_pack_args *,lie_cuda_expert_pack_sizes *,lie_error *);
lie_status lie_cuda_expert_pack_validate(const lie_cuda_expert_pack_args *,lie_cuda_expert_pack_sizes *,lie_error *);
lie_status lie_cuda_expert_pack_enqueue(const lie_cuda_expert_pack_args *,lie_error *);
typedef struct {
    uint32_t abi_version,struct_bytes,experts,rows,columns,group,matrices;void *stream;
    lie_cuda_span input[2],output;
} lie_cuda_expert_stack_args;
lie_status lie_cuda_expert_stack_validate(const lie_cuda_expert_stack_args *,lie_cuda_expert_pack_sizes *,lie_error *);
lie_status lie_cuda_expert_stack_enqueue(const lie_cuda_expert_stack_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
