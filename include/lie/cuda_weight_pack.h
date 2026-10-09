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
/* Original cscale: BF16 -> F32, then optional separate 1.0 + F32 operation.
 * DELTA requires its independent F32 intermediate; SCALE uses output directly.
 * Finite classification/calibration is separate. No host conversion/readback,
 * allocation or wait; every used span is disjoint and retained through enqueue. */
typedef struct {
    uint32_t abi_version,struct_bytes,count,add_one;void *stream;
    lie_cuda_span input,output,intermediate;
} lie_cuda_weight_norm_args;
lie_status lie_cuda_weight_norm_validate(const lie_cuda_weight_norm_args *,lie_error *);
/* Individual stages validate only their consumed/live spans. BF16 cast may
 * precede DELTA output allocation; add does not inspect the retired BF16 source. */
lie_status lie_cuda_weight_norm_cast_validate(const lie_cuda_weight_norm_args *,lie_error *);
lie_status lie_cuda_weight_norm_add_validate(const lie_cuda_weight_norm_args *,lie_error *);
/* Separate stages permit original raw/intermediate lifetime retirement between
 * calls. add_enqueue reads only intermediate, never input; SCALE adds no work. */
lie_status lie_cuda_weight_norm_cast_enqueue(const lie_cuda_weight_norm_args *,lie_error *);
lie_status lie_cuda_weight_norm_add_enqueue(const lie_cuda_weight_norm_args *,lie_error *);
lie_status lie_cuda_weight_norm_enqueue(const lie_cuda_weight_norm_args *,lie_error *);
/* Original qmm.dequantize(...).to(BF16): F32 product, then F32 bias add,
 * then BF16 conversion, as three separately submitted stages. Explicitly no
 * FMA. The caller admits both F32 intermediates and retains them on failure.
 * Used for the small shared router gate, not CPU/expert model execution. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns;void *stream;
    lie_cuda_span words,scales,biases,product,sum,output;
} lie_cuda_weight_dequantize_args;
lie_status lie_cuda_weight_dequantize_validate(const lie_cuda_weight_dequantize_args *,lie_error *);
lie_status lie_cuda_weight_dequantize_enqueue(const lie_cuda_weight_dequantize_args *,lie_error *);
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
/* Original cuda/nvfp4/experts.py::pack, followed by make()'s gate/up stack.
 * Codes [E,N,K/2] U8 and scales [E,N,K/16] E4M3 bytes are already resident
 * on the borrowed compute queue. Pack produces [E,N/32,K/32,144] U32; stack
 * interlaces two such arrays as [E,N/32,K/32,2,144]. Per-expert global F32
 * scales are separate, as in the original. No host staging or wait. */
typedef struct {
    uint32_t abi_version,struct_bytes,experts,rows,columns;void *stream;
    lie_cuda_span codes,scales,output;
} lie_cuda_nvfp4_expert_pack_args;
typedef struct {
    uint64_t codes,scales,output,blocks;
} lie_cuda_nvfp4_expert_pack_sizes;
lie_status lie_cuda_nvfp4_expert_pack_plan(const lie_cuda_nvfp4_expert_pack_args *,
                                           lie_cuda_nvfp4_expert_pack_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_expert_pack_validate(const lie_cuda_nvfp4_expert_pack_args *,
                                               lie_cuda_nvfp4_expert_pack_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_expert_pack_enqueue(const lie_cuda_nvfp4_expert_pack_args *,lie_error *);
typedef struct {
    uint32_t abi_version,struct_bytes,experts,rows,columns;void *stream;
    lie_cuda_span gate,up,output;
} lie_cuda_nvfp4_expert_stack_args;
lie_status lie_cuda_nvfp4_expert_stack_validate(const lie_cuda_nvfp4_expert_stack_args *,
                                                lie_cuda_nvfp4_expert_pack_sizes *,lie_error *);
lie_status lie_cuda_nvfp4_expert_stack_enqueue(const lie_cuda_nvfp4_expert_stack_args *,lie_error *);
/* qwen4_exp/cuda/nvfp4.py::fp4_from_bf16. The BF16 bits remain unchanged in
 * [N/64,K/64,64,64] tile order; F32 [K/16,N] and [N] scales are exactly 1.
 * Shared experts use this identity-scaled table on the FP4 kernel. All spans
 * are caller-owned device loans; no host conversion or synchronization. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns;void *stream;
    lie_cuda_span input,tiled,scale,scale2;
} lie_cuda_bf16_fp4_table_args;
typedef struct {uint64_t input,tiled,scale,scale2;} lie_cuda_bf16_fp4_table_sizes;
lie_status lie_cuda_bf16_fp4_table_plan(const lie_cuda_bf16_fp4_table_args *,
                                       lie_cuda_bf16_fp4_table_sizes *,lie_error *);
lie_status lie_cuda_bf16_fp4_table_validate(const lie_cuda_bf16_fp4_table_args *,
                                           lie_cuda_bf16_fp4_table_sizes *,lie_error *);
lie_status lie_cuda_bf16_fp4_table_enqueue(const lie_cuda_bf16_fp4_table_args *,lie_error *);
/* TensorFold raw(...).to(torch.bfloat16) for ModelOpt parameters.
 * BF16 is copied by the caller; other numeric catalogue dtypes convert on device.
 * This stage does not quantize the FP4-style table. */
typedef struct {
    uint32_t abi_version,struct_bytes,count,dtype;void *stream;
    lie_cuda_span input,output;
} lie_cuda_weight_bf16_cast_args;
lie_status lie_cuda_weight_bf16_cast_validate(const lie_cuda_weight_bf16_cast_args *,lie_error *);
lie_status lie_cuda_weight_bf16_cast_enqueue(const lie_cuda_weight_bf16_cast_args *,lie_error *);
/* Original cscale's tensor.float() for numeric source norms. Unlike the BF16
 * matrix cast this preserves F32 values before an optional 1.0 add. */
typedef struct {
    uint32_t abi_version,struct_bytes,count,dtype;void *stream;
    lie_cuda_span input,output;
} lie_cuda_weight_plain_f32_args;
lie_status lie_cuda_weight_plain_f32_validate(const lie_cuda_weight_plain_f32_args *,lie_error *);
lie_status lie_cuda_weight_plain_f32_enqueue(const lie_cuda_weight_plain_f32_args *,lie_error *);
/* tensorfold/cuda/nvfp4/linear.py::Mx8Linear.from_checkpoint. The E4M3
 * matrix [N,K] and E8M0 per-32 scale bytes [N,K/32] become the original
 * fragment-order W8 and [Npad/64,K/64,64,2] scale arrays, Npad=ceil(N/128)*128.
 * Padded weights are zero and padded scales have exponent 127. No numeric
 * conversion or synchronization; every consumed span remains caller-owned. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns;void *stream;
    lie_cuda_span weight,scale,out_weight,out_scale;
} lie_cuda_mxfp8_face_args;
typedef struct {uint32_t padded_rows;uint64_t weight,scale,out_weight,out_scale;} lie_cuda_mxfp8_face_sizes;
lie_status lie_cuda_mxfp8_face_plan(const lie_cuda_mxfp8_face_args *,lie_cuda_mxfp8_face_sizes *,lie_error *);
lie_status lie_cuda_mxfp8_face_validate(const lie_cuda_mxfp8_face_args *,lie_cuda_mxfp8_face_sizes *,lie_error *);
lie_status lie_cuda_mxfp8_face_enqueue(const lie_cuda_mxfp8_face_args *,lie_error *);
/* Fp8BlockLinear.column_scales: numeric scale_inv [ceil(N/128),K/128] is
 * converted by tensor.float() to F32, repeated for 128 output rows and two
 * 64-input groups, producing [N,K/64]. Exact source payload is retained
 * until the enqueue drains. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns,dtype;void *stream;
    lie_cuda_span scale_inv,row_scales;
} lie_cuda_fp8_block_expand_args;
typedef struct {uint64_t scale_inv,row_scales;} lie_cuda_fp8_block_expand_sizes;
lie_status lie_cuda_fp8_block_expand_plan(const lie_cuda_fp8_block_expand_args *,lie_cuda_fp8_block_expand_sizes *,lie_error *);
lie_status lie_cuda_fp8_block_expand_validate(const lie_cuda_fp8_block_expand_args *,lie_cuda_fp8_block_expand_sizes *,lie_error *);
lie_status lie_cuda_fp8_block_expand_enqueue(const lie_cuda_fp8_block_expand_args *,lie_error *);
/* Fp8BlockLinear.from_rows: E4M3 fragment order plus padded/tiled F32
 * column scales [Npad/64,K/64,64], padded values 1.0 exactly. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns;void *stream;
    lie_cuda_span weight,row_scales,out_weight,out_scale;
} lie_cuda_fp8_block_face_args;
typedef struct {uint32_t padded_rows;uint64_t weight,row_scales,out_weight,out_scale;} lie_cuda_fp8_block_face_sizes;
lie_status lie_cuda_fp8_block_face_plan(const lie_cuda_fp8_block_face_args *,lie_cuda_fp8_block_face_sizes *,lie_error *);
lie_status lie_cuda_fp8_block_face_validate(const lie_cuda_fp8_block_face_args *,lie_cuda_fp8_block_face_sizes *,lie_error *);
lie_status lie_cuda_fp8_block_face_enqueue(const lie_cuda_fp8_block_face_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
