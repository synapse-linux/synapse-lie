/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_WEIGHTS_H
#define LIE_CUDA_QWEN4EXP_WEIGHTS_H
#include "lie/cuda_weight_source.h"
#include "lie/qwen4exp_norm_scale.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN4EXP_WEIGHTS_ABI 3u
typedef struct lie_cuda_qwen4exp_weights lie_cuda_qwen4exp_weights;
/* Encoded device bytes plus their validated GGUF interpretation. CUDA kernels
 * dispatch on type/rank/dimensions; callers never infer format from byte size. */
typedef struct {
    lie_cuda_span encoded;
    uint32_t type,rank;
    uint64_t dimensions[LIE_GGUF_RANK_LIMIT];
} lie_cuda_qwen4exp_tensor_view;
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint64_t resident_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen4exp_weights_options;
typedef struct {
    uint32_t tensor_count,resident_tensor_count;
    uint32_t cscale_tensor_count,bf16_tensor_count;
    /* source_bytes are original device tensors; cscale_bytes are derived F32
     * gammas; bf16_view_bytes count only extra storage for non-BF16 sources.
     * bf16_tensor_count covers all GDN/PLE runtime views. */
    uint64_t source_bytes,cscale_bytes,bf16_view_bytes,resident_bytes;
    uint64_t ple_file_bytes,metadata_bytes,max_tensor_bytes;
} lie_cuda_qwen4exp_weights_sizes;
typedef struct {
    uint32_t loaded,failed,loaded_tensors,resident_tensors;
    uint32_t cscale_ready,cscale_mode,cscale_tensors,bf16_tensors;
    uint32_t bf16_views_ready,reserved0,reserved1,reserved2;
    /* loaded_bytes includes original tensors and both derived arenas. */
    uint64_t resident_bytes,loaded_bytes,cscale_bytes,bf16_view_bytes,ple_file_bytes;
} lie_cuda_qwen4exp_weights_state;
/* Metadata-only plan for the 48-layer AR working set. The original BF16 PLE
 * remains file-backed; the separate MTP block is not loaded by this AR owner.
 * resident_budget_bytes must be available before any payload read. */
lie_status lie_cuda_qwen4exp_weights_plan(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen4exp_weights_options *,lie_cuda_qwen4exp_weights_sizes *,lie_error *);
/* Creator/device-only blocking startup. Reads each admitted original tensor
 * through the shared direct-reader/O_DIRECT fallback and detaches its raw bytes
 * into the shared CUDA allocator. It reads small norm/control tensors to
 * reproduce TensorFold cscale detection and the BF16 casts used for GDN and
 * PLE convolutions, retaining both derived arenas and all original GGUF
 * encodings. A partial handle is returned for checked close on failure. No CPU
 * forward or PLE preload occurs. Each eligible GDN Q8 qkv/z plus Q8/F32
 * beta/alpha group and each QSA Q8 q/k/v/index-q/index-k group share one raw
 * adjacent parent, uploaded directly into exact child views; no
 * new resident copy, quantization or device repack is introduced. Model,
 * reader and memory outlive this owner. */
lie_status lie_cuda_qwen4exp_weights_create(const lie_qwen4exp_gguf *,
    lie_direct_reader *,lie_cuda_memory *,const lie_cuda_qwen4exp_weights_options *,
    lie_cuda_qwen4exp_weights **,lie_error *);
lie_status lie_cuda_qwen4exp_weights_load(lie_cuda_qwen4exp_weights *,lie_error *);
/* Immutable device span for a bound AR tensor, valid after load until close.
 * A missing/foreign descriptor returns an empty span. All kernels must retain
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
lie_status lie_cuda_qwen4exp_weights_snapshot(const lie_cuda_qwen4exp_weights *,
    lie_cuda_qwen4exp_weights_state *,lie_error *);
/* Retires every resident allocation and reader/memory loan; failures preserve
 * the owner and exact remaining spans for a checked retry. */
lie_status lie_cuda_qwen4exp_weights_close(lie_cuda_qwen4exp_weights **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
