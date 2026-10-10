/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_PLE_H
#define LIE_CUDA_PLE_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_PLE_ABI 3u
enum { LIE_PLE_UPSTREAM=1u,LIE_PLE_EMBED=2u,LIE_PLE_GATE=4u,LIE_PLE_CONV=8u };
typedef enum {
    LIE_PLE_WORDS,LIE_PLE_SCALES,LIE_PLE_BIASES,LIE_PLE_X,LIE_PLE_XS,LIE_PLE_KEYS,LIE_PLE_VALUES,
    LIE_PLE_H,LIE_PLE_NK,LIE_PLE_NQ,LIE_PLE_NC,LIE_PLE_CW,LIE_PLE_TAIL,LIE_PLE_GATED,LIE_PLE_PSS,
    LIE_PLE_OUT,LIE_PLE_NROW,LIE_PLE_UPSTREAM_STATUS,LIE_PLE_EMBED_STATUS,LIE_PLE_GATE_STATUS,LIE_PLE_STATUS,
    LIE_PLE_BUFFER_COUNT
} lie_cuda_ple_buffer;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,dims,streams,heads,head_dim,taps,dilation,mode,table_bits;
    float epsilon,embedding_scale;
    void *stream;
    lie_cuda_span buffers[LIE_PLE_BUFFER_COUNT];
    lie_cuda_qmm_args key,value;
} lie_cuda_ple_args;
typedef struct { uint64_t bytes[LIE_PLE_BUFFER_COUNT];uint32_t tail_rows; } lie_cuda_ple_sizes;
/* Gathered rows [rows*heads,head_dim]: table_bits=4 (or zero for existing
 * source initializers) means affine4/group32. table_bits=16 means contiguous
 * BF16 in WORDS, with empty SCALES/BIASES; this is raw input, not PLE_VALUES
 * (the value projection output). WORDS alignment is two for BF16, four for
 * affine4. Two independent
 * packed projections, BF16 residual [rows,streams,dims] and normalized tail.
 * Norms are F32 SCALE; convolution weights BF16 [streams*dims,taps].
 * embedding_scale is the checkpoint table scale, explicitly 1 when absent.
 * Affine values round to BF16 BEFORE optional F32 scaling and a second BF16
 * rounding. Zero/negative finite scales are valid; zero is not a default.
 * All 27 canonical spans disjoint; projection inputs/sums/outputs alias only
 * the designated PLE spans. No implicit allocation, history or publication. */
lie_status lie_cuda_ple_layout(const lie_cuda_ple_args *,lie_cuda_ple_sizes *,lie_error *);
lie_status lie_cuda_ple_validate(const lie_cuda_ple_args *,lie_error *);
/* C17 ordered submission; immutable upstream U32 guards every numerical read.
 * Each status resets in stream order. After completion require zero final
 * status; failure leaves a dirty candidate. No CPU wait or new thread. */
lie_status lie_cuda_ple_enqueue(const lie_cuda_ple_args *,lie_error *);
/* Materialize the last tail_rows of [old tail; normalized rows[:keep]] into a
 * separate candidate. keep=0 is rollback. Immutable nonzero final status skips
 * all input reads/output writes. Does not commit token or model state. */
lie_status lie_cuda_ple_prefix_validate(const lie_cuda_ple_args *,uint32_t keep,lie_cuda_span candidate,lie_error *);
lie_status lie_cuda_ple_prefix_enqueue(const lie_cuda_ple_args *,uint32_t keep,lie_cuda_span candidate,lie_error *);
/* Additive exact H/OUT alias for the original mutable residual flow. Gate
 * consumes the old H before convolution; convolution reads/writes only its own
 * residual elements and uses separate gated/normed operands for other rows.
 * All other aliases remain forbidden; the prefix candidate remains separate.
 * Legacy APIs still require all canonical spans to be disjoint. */
lie_status lie_cuda_ple_inplace_validate(const lie_cuda_ple_args *,lie_error *);
lie_status lie_cuda_ple_inplace_enqueue(const lie_cuda_ple_args *,lie_error *);
lie_status lie_cuda_ple_inplace_prefix_validate(const lie_cuda_ple_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_ple_inplace_prefix_enqueue(const lie_cuda_ple_args *,uint32_t,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
