/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTENTION_H
#define LIE_CUDA_ATTENTION_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_ATTENTION_ABI 1u
enum { LIE_ATTENTION_POSITION=1, LIE_ATTENTION_UPSTREAM=2,
       LIE_ATTENTION_SELECTION=4, LIE_ATTENTION_NUMERIC=8 };
typedef struct {
    uint32_t abi_version,struct_bytes,rows,capacity,context,bits;
    void *stream;
    lie_cuda_span position,q,k,v,k_scales,v_scales,ids,counts,sparse;
    lie_cuda_span prep_status,selection_status;
    lie_cuda_span partial_o,partial_m,partial_l,out,plan_status,chunk_status,status;
} lie_cuda_attention_args;
typedef struct {
    uint64_t position,q,k,v,k_scales,v_scales,ids,counts,sparse;
    uint64_t prep_status,selection_status;
    uint64_t partial_o,partial_m,partial_l,out,plan_status,chunk_status,status;
} lie_cuda_attention_sizes;
/* Q24/KV2/D256, scale=1/16, QSA budget2048/ratio4/ID width2052.
 * q/out BF16[rows,24,256]; cache bits0 BF16 or bits8 I8[capacity,2,256],
 * or bits4 U8[capacity,2,128], low nibble first. Quantized caches use
 * F16[capacity,2,8] scales. Input Q already carries H32 for either quantized
 * cache; the merged result is rotated back. Scratch always has five
 * chunks: F32[rows,5,24,256] and two F32[rows,5,24]. IDs are increasing
 * complete aligned four-token blocks followed by the unfinished dense tail.
 * Dense rows ignore IDs. Statuses U32: prep/status scalar, others [rows].
 * All used spans aligned4/disjoint, unused scale spans empty. */
lie_status lie_cuda_attention_layout(const lie_cuda_attention_args *,lie_cuda_attention_sizes *,lie_error *);
lie_status lie_cuda_attention_validate(const lie_cuda_attention_args *,lie_cuda_attention_sizes *,lie_error *);
/* Additive original scalar-window storage contract. capacity is the fixed
 * workspace extent, cache_capacity is actual K/V/scales storage. Require
 * rows<=context<=cache_capacity<=capacity. Original partial NCH is
 * ceil(min(capacity,2051)/512); global QSA is capacity>2048. Legacy layouts
 * and entries remain unchanged. Dense non-QSA rows ignore IDs/counts/sparse.
 * A storage merge numeric fault suppresses its twelve-head KV-group output;
 * require completed work AND scalar status==0 before candidate use/commit.
 * HOST shape validation is not DEVICE sealing or numerical qualification. */
lie_status lie_cuda_attention_storage_layout(const lie_cuda_attention_args *,uint32_t,lie_cuda_attention_sizes *,lie_error *);
lie_status lie_cuda_attention_storage_validate(const lie_cuda_attention_args *,uint32_t,lie_cuda_attention_sizes *,lie_error *);
lie_status lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *,uint32_t,lie_error *);
/* Enqueue reset -> plan/guard -> chunks -> merge, on the caller's stream.
 * No allocation, host wait, new thread or committed frontier. Failed plan or
 * chunk rows leave out untouched; other candidate heads/rows may be dirty.
 * A merge numeric fault suppresses that head's writes. Require successful
 * completion AND scalar status==0 before use/commit. Retain every span until
 * completion, also on cancellation or partial enqueue failure. Cache is read-only. */
lie_status lie_cuda_attention_enqueue(const lie_cuda_attention_args *,lie_error *);

#define LIE_CUDA_ATTN_GATE_ABI 1u
enum { LIE_ATTN_GATE_UPSTREAM=1, LIE_ATTN_GATE_NUMERIC=2 };
typedef struct {
    uint32_t abi_version,struct_bytes,rows;
    void *stream;
    lie_cuda_span input,projected,upstream_status,out,sums,status;
} lie_cuda_attn_gate_args;
typedef struct { uint64_t input,projected,upstream_status,out,sums,status; } lie_cuda_attn_gate_sizes;
/* Gate BF16 attention with projected BF16[rows,13952] Q/gate channels;
 * out BF16[rows,6144], sums F32[rows,192] of consecutive 32 output values.
 * Reads only gate channels in projected. All spans aligned4/disjoint.
 * Same lifetime/completion contract; upstream is attention's scalar status. */
lie_status lie_cuda_attn_gate_layout(const lie_cuda_attn_gate_args *,lie_cuda_attn_gate_sizes *,lie_error *);
lie_status lie_cuda_attn_gate_validate(const lie_cuda_attn_gate_args *,lie_cuda_attn_gate_sizes *,lie_error *);
lie_status lie_cuda_attn_gate_enqueue(const lie_cuda_attn_gate_args *,lie_error *);
/* Serial AR: consume the completed attention scalar in the gate's existing
 * upstream check. OR its exact bits and GATE_UPSTREAM into gate status; the
 * caller's existing post-gate sticky launch then publishes both to its
 * session guard. This removes only the pre-gate sticky launch. */
lie_status lie_cuda_attn_gate_serial_attention_validate(const lie_cuda_attn_gate_args *,lie_cuda_span attention_status,lie_cuda_attn_gate_sizes *,lie_error *);
lie_status lie_cuda_attn_gate_serial_attention_enqueue(const lie_cuda_attn_gate_args *,lie_cuda_span attention_status,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
