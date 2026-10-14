/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_MULTI_H
#define LIE_CUDA_ATTN_MULTI_H
#include "lie/cuda_attn_prep.h"
#include "lie/cuda_attention.h"
#include "lie/row_tables.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_ATTN_MULTI_ABI 1u
/* Additive immutable owner binding for projection/layer composition. Numeric
 * descriptors are derived from the enclosing block, never supplied twice.
 * Tables must be sealed exact HOST/DEVICE copies. Retain this object and all
 * referred loans through completion or failure drain; no ownership transfer. */
#define LIE_CUDA_ATTN_MULTI_BINDING_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,layer;
    lie_row_tables_args tables;
    lie_cuda_span device_ints,device_pointers;
    lie_row_tables_span positions;
} lie_cuda_attn_multi_binding;
typedef struct {
    uint32_t abi_version,struct_bytes,layer;
    lie_row_tables_args tables;
    lie_cuda_span device_ints,device_pointers;
    lie_row_tables_span positions; /* HOST immutable lie_cuda_span[streams]. */
    lie_cuda_attn_prep_args prep;
    lie_cuda_qsa_score_args index;
    lie_cuda_qsa_select_args selection;
    lie_cuda_attention_args attention;
} lie_cuda_attn_multi_args;
/* Additive dynamic-storage binding. All base capacities/contexts keep the
 * fixed workspace extent; selected per-stream cache loans have the exact
 * actual extents in capacities HOST U32[streams]. DEVICE capacities are
 * sealed exact copies on the base stream, borrowed through completion/drain.
 * No descriptor, cache/position, HOST or DEVICE capacity loan may alias any
 * other retained operand/metadata role. The caller supplies these uploads;
 * enqueue adds no allocation, upload, wait, worker or accepted frontier. */
/* Dynamic binding partials use the original NCH=ceil(min(fixed,2051)/512).
 * For fixed<=2048, index/selection score spans are empty as in AttnScratch;
 * no score/select launch occurs. Explicit LIE status arrays stay retained. */
#define LIE_CUDA_ATTN_MULTI_STORAGE_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes;
    const lie_cuda_attn_multi_args *args;
    lie_row_tables_span capacities;
    lie_cuda_span device_capacities;
} lie_cuda_attn_multi_storage;
/* Enclosing block/layer storage binding. Numeric descriptors are derived from
 * the block, never supplied twice. Borrow the separate base binding and exact
 * HOST/DEVICE capacities immutably through completion or failed draining.
 * Derived descriptors are consumed during enqueue and never escape it. */
#define LIE_CUDA_ATTN_MULTI_STORAGE_BINDING_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes;
    const lie_cuda_attn_multi_binding *binding;
    lie_row_tables_span capacities;
    lie_cuda_span device_capacities;
} lie_cuda_attn_multi_storage_binding;
/* Complete attn_multi.layer order for Q24/KV2/D256, index Q4/D128, ratio4,
 * budget2048, BF16 or KV8, text positions. MTP/vision compute is separate.
 * Common descriptors cover all rows; context==capacity is an admission bound,
 * not the actual score/chunk bound. Actual bounds come from table first/counts.
 * First stream caches/position must match common descriptor bindings. All six
 * fields K,V,KS,VS,IKC,POOLED are current loans; unused BF16 scales are empty.
 * index.pool_status borrows U32[streams]; other scratch covers all rows.
 * DEVICE tables must be exact sealed copies of the HOST table description;
 * this metadata API cannot establish device identity/sealing by itself.
 * Owner serializes immutable table/position loans and retains every cache,
 * scratch, HOST and DEVICE loan through actual completion or failure drain.
 * Whole validation precedes submission. In-place cache candidates are not
 * rolled back on partial failure. No allocation, worker, HTTP, wait or commit.
 * Additional finite/status checks are explicit LIE work. Whole algorithm and
 * selected model acceptance require separate source-bound GPU evidence. */
lie_status lie_cuda_attn_multi_validate(const lie_cuda_attn_multi_args *,lie_error *);
lie_status lie_cuda_attn_multi_guard_validate(const lie_cuda_attn_multi_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_multi_enqueue(const lie_cuda_attn_multi_args *,lie_error *);
lie_status lie_cuda_attn_multi_guard_enqueue(const lie_cuda_attn_multi_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_multi_storage_validate(const lie_cuda_attn_multi_storage *,lie_error *);
lie_status lie_cuda_attn_multi_storage_guard_validate(const lie_cuda_attn_multi_storage *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_multi_storage_enqueue(const lie_cuda_attn_multi_storage *,lie_error *);
lie_status lie_cuda_attn_multi_storage_guard_enqueue(const lie_cuda_attn_multi_storage *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
