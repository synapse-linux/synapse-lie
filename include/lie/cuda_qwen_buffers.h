/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_BUFFERS_H
#define LIE_CUDA_QWEN_BUFFERS_H
#include "lie/cuda_memory.h"
#include "lie/cuda_qwen_weights.h"
#include "lie/cuda_hc.h"
#include "lie/cuda_moe.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_BUFFERS_ABI 1u
typedef enum {
    LIE_QWB_IDS,LIE_QWB_IDS_HOST,LIE_QWB_LAST,LIE_QWB_LAST_HOST,
    LIE_QWB_H,LIE_QWB_PSS,LIE_QWB_NORMED,LIE_QWB_XS_NORMED,LIE_QWB_DN,LIE_QWB_DN_MIX,
    LIE_QWB_ACT,LIE_QWB_XS_ACT,LIE_QWB_INJ_A,LIE_QWB_INJ_M,LIE_QWB_UP,LIE_QWB_MIXED,LIE_QWB_XS_MIXED,LIE_QWB_BRANCH,
    LIE_QWB_PA,LIE_QWB_Q,LIE_QWB_IQ,LIE_QWB_ATTN_PO,LIE_QWB_ATTN_PM,LIE_QWB_ATTN_PL,LIE_QWB_ATTN_OUT,
    LIE_QWB_ATTN_IDS,LIE_QWB_ATTN_NK,LIE_QWB_ATTN_SPARSE,LIE_QWB_ATTN_SCORES,LIE_QWB_GATED,LIE_QWB_XS_GATED,
    LIE_QWB_MOE_LOGITS,LIE_QWB_MOE_PICK,LIE_QWB_MOE_WTS,LIE_QWB_MOE_MEMBERS,LIE_QWB_MOE_ITEMS,LIE_QWB_MOE_COUNTS,
    LIE_QWB_MOE_RANK,LIE_QWB_MOE_HIST,LIE_QWB_MOE_ACT,LIE_QWB_MOE_Y,
    LIE_QWB_PROJ,LIE_QWB_WINDOWS,LIE_QWB_SID,LIE_QWB_CONV_PTR,LIE_QWB_POS_BLK,LIE_QWB_GOUT,LIE_QWB_GXS,
    LIE_QWB_ATTN_O,LIE_QWB_STREAMS,LIE_QWB_LOGITS,
    LIE_QWB_PART_BRANCH,LIE_QWB_PART_MOE,LIE_QWB_G_BRANCH,LIE_QWB_G_MOE,LIE_QWB_CAND,LIE_QWB_CAND_ALL,
    LIE_QWB_PLE_W,LIE_QWB_PLE_S,LIE_QWB_PLE_B,LIE_QWB_PLE_HW,LIE_QWB_PLE_HS,LIE_QWB_PLE_HB,LIE_QWB_PLE_V,LIE_QWB_PLE_HV,
    LIE_QWB_PLE_EMB,LIE_QWB_XS_PLE,LIE_QWB_PLE_KEYS,LIE_QWB_PLE_VALS,LIE_QWB_PLE_GATED,LIE_QWB_PLE_PSS,LIE_QWB_PLE_NROW,
    LIE_QWB_PART,LIE_QWB_MTP_E,LIE_QWB_MTP_XE,LIE_QWB_MTP_EO,LIE_QWB_MTP_HN,LIE_QWB_MTP_XH,LIE_QWB_MTP_HS,LIE_QWB_MTP_IN,
    LIE_QWB_COUNT
} lie_cuda_qwen_buffer_id;
typedef enum { LIE_QWB_I32=1,LIE_QWB_I64,LIE_QWB_BF16,LIE_QWB_F32,LIE_QWB_I16 } lie_cuda_qwen_buffer_dtype;
typedef enum { LIE_QWB_EMPTY,LIE_QWB_ZERO,LIE_QWB_WINDOW_INDICES } lie_cuda_qwen_buffer_init;
typedef struct {
    uint32_t rank,shape[4],dtype,pinned,initialization;
    uint64_t bytes,allocation_bytes;
} lie_cuda_qwen_buffer_tensor;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,capacity,prefill,moe_prefill,world,head_vocab;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen_buffers_options;
typedef struct {
    lie_cuda_qwen_buffers_options options;
    uint32_t hidden,streams,low,width,slots,experts,linear_layers,attention_rows,attention_chunks,projection_width,moe_tile;
    lie_cuda_qwen_buffer_tensor tensors[LIE_QWB_COUNT];
    uint64_t device_tensor_bytes,device_allocation_bytes,pinned_bytes,metadata_bytes;
} lie_cuda_qwen_buffers_layout;
typedef struct lie_cuda_qwen_buffers lie_cuda_qwen_buffers;
typedef struct {
    const lie_cuda_qwen_buffers_layout *layout;
    void *stream,*staged_event;
    lie_cuda_span tensors[LIE_QWB_COUNT],moe_counts_backing;
} lie_cuda_qwen_buffers_view;
typedef struct { uint32_t holds,failed,closing,device_allocations,pinned_allocations; } lie_cuda_qwen_buffers_status;
/* Complete original Buffers/AttnScratch/MoEBuffers/Plan constructor geometry,
 * including unused MTP tensors, both PLE formats, original item allocation at
 * TILE16 and one-element small-plan rank/hist sentinels. moe_prefill=2 selects
 * the original None/default (prefill); 0/1 is an explicit override. No payload
 * access. Logical counts has two I32 fields; its allocation has a separately
 * reported four-byte diagnostic suffix required by LIE's existing guard. */
const char *lie_cuda_qwen_buffer_name(uint32_t);
lie_status lie_cuda_qwen_buffers_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_buffers_options *,lie_cuda_qwen_buffers_layout *,lie_error *);
/* Each original tensor is a separate request to the shared native allocator,
 * in original constructor order. HOST tensors are independently pinned. Zero
 * and window initialization are ordered on that owner's existing queue; no
 * new worker or compute stream. Returns a retained poisoned handle after any
 * partial creation failure. All budgets checked before allocations. */
lie_status lie_cuda_qwen_buffers_create(const lie_qwen_mlx_config *,const lie_cuda_qwen_buffers_options *,lie_cuda_memory *,lie_cuda_qwen_buffers **,lie_error *);
/* A hold loans every immutable descriptor and mutable tensor. Initialization
 * and consumers must use the exact ordered queue. Release requires the caller
 * to have retired every actual GPU/I/O consumer; a counter is not completion. */
lie_status lie_cuda_qwen_buffers_hold(lie_cuda_qwen_buffers *,lie_cuda_qwen_buffers_view *,lie_error *);
lie_status lie_cuda_qwen_buffers_release(lie_cuda_qwen_buffers *,lie_error *);
lie_status lie_cuda_qwen_buffers_snapshot(lie_cuda_qwen_buffers *,lie_cuda_qwen_buffers_status *,lie_error *);
/* Preserve all weight/launch arguments and bind actual original shared HC/MoE
 * tensors. Decode down partials use original part, prompt down uses dn/dn_mix.
 * These constructors validate the real numerical contracts without submitting
 * work. Hold and same-queue ordering are mandatory through consumer retirement. */
lie_status lie_cuda_qwen_buffers_hc_bind(const lie_cuda_qwen_buffers_view *,uint32_t injection_mlp,lie_cuda_hc_args *,lie_error *);
lie_status lie_cuda_qwen_buffers_moe_bind(const lie_cuda_qwen_buffers_view *,lie_cuda_moe_args *,lie_error *);
/* No outstanding holds. Drain before retiring initialization/consumers and
 * independently allocated tensors. Failed drain/free/unpin retains the handle
 * and all remaining allocations. Never destroys the shared queue or allocator. */
lie_status lie_cuda_qwen_buffers_close(lie_cuda_qwen_buffers **,lie_error *);
typedef enum { LIE_QWB_DECODE,LIE_QWB_DRAFT,LIE_QWB_PREFILL,LIE_QWB_GROUP_COUNT } lie_cuda_qwen_buffer_role;
typedef struct {
    uint32_t abi_version,struct_bytes,slots,depth,prefill_rows,capacity,has_mtp,converged,head_vocab;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen_buffers_group_options;
typedef struct {
    lie_cuda_qwen_buffers_layout roles[LIE_QWB_GROUP_COUNT];uint32_t present[LIE_QWB_GROUP_COUNT];
    uint64_t device_tensor_bytes,device_allocation_bytes,pinned_bytes,metadata_bytes;
} lie_cuda_qwen_buffers_group_layout;
typedef struct lie_cuda_qwen_buffers_group lie_cuda_qwen_buffers_group;
/* Original MultiDecoder's complete three Buffers calls, in buf/mbuf/pbuf
 * order. Decode rows=slots*(depth+1), including AR; draft buffers allocated
 * whenever weights actually contain MTP, irrespective of draft selection.
 * Converged prompt buffer adds the entire decode capacity, not live C1 rows.
 * Plans/admission cover the whole group before its first resource request.
 * GDN round/state/five-slot/cache/warmup ownership is a separate next stage. */
lie_status lie_cuda_qwen_buffers_group_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_buffers_group_options *,lie_cuda_qwen_buffers_group_layout *,lie_error *);
lie_status lie_cuda_qwen_buffers_group_create(const lie_qwen_mlx_config *,const lie_cuda_qwen_buffers_group_options *,lie_cuda_memory *,lie_cuda_qwen_buffers_group **,lie_error *);
lie_status lie_cuda_qwen_buffers_group_hold(lie_cuda_qwen_buffers_group *,uint32_t role,lie_cuda_qwen_buffers_view *,lie_error *);
lie_status lie_cuda_qwen_buffers_group_release(lie_cuda_qwen_buffers_group *,uint32_t role,lie_error *);
/* Refuse while any role has consumers, before releasing any other role.
 * One shared-queue drain retires the entire group. Partial failures retain
 * remaining children and allocator pins; the shared queue is never destroyed. */
lie_status lie_cuda_qwen_buffers_group_close(lie_cuda_qwen_buffers_group **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
