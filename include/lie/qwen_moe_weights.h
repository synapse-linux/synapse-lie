/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MOE_WEIGHTS_H
#define LIE_QWEN_MOE_WEIGHTS_H
#include "lie/qwen_mlx.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_moe_weights lie_qwen_moe_weights;
typedef struct {
    uint32_t experts,dims,width;
    lie_affine4_layout gate_raw,down_raw,shared_gate_raw;
    size_t gate_up_expert_bytes,down_expert_bytes,router_source_bytes,router_bytes;
    uint64_t payload_bytes;
} lie_qwen_moe_weight_layout;
/* Metadata-only explicit-stem binding; all routed expert planes plus shared
 * expert last. Owns views and borrows the index. Shared/routed widths must match.
 * No GPU, I/O payload or dequantization at bind; close before index. */
lie_status lie_qwen_moe_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,const char *stem,lie_qwen_moe_weights **,lie_error *);
void lie_qwen_moe_weights_close(lie_qwen_moe_weights **);
lie_status lie_qwen_moe_weights_layout(const lie_qwen_moe_weights *,lie_qwen_moe_weight_layout *,lie_error *);
/* Blocking loading-owner reads of one expert matrix: gate=0, up=1, down=2.
 * Exact raw affine4 bytes; pack with lie_expert4_pack. No read-time allocation. */
lie_status lie_qwen_moe_weights_expert(const lie_qwen_moe_weights *,uint32_t expert,unsigned matrix,void *,size_t,lie_error *);
/* BF16 routed router rows, excluding the last shared-gate row. The shared gate
 * remains raw affine4 and must be expanded on the GPU into that last row.
 * Any failed read invalidates the complete staging destination. */
lie_status lie_qwen_moe_weights_router(const lie_qwen_moe_weights *,void *,size_t,lie_error *);
lie_status lie_qwen_moe_weights_shared_gate(const lie_qwen_moe_weights *,void *,size_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
