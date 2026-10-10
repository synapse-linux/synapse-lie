/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MODELOPT_MOE_WEIGHTS_H
#define LIE_QWEN_MODELOPT_MOE_WEIGHTS_H
#include "lie/qwen_dense_weights.h"
#include "lie/qwen_mlx.h"
#ifdef __cplusplus
extern "C" {
#endif

/* One source triple for weights.py::moe_nvfp4. All component sources borrow
 * the pinned weight index. Codes and block scales are byte-identical to the
 * checkpoint; global_scale is converted to F32 by the later GPU loader. */
typedef struct {
    lie_weight_component codes,block_scale,global_scale;
    uint32_t rows,columns;
} lie_qwen_nvfp4_projection;
typedef struct lie_qwen_modelopt_moe_weights lie_qwen_modelopt_moe_weights;
typedef struct {
    lie_weight_component router,shared_gate;
    /* Original raw().to(bfloat16) branch when gate_proj is not E4M3. */
    lie_weight_component shared_plain[3];
    /* Original face() branch when gate_proj is E4M3. */
    lie_qwen_dense_face shared_gate_up,shared_down;
    uint32_t experts,dims,width,shared_width;
    uint32_t shared_fp8_route;
} lie_qwen_modelopt_moe_view;

/* Metadata-only single-rank binding of the routed NVFP4 and shared expert
 * checkpoint route. stem includes the selected model/layer prefix and '.mlp'.
 * No payload I/O, GPU packing, dequantization, or forward. */
lie_status lie_qwen_modelopt_moe_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,
                                               const char *stem,lie_qwen_modelopt_moe_weights **,
                                               lie_error *);
void lie_qwen_modelopt_moe_weights_close(lie_qwen_modelopt_moe_weights **);
lie_status lie_qwen_modelopt_moe_weights_view(const lie_qwen_modelopt_moe_weights *,
                                               lie_qwen_modelopt_moe_view *,lie_error *);
/* matrix 0=gate, 1=up, 2=down; expert is 0..experts-1. */
lie_status lie_qwen_modelopt_moe_weights_projection(const lie_qwen_modelopt_moe_weights *,
                                                     uint32_t expert,uint32_t matrix,
                                                     lie_qwen_nvfp4_projection *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
