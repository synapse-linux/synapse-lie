/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_CYCLE_INTERNAL_H
#define LIE_CUDA_QWEN_CYCLE_INTERNAL_H
#include "cuda_qwen_state_internal.h"
#include "lie/cuda_gdn_cycle.h"
struct lie_qwen_state_cycle {
    lie_pending_rows *core;
    lie_cuda_gdn_cycle *owner;
    lie_pending_rows_ticket ticket;
    lie_cuda_gdn_cycle_sizes sizes;
    void *arena;
    lie_cuda_span status;
    lie_cuda_span convolution[LIE_QWEN_MLX_LAYERS],recurrent[LIE_QWEN_MLX_LAYERS];
    uint32_t layers,selected,decode_seen,attached,mode;
};
lie_status lie_qwen_cycle_plan_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t,lie_cuda_gdn_cycle_sizes *,lie_pending_rows_options *,lie_error *);
lie_status lie_qwen_cycle_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,
                               lie_cuda_gdn_cycle_sizes *,lie_pending_rows_options *,lie_error *);
lie_status lie_qwen_cycle_seal(lie_cuda_qwen_state *,lie_cuda_span,lie_error *);
lie_status lie_qwen_cycle_poll(lie_cuda_qwen_state *,uint32_t *,lie_error *);
lie_status lie_qwen_cycle_resolve(lie_cuda_qwen_state *,uint32_t,uint32_t *,lie_error *);
lie_status lie_qwen_cycle_close(lie_cuda_qwen_state *,lie_error *);
lie_status lie_qwen_cycle_binding(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,lie_cuda_gdn_cycle **,lie_pending_rows_ticket *,lie_error *);
#endif
