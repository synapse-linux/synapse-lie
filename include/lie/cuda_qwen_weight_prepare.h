/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_WEIGHT_PREPARE_H
#define LIE_CUDA_QWEN_WEIGHT_PREPARE_H
#include "lie/cuda_weight_source.h"
#include "lie/cuda_qwen_weights.h"
#include "lie/qwen_weight_sources.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_weight_prepare lie_cuda_qwen_weight_prepare;
/* Bounded creator-owned GPU preparation scope, externally borrowing the source
 * through close and pinning the same shared compute memory owner. All resident
 * output spans are already admitted/allocated by the caller. Source cuts and
 * intermediate planes stay retained on partial failure, for checked close.
 * Enqueue success is not completion; resident outputs remain caller-owned. */
size_t lie_cuda_qwen_weight_prepare_storage(void);
lie_status lie_cuda_qwen_weight_prepare_create(lie_cuda_weight_source *,lie_cuda_memory *,uint64_t metadata_budget,
    lie_cuda_qwen_weight_prepare **,lie_error *);
/* Original HC ordering: fetch down/injection/up, tiled down/up, norm, then
 * fragment down/up. Both stack calls cat each plane independently, including
 * a one-part final mixer. No CPU staging or per-tensor HOST synchronization. */
lie_status lie_cuda_qwen_hc_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_hc_weights *,
    lie_qwen_norm_mode,lie_cuda_qwen_hc_weights *,lie_error *);
/* Original complete single-device GDN order: input stack, conv gather (identity
 * channel order at TP1), fetch output triple, A_log/dt_bias/norm, output pack.
 * Parameters use the existing immutable GDN byte layout. */
lie_status lie_cuda_qwen_gdn_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_gdn_weights *,
    lie_cuda_qwen_branch_weights *,lie_error *);
/* Both original pre-FC norms precede either FC read/pack. The MTP layer/mixer
 * are prepared separately with their normal typed component functions. */
lie_status lie_cuda_qwen_mtp_fc_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_mtp_weights *,
    lie_qwen_norm_mode,lie_cuda_qwen_mtp_weights *,lie_error *);
lie_status lie_cuda_qwen_weight_prepare_close(lie_cuda_qwen_weight_prepare **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
