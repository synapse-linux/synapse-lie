/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_INTERNAL_H
#define LIE_CUDA_GDN_INTERNAL_H
#include "lie/cuda_gdn.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_gdn_device(const lie_cuda_gdn_args *,lie_error *);
lie_status lie_cuda_gdn_decode(const lie_cuda_gdn_args *,lie_cuda_span,uint32_t,lie_error *);
lie_status lie_cuda_gdn_front(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_prefill(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_back(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_replay(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_tail(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
/* The fixed typed prefill reads BF16 [rows,16384] followed by [rows,96].
 * The owner retains both projection loans and all state until retirement. */
enum { LIE_GDN_TYPED_PREFILL_ROWS = 2048 };
lie_status lie_cuda_gdn_typed_prefill_enqueue(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_front_typed_prefill(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_back_typed_prefill(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_tail_typed_prefill(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
