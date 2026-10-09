/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SCALAR_H
#define LIE_CUDA_SCALAR_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Queue one DEVICE U32 State/control write on the caller's ordered stream.
 * A successful return is submission only; the caller retains the destination
 * until completion and poisons its owner after any partial enqueue error. */
lie_status lie_cuda_scalar_u32_enqueue(lie_cuda_span,uint32_t,void *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
