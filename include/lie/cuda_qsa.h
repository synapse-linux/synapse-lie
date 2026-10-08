/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QSA_H
#define LIE_CUDA_QSA_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QSA_ABI 1u
enum { LIE_QSA_POSITION_FAULT=1u,LIE_QSA_SCORE_FAULT=2u,LIE_QSA_UPSTREAM_FAULT=4u };
typedef struct {
    uint32_t abi_version,struct_bytes,rows,capacity,context,budget,ratio;
    void *stream;
    lie_cuda_span position,scores,ids,counts,sparse,status;
} lie_cuda_qsa_select_args;
typedef struct {
    uint32_t blocks,launch_blocks,id_width,top,tiled;
    uint64_t position,scores,ids,counts,sparse,status;
} lie_cuda_qsa_select_sizes;
/* scores: F32 [rows,ceil(capacity/ratio)], position: device U32 start token.
 * ids: I32 [rows,budget+ratio], counts/sparse: I32 [rows], status: U32 [rows].
 * context is the launch bound, rows <= context <= capacity <= 1048576.
 * budget is a positive multiple of ratio. All spans are disjoint/aligned4.
 * Output lists use ascending block ID, score ties prefer lower IDs. The
 * incomplete tail follows selected complete blocks. Dense rows do not use IDs.
 * Signed zeros follow the pinned ordered-F32 key, +0 ranks above -0.
 * Above 32768 launch blocks, four byte-radix passes use the original
 * TB4096/8-warp policy for rows>=64 and TB8192/16-warps otherwise. Digit
 * selection uses the original parallel histogram total/prefix/max formula,
 * retaining leading bytes at their original key positions. Listing performs
 * ordered tile-wide prefixes and stops after TOP blocks are placed. */
lie_status lie_cuda_qsa_select_layout(const lie_cuda_qsa_select_args *,lie_cuda_qsa_select_sizes *,lie_error *);
lie_status lie_cuda_qsa_select_validate(const lie_cuda_qsa_select_args *,lie_cuda_qsa_select_sizes *,lie_error *);
/* Enqueue only: no allocation, CPU wait, new thread or publication. Dynamic
 * position+rows beyond context/capacity faults every row; nonfinite consumed
 * sparse scores fault that row. Faulted counts/sparse become zero, IDs remain
 * untouched. Successful device completion and ALL status words zero are
 * required before use; retain all spans through completion even on failure.
 * Dense rows and unused score padding are not read/validated. */
lie_status lie_cuda_qsa_select_enqueue(const lie_cuda_qsa_select_args *,lie_error *);
/* Optional guarded entry: global_status U32[1], row_status U32[rows], both
 * immutable until selection finishes, disjoint from every selection span.
 * A nonzero upstream word suppresses all score reads and ID writes for the
 * affected row, returns zero counts/sparse and LIE_QSA_UPSTREAM_FAULT. */
lie_status lie_cuda_qsa_select_guard_validate(const lie_cuda_qsa_select_args *,lie_cuda_span,lie_cuda_span,lie_error *);
lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *,lie_cuda_span global_status,lie_cuda_span row_status,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
