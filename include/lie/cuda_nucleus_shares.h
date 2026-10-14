/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NUCLEUS_SHARES_H
#define LIE_CUDA_NUCLEUS_SHARES_H
#include "lie/cuda_topk_order.h"
#include "lie/cuda_pointwise.h"
#include "lie/cuda_reduce.h"
#include "lie/cuda_cat.h"
#include "lie/nucleus.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_NUCLEUS_SHARES_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,count;
    int64_t offset;
    lie_cuda_topk_order_args ordered;
    lie_cuda_row_reduce_device reduce_device;
    lie_cuda_span mass,ids,kept,padding,padded_values,padded_ids,padded_kept;
    lie_cuda_span sums,reduce_scratch,shard,host_shard,packet,host_packet,host_values;
} lie_cuda_nucleus_shares_args;
typedef struct {
    uint32_t rows,width,k,count,pad,packet_columns;
    uint64_t packet_bytes,value_bytes;
    lie_cuda_topk_order_sizes ordered;
    lie_cuda_pointwise_sizes points[4];
    lie_cuda_gather_sizes gather;
    lie_cuda_reduce_sizes sum;
    lie_cuda_cat_sizes cats[4];
} lie_cuda_nucleus_shares_sizes;
/* Original TensorFold _shares(one_rank,...,id_map=NULL), including sorted
 * F64 top-k for the entire width, I64 offset ADD even for0, original padding,
 * mass gather, HOST I64 shard transfer, I64 sum and five-input packed cat.
 * count can exceed width; k MUST be min(count,width). Separate top-k/sort SDK
 * metadata is prepared at admission. No mapped-ID or multi-rank shortcut.
 * All consumed loans are disjoint across every stage. One padding loan is
 * reused only after each original separate cat, in stream order. Unused loans
 * are empty. Inputs scaled/mass survive readback and any whole-shard retry.
 * host_shard/host_packet are borrowed pinned HOST loans; host_values is ordinary
 * writable HOST storage when rows>1, otherwise empty. No payload is read by
 * validate, no allocation/query; refusal preserves the output descriptor. */
lie_status lie_cuda_nucleus_shares_validate(const lie_cuda_nucleus_shares_args *,lie_cuda_nucleus_shares_sizes *,lie_error *);
/* Prefix through original8-byte HOST->GPU shard copy. This WRITES host_shard.
 * Original tensor(...device=CUDA) synchronizes after this copy; caller preserves
 * that frontier through the existing reactive completion before calling the
 * second entry. No blocking wait, extra event, thread or hot allocation.
 * No sum/packed cat/readback may be submitted before that retirement. */
lie_status lie_cuda_nucleus_shares_begin(const lie_cuda_nucleus_shares_args *,lie_error *);
/* Call ONLY after the original shard-copy frontier has retired successfully.
 * Queues original mass sum, packed strided cat and one whole-packet D2H.
 * Caller then retires the existing completion before reading HOST data. */
lie_status lie_cuda_nucleus_shares_after_shard_retired(const lie_cuda_nucleus_shares_args *,lie_error *);
/* Call ONLY after packet completion and checked guard success. Preserve original
 * np.ascontiguousarray values: rows1 borrows packet, rows>1 copies values into
 * host_values. I64 planes stay strided views of the original packed loan.
 * No allocation, device call, worker/wait, draw or State/token publication.
 * Caller serializes the two queue phases and view; retains EVERY used loan and
 * immutable descriptor through completion/failed drain. Partial outputs are
 * private, not atomic; these contracts alone do not certify retirement. */
lie_status lie_cuda_nucleus_shares_view_retired(const lie_cuda_nucleus_shares_args *,const uint64_t *,const lie_sampling *,double,lie_nucleus_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
