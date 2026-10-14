/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_WEIGHT_SOURCE_H
#define LIE_CUDA_WEIGHT_SOURCE_H
#include "lie/cuda_memory.h"
#include "lie/qwen4exp_gguf.h"
#include "lie/cuda_weight_pack.h"
#include "lie/weight_ahead.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_weight_source lie_cuda_weight_source;
typedef struct lie_cuda_weight_tensor lie_cuda_weight_tensor;
typedef struct {
    uint32_t max_loans;
    uint64_t metadata_budget_bytes;
} lie_cuda_weight_source_options;
typedef struct {
    uint32_t loans,retained,failed;
    uint64_t metadata_bytes,ahead_tensors,direct_tensors,source_bytes;
} lie_cuda_weight_source_state;
/* Original _Reader.get: take the named ReadAhead future if present, otherwise
 * allocate on the compute stream and call the original Reader.device. GPU
 * storage feeds GPU preparation directly; no HOST packing or D2H fallback.
 * Creator/current-device only. Pins Reader and the shared compute memory owner;
 * index and optional ReadAhead stay externally borrowed through checked close.
 * Reader, ReadAhead and memory must use that same compute queue. ReadAhead must
 * use native record_stream and ordered retirement. No worker is created here.
 * Partial creation can return an owner for checked close, without payload I/O. */
lie_status lie_cuda_weight_source_plan(const lie_cuda_weight_source_options *,uint64_t *,lie_error *);
lie_status lie_cuda_weight_source_create(const lie_weight_index *,lie_direct_reader *,lie_weight_ahead *,
    lie_cuda_memory *,const lie_cuda_weight_source_options *,lie_cuda_weight_source **,lie_error *);
/* Same device allocator/direct-reader ownership for the validated Antirez
 * Q2 GGUF catalogue. ReadAhead remains optional and is currently supported
 * only for Safetensors indexes; the original GGUF ranges retain their file
 * identity and use the shared two-slot direct-reader path. */
lie_status lie_cuda_weight_source_create_gguf(const lie_qwen4exp_gguf *,lie_direct_reader *,
    lie_cuda_memory *,const lie_cuda_weight_source_options *,lie_cuda_weight_source **,lie_error *);
/* Optional creator-only shard observer, installed before the first get. Called
 * after successful named upload/source validation, before loan publication.
 * No payload, recursive source operation or forward is allowed in it. Context
 * remains borrowed until checked close. Used for original touched-shard release. */
lie_status lie_cuda_weight_source_observe(lie_cuda_weight_source *,void *context,
    lie_status (*touch)(void *,const lie_weight_file *,lie_error *),lie_error *);
lie_status lie_cuda_weight_source_take(lie_cuda_weight_source *,const char *name,lie_cuda_weight_tensor **,lie_error *);
/* Upload original bytes into an exclusive caller-owned device slice on this
 * source's compute queue. Exact tensor extent, no allocation/conversion or
 * device-to-device copy. ReadAhead sources are refused before I/O. The caller
 * retains the complete owning allocation through actual stream retirement,
 * including partial failure; the source never frees the slice. Failure after
 * upload begins poisons the source. Adjacent original tensors can thus share
 * one parent allocation without another resident copy. */
lie_status lie_cuda_weight_source_upload(lie_cuda_weight_source *,const char *name,
    lie_cuda_span destination,lie_error *);
/* Same get, additionally verifying the exact borrowed checkpoint descriptor
 * before taking a future, allocating GPU storage or reading any payload. */
lie_status lie_cuda_weight_source_component(lie_cuda_weight_source *,const lie_weight_component *,lie_cuda_weight_tensor **,lie_error *);
lie_cuda_span lie_cuda_weight_tensor_span(const lie_cuda_weight_tensor *);
/* Submit all consumers on the recorded compute queue before ordered release.
 * A failed release retains the exact loan for retry, including failed loads.
 * This is allocation retirement, not actual GPU completion or a HOST wait. */
lie_status lie_cuda_weight_tensor_retire(lie_cuda_weight_tensor **,lie_error *);
/* Persistent original tensor ownership: transfer a whole raw allocation/cut
 * without a D2D copy or free. Destination is empty/disjoint. The caller pins
 * the same shared memory parent through actual retirement; source/Reader/
 * ReadAhead may then close independently. Failure preserves loan/destination. */
lie_status lie_cuda_weight_tensor_detach(lie_cuda_weight_tensor **,lie_cuda_span *,lie_error *);
/* Resolve all three whole tensors and return only the selected matrix plane.
 * One rank-3 upload therefore serves the original full expert array. Plane
 * slicing reads metadata only. loans must initially be NULL; partial failure
 * retains any successful entries for explicit retirement. part is published
 * only on complete success. Caller can fetch every original HC projection
 * before enqueueing any packing, preserving original fine-grained order. */
lie_status lie_cuda_weight_source_affine(lie_cuda_weight_source *,const lie_affine4 *,
    lie_cuda_weight_tensor *loans[3],lie_cuda_weight_stack_part *,lie_error *);
lie_status lie_cuda_weight_source_snapshot(lie_cuda_weight_source *,lie_cuda_weight_source_state *,lie_error *);
/* Immutable creator-only compute queue loan; keep source/memory alive. */
void *lie_cuda_weight_source_stream(const lie_cuda_weight_source *);
/* Refuses public loans before mutation. Failed take allocations are retained
 * internally and retired on their actual queue before unpinning the parents. */
lie_status lie_cuda_weight_source_close(lie_cuda_weight_source **,lie_error *);
/* Failure shutdown first retires internally retained takes, without unpinning
 * Reader while read-ahead callbacks still run. Refuses public loans. The caller
 * can then join ReadAhead and finally close this source; failed retirement keeps
 * its exact allocation/loan and poisons the source. No HOST completion claim. */
lie_status lie_cuda_weight_source_retire_retained(lie_cuda_weight_source *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
