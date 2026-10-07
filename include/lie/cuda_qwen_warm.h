/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_WARM_H
#define LIE_CUDA_QWEN_WARM_H
#include "lie/cuda_qwen_collective.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_WARM_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,stop_eos;
    double confidence;
} lie_cuda_qwen_warm_options;
typedef enum {
    LIE_QWARM_FILL,LIE_QWARM_FORWARD,LIE_QWARM_SAMPLE,LIE_QWARM_COMMIT,
    LIE_QWARM_JOIN,LIE_QWARM_DECODE,LIE_QWARM_REQUEST,
    LIE_QWARM_RETIRE,LIE_QWARM_DONE,LIE_QWARM_FAILED
} lie_cuda_qwen_warm_phase;
typedef struct {
    lie_cuda_qwen_warm_phase phase;
    lie_cuda_qwen_collective_phase collective_phase;
    uint32_t prompt_rows,prefill_passes,interior_cuts,decode_rounds,outputs,slot;
    uint64_t started_ns,finished_ns;
} lie_cuda_qwen_warm_status;
/* Original MultiDecoder.warm over THIS collective's actual shared State,
 * buffers and one queue. Exclusive startup, no active/remembered request.
 * Temporarily selects absent/greedy profiles, zeros N physical prompt IDs,
 * N=min(prefill_rows+18+1,capacity-depth-2), requested count2/draft1, original
 * prefills/kept cut/initial MTP and at most one live decode round, then original
 * drop_kept/shrink/free. MTP is warmed even when future requests are AR.
 * A clipped count or EOS can skip that live round, as in the original.
 * Already admitted main and, when applicable, MTP producers are required,
 * with the same original per-Stream profiles across the producer family.
 * Prior profiles restore at retirement; neither model nor shared buffers are
 * recreated. Caller supplies monotonic timestamps and drives step/fd/wake.
 * No worker, queue, event, CPU neural forward or implicit blocking progress.
 * All API mutation except warm_step/cancel/checked close is excluded while
 * warm is active. Failure retains owned prompt/Stream until checked close. */
lie_status lie_cuda_qwen_warm_begin(lie_cuda_qwen_collective *,const lie_cuda_qwen_warm_options *,uint64_t now_ns,lie_error *);
lie_status lie_cuda_qwen_warm_step(lie_cuda_qwen_collective *,uint64_t now_ns,uint32_t *done,lie_error *);
lie_status lie_cuda_qwen_warm_snapshot(lie_cuda_qwen_collective *,lie_cuda_qwen_warm_status *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
