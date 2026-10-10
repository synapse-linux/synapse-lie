/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_PROMPT_WARM_H
#define LIE_CUDA_QWEN_SERIAL_PROMPT_WARM_H
#include "lie/cuda_qwen_serial_sample.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_prompt_warm lie_cuda_qwen_serial_prompt_warm;
typedef enum {
    LIE_QPW_GRAPH_BEGIN,LIE_QPW_GRAPH,LIE_QPW_SAMPLE_BEGIN,LIE_QPW_PREFILL_BEGIN,
    LIE_QPW_PREFILL,LIE_QPW_FIRST_BEGIN,LIE_QPW_FIRST,LIE_QPW_DROP_PREFILL,
    LIE_QPW_DROP_SAMPLE,LIE_QPW_RESET,LIE_QPW_DONE,LIE_QPW_FAILED
} lie_cuda_qwen_serial_prompt_warm_phase;
typedef struct {
    lie_cuda_qwen_serial_prompt_warm_phase phase;
    uint32_t rows,keep_at,use_mtp,poll_required,io_pending,completion_pending;
    uint32_t reset_queued,closing;
    int32_t first;
    uint64_t graph_captures,prefill_chunks,metadata_bytes;
} lie_cuda_qwen_serial_prompt_warm_status;
/* Original constructor order: optional Graphs.warm(depth+1), then warm(e):
 * zeros[min(prefill_rows+18+1,capacity)], keep_at=max(1,rows-1), prefill/MTP,
 * absent/greedy first sample, kept release, then reset. Owns temporary concrete
 * prefill/sampler handles; no request grammar/logprobs/cache/decode/profile.
 * No added thread/queue/event or CPU neural forward. Partial failures retain
 * this closable owner and every admitted family reservation. */
lie_status lie_cuda_qwen_serial_prompt_warm_create(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_prompt_warm **,lie_error *);
lie_status lie_cuda_qwen_serial_prompt_warm_step(lie_cuda_qwen_serial_prompt_warm *,lie_error *);
lie_status lie_cuda_qwen_serial_prompt_warm_snapshot(lie_cuda_qwen_serial_prompt_warm *,lie_cuda_qwen_serial_prompt_warm_status *,lie_error *);
int lie_cuda_qwen_serial_prompt_warm_fd(const lie_cuda_qwen_serial_prompt_warm *,uint32_t io,uint32_t kind);
lie_status lie_cuda_qwen_serial_prompt_warm_abort(lie_cuda_qwen_serial_prompt_warm *,lie_error *);
lie_status lie_cuda_qwen_serial_prompt_warm_close(lie_cuda_qwen_serial_prompt_warm **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
