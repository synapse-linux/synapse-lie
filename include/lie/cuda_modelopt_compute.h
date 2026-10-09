/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_COMPUTE_H
#define LIE_CUDA_MODELOPT_COMPUTE_H
#include "lie/cuda_modelopt_finish.h"
#include "lie/cuda_modelopt_embedding.h"
#include "lie/cuda_modelopt_text_load.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_COMPUTE_ABI 1u
/* Original forward.py::compute for one TP1 text segment. Token IDs and PLE
 * table rows are already staged on the same GPU queue. State/cache candidates
 * in each layer argument remain caller-owned; image features/MTP/TP2 and
 * mixed decode+prefill are separate paths. No HOST model arithmetic, blocking
 * wait or HTTP dependency. A successful return means only GPU submission. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows;
    const lie_qwen_modelopt_text_weights *catalogue;
    const lie_cuda_modelopt_text_weights *weights;
    lie_cuda_modelopt_embedding_args embedding;
    const lie_cuda_modelopt_layer_args *layer;
    uint32_t layer_count;
    lie_cuda_modelopt_finish_args finish;
} lie_cuda_modelopt_compute_args;
lie_status lie_cuda_modelopt_compute_validate(const lie_cuda_modelopt_compute_args *,lie_error *);
lie_status lie_cuda_modelopt_compute_enqueue(const lie_cuda_modelopt_compute_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
