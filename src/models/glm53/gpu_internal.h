/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_GPU_INTERNAL_H
#define LIE_GLM53_GPU_INTERNAL_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private numerical shim, not an executor/provider or a GPU admission grant.
 * Single calling thread. Operations complete before success. A device failure
 * poisons the context; only close is subsequently permitted. No global stream,
 * CPU-forward fallback, registration of model files, or default device reset. */
typedef struct lie_glm53_gpu lie_glm53_gpu;
typedef struct lie_glm53_gpu_buffer lie_glm53_gpu_buffer;
lie_status lie_glm53_gpu_open(lie_glm53_gpu **, lie_error *);
lie_status lie_glm53_gpu_close(lie_glm53_gpu **, lie_error *);
lie_status lie_glm53_gpu_alloc(lie_glm53_gpu *, size_t, lie_glm53_gpu_buffer **, lie_error *);
lie_status lie_glm53_gpu_write(lie_glm53_gpu *, lie_glm53_gpu_buffer *, const void *, size_t, lie_error *);
lie_status lie_glm53_gpu_read(lie_glm53_gpu *, const lie_glm53_gpu_buffer *, void *, size_t, lie_error *);
/* All buffers belong to the context; close frees them. Kernels mutate only
 * OUT, CONV and STATE. Exact buffer extents and non-aliasing are checked before
 * launch. A call is one causal token, never a batch of consecutive tokens. */
enum { GLM_KDA_OUT, GLM_KDA_CONV, GLM_KDA_STATE,
       GLM_KDA_Q, GLM_KDA_K, GLM_KDA_V, GLM_KDA_GATE, GLM_KDA_BETA, GLM_KDA_OUT_GATE,
       GLM_KDA_Q_CONV, GLM_KDA_K_CONV, GLM_KDA_V_CONV, GLM_KDA_A_LOG,
       GLM_KDA_DT_BIAS, GLM_KDA_OUT_NORM, GLM_KDA_BUFFERS };
lie_status lie_glm53_gpu_kda(lie_glm53_gpu *, lie_glm53_gpu_buffer *const *, uint32_t heads, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
