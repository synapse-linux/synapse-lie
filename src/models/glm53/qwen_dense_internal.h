/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_QWEN_DENSE_INTERNAL_H
#define LIE_GLM53_QWEN_DENSE_INTERNAL_H
#include "lie/executor.h"
#ifndef LIE_GLM53_Q8_DENSE_I8_BK4
#define LIE_GLM53_Q8_DENSE_I8_BK4 0
#endif
#ifdef __cplusplus
extern "C" {
#endif
enum { LIE_GLM53_DENSE_I8, LIE_GLM53_DENSE_F16, LIE_GLM53_DENSE_I8_BK4 };
typedef struct lie_glm53_dense_plan {
    uint32_t columns,rows,tokens,mode;
    size_t input_bytes,output_bytes,weight_bytes,scratch_bytes;
} lie_glm53_dense_plan;
typedef struct lie_glm53_q8_recon_plan {
    uint32_t columns,rows,tokens,input_pitch;
    size_t input_bytes,output_bytes,weight_bytes;
    size_t weights_offset,input_offset,output_offset,workspace_bytes;
} lie_glm53_q8_recon_plan;
lie_status lie_glm53_q8_recon_plan_make(uint32_t columns,uint32_t rows,
    uint32_t tokens,lie_glm53_q8_recon_plan *,lie_error *);
/* Original Q8_0 rows, no new stored format. Qwen's wide-matrix policy uses
 * F16 staging for M>=2048/K<=2560; other shapes use its tiled I8 encoding.
 * C17 owns bounds and scratch. No device query, allocation or pointer cache. */
lie_status lie_glm53_dense_plan_make(uint32_t columns,uint32_t rows,
    uint32_t tokens,lie_glm53_dense_plan *,lie_error *);
int lie_glm53_qwen_dense_launch(void *stream,const lie_glm53_dense_plan *,
    const float *input,void *scratch,const void *const *weights,
    float *const *outputs,uint32_t count);
int lie_glm53_qwen_dense_kda_half(void *stream,const lie_glm53_dense_plan *,
    const float *input,void *scratch,const void *const *weights,
    void *const *outputs,uint32_t count);
int lie_glm53_qwen_dense_project_prepared(void *stream,
    const lie_glm53_dense_plan *,const void *packed,const void *weights,float *out);
int lie_glm53_q8_recon_hgemm_launch(void *stream,void *blas_handle,
    const lie_glm53_q8_recon_plan *,const float *input,
    const void *weights,float *out,void *workspace);
#ifdef __cplusplus
}
#endif
#endif
