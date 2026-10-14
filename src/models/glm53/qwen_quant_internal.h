/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_QWEN_QUANT_INTERNAL_H
#define LIE_GLM53_QWEN_QUANT_INTERNAL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Private launch-only numerical ABI. The LIE caller owns the stream, all
 * buffers and completion. No upstream tensor/context/pool crosses this ABI. */
int lie_glm53_qwen_pack_launch(void *stream, const float *x, void *packed,
                             uint32_t columns);
int lie_glm53_qwen_project_launch(void *stream, const void *weights,
    const void *packed, const int32_t *zero_id, float *out, uint32_t type,
    uint32_t columns, uint32_t rows, uint32_t rows_per_wave);
/* Explicit original-Q8 decode load pipeline. Same Q8_1 prepared input;
 * K=2048/4096/8192/16384, 1..154880 output rows. No prefill dispatch. */
int lie_glm53_qwen_q8_pipeline_launch(void *stream,const void *weights,
    const void *packed,float *out,uint32_t columns,uint32_t rows);
/* Actual Flash decode only: shared IQ2 gate/up or distinct Q2 down inputs.
 * Eight sanitized device IDs; same original vector bodies and Q8_1 packing. */
int lie_glm53_qwen_pack_decode_down_launch(void *stream,const float *x,void *packed);
int lie_glm53_qwen_decode_experts_launch(void *stream,const void *weights,
    const void *packed,const int32_t *safe_ids,float *out,int down);
/* Actual DSA decode:64 distinct Q8 head matrices and input rows. The identity
 * IDs describe weight channels; they are not routed experts or request rows. */
int lie_glm53_qwen_pack_decode_heads_launch(void *stream,const float *x,
    void *packed,uint32_t columns);
int lie_glm53_qwen_decode_heads_launch(void *stream,const void *weights,
    const void *packed,const int32_t *head_ids,float *out,uint32_t columns,
    uint32_t rows);
#ifdef __cplusplus
}
#endif
#endif
