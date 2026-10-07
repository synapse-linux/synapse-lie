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
#ifdef __cplusplus
}
#endif
#endif
