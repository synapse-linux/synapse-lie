/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_FFN_ROUTE_H
#define LIE_GLM53_FFN_ROUTE_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GLM53_FFN_DENSE,
    GLM53_FFN_ROUTED_SCALAR,
    GLM53_FFN_ROUTED_FUSED_DECODE,
    GLM53_FFN_ROUTED_BATCH
} lie_glm53_ffn_mode;
typedef struct {
    uint32_t layer;
    bool decode, batch, fused_decode;
} lie_glm53_ffn_request;

/* Pure C17 host route. The caller retains route-ticket, expert-ID/weight,
 * numerical, scratch and first-error ownership. */
lie_glm53_ffn_mode lie_glm53_ffn_route_make(lie_glm53_ffn_request request);
#ifdef __cplusplus
}
#endif
#endif
