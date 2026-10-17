/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_DSA_ROUTE_H
#define LIE_GLM53_DSA_ROUTE_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GLM53_DSA_REGULAR,
    GLM53_DSA_DENSE_MHA,
    GLM53_DSA_VERIFY,
    GLM53_DSA_SPARSE,
    GLM53_DSA_SPLIT_DECODE
} lie_glm53_dsa_attention_route;
typedef struct {
    uint32_t position, tokens;
    bool decode, optimized_decode, split_decode, capture_state_history;
} lie_glm53_dsa_request;
typedef struct {
    lie_glm53_dsa_attention_route attention;
    bool project_index, decode_index, decode_heads, diagnostic_sparse;
} lie_glm53_dsa_route;

/* Pure C17 dispatch. The session retains numerical calls, buffer lifetimes,
 * history publication and the existing first-error order. */
lie_glm53_dsa_route lie_glm53_dsa_route_make(lie_glm53_dsa_request request);
#ifdef __cplusplus
}
#endif
#endif
