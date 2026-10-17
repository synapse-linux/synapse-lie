/* SPDX-License-Identifier: MIT */
#include "ffn_route.h"

lie_glm53_ffn_mode lie_glm53_ffn_route_make(lie_glm53_ffn_request request) {
    if(request.layer<3)return GLM53_FFN_DENSE;
    if(request.batch)return GLM53_FFN_ROUTED_BATCH;
    if(request.decode && request.fused_decode)
        return GLM53_FFN_ROUTED_FUSED_DECODE;
    return GLM53_FFN_ROUTED_SCALAR;
}
