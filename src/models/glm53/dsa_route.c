/* SPDX-License-Identifier: MIT */
#include "dsa_route.h"
#include "mha_internal.h"
#include "latent_prefill_internal.h"

lie_glm53_dsa_route lie_glm53_dsa_route_make(lie_glm53_dsa_request request) {
    lie_glm53_dsa_route route={0};
    route.project_index=(uint64_t)request.position+request.tokens>2048;
    route.decode_index=request.decode && request.optimized_decode;
    route.decode_heads=route.decode_index;
    if(request.decode) {
        route.attention=request.split_decode?GLM53_DSA_SPLIT_DECODE:
            GLM53_DSA_REGULAR;
        return route;
    }
    if(lie_glm53_mha_eligible(request.position,request.tokens)) {
        route.attention=GLM53_DSA_DENSE_MHA;
        return route;
    }
    route.diagnostic_sparse=lie_glm53_latent_prefill_eligible(
        request.position,request.tokens);
    if(request.capture_state_history && request.tokens>=2 &&
       route.project_index)
        route.attention=GLM53_DSA_VERIFY;
    else if(route.diagnostic_sparse)
        route.attention=GLM53_DSA_SPARSE;
    else
        route.attention=GLM53_DSA_REGULAR;
    return route;
}
