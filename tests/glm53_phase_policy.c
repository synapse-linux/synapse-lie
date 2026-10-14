/* SPDX-License-Identifier: MIT */
#include "../src/models/glm53/phase_policy.h"
#include <stdio.h>
#ifndef LIE_GLM53_QWEN_PROJECTIONS
#define LIE_GLM53_QWEN_PROJECTIONS 0
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS_PREFILL
#define LIE_GLM53_QWEN_PROJECTIONS_PREFILL LIE_GLM53_QWEN_PROJECTIONS
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS_DECODE
#define LIE_GLM53_QWEN_PROJECTIONS_DECODE LIE_GLM53_QWEN_PROJECTIONS
#endif
#ifndef LIE_GLM53_GPU_SCOPES
#define LIE_GLM53_GPU_SCOPES 0
#endif
#ifndef LIE_GLM53_GPU_SCOPES_PREFILL
#define LIE_GLM53_GPU_SCOPES_PREFILL LIE_GLM53_GPU_SCOPES
#endif
#ifndef LIE_GLM53_GPU_SCOPES_DECODE
#define LIE_GLM53_GPU_SCOPES_DECODE LIE_GLM53_GPU_SCOPES
#endif

int main(void) {
    static const int cases[][4] = {
        {0, 0, 0, 0}, {1, 0, 0, 0},
        {0, 1, 0, 1}, {1, 1, 0, 0},
        {0, 0, 1, 0}, {1, 0, 1, 1},
        {0, 1, 1, 1}, {1, 1, 1, 1}
    };
    for (unsigned i=0; i<sizeof(cases)/sizeof(cases[0]); ++i) {
        int actual=lie_glm53_feature_for_phase(
            cases[i][0],cases[i][1],cases[i][2]);
        if(actual!=cases[i][3]) {
            fprintf(stderr,"phase policy case %u: got %d expected %d\n",
                i,actual,cases[i][3]);
            return 1;
        }
    }
    if(lie_glm53_feature_for_phase(0,
           LIE_GLM53_QWEN_PROJECTIONS_PREFILL,
           LIE_GLM53_QWEN_PROJECTIONS_DECODE)!=
           !!LIE_GLM53_QWEN_PROJECTIONS_PREFILL ||
       lie_glm53_feature_for_phase(1,
           LIE_GLM53_QWEN_PROJECTIONS_PREFILL,
           LIE_GLM53_QWEN_PROJECTIONS_DECODE)!=
           !!LIE_GLM53_QWEN_PROJECTIONS_DECODE) {
        fputs("configured phase selection does not match its CMake flags\n",stderr);
        return 1;
    }
    if(lie_glm53_feature_for_phase(0,LIE_GLM53_GPU_SCOPES_PREFILL,
           LIE_GLM53_GPU_SCOPES_DECODE)!=!!LIE_GLM53_GPU_SCOPES_PREFILL ||
       lie_glm53_feature_for_phase(1,LIE_GLM53_GPU_SCOPES_PREFILL,
           LIE_GLM53_GPU_SCOPES_DECODE)!=!!LIE_GLM53_GPU_SCOPES_DECODE) {
        fputs("configured GPU scope phase selection does not match its CMake flags\n",stderr);
        return 1;
    }
    puts("GLM phase policy: 8 cases and configured Qwen/GPU selectors passed");
    return 0;
}
