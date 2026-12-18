/* SPDX-License-Identifier: MIT */
/* Private prefill probes only. Preserve both the route and the return
 * value. Count successful host submissions separately from device timings. */
#include "lie/hip_qwen_attention.h"
#include <stdio.h>

#define PARAMETERS const lie_qwen_attention_plan *plan, const float *query, \
    const void *keys, const void *values, const uint32_t *mask, uint32_t words, \
    float *output, const uint32_t *position, void *stream
#define ARGUMENTS plan, query, keys, values, mask, words, output, position, stream

static bool record(const lie_qwen_attention_plan *plan, bool submitted, const char *path) {
    const bool target = plan && !plan->sparse && plan->heads_per_block == 4 &&
                        plan->launch.x == 6 && plan->launch.y == 2048;
    if (getenv("G01_CAPTURE_HC")) fprintf(stderr, "G01_KEY %s %d %d\n", path, target, submitted);
    return submitted;
}

extern bool __real_lie_hip_qwen_attention_head_quad_scatter_ar(PARAMETERS);
extern bool __real_lie_hip_qwen_attention_head_quad_scatter_prefetch(PARAMETERS);

bool __wrap_lie_hip_qwen_attention_head_quad_scatter_ar(PARAMETERS) {
    return record(plan, __real_lie_hip_qwen_attention_head_quad_scatter_ar(ARGUMENTS), "ordinary");
}

bool __wrap_lie_hip_qwen_attention_head_quad_scatter_prefetch(PARAMETERS) {
    return record(plan, __real_lie_hip_qwen_attention_head_quad_scatter_prefetch(ARGUMENTS), "prefetch");
}

#include "lie/hip_qwen_recurrent.h"
#define GDN_SPY(fn) \
extern bool __real_##fn(const lie_qwen_gdn_bindings *, bool, void *); \
bool __wrap_##fn(const lie_qwen_gdn_bindings *b, bool split, void *s) { \
    bool ok=__real_##fn(b,split,s); \
    if (active) fprintf(stderr,"G01_PANEL " #fn " %d %d\n",split,ok); \
    return ok; \
}
GDN_SPY(lie_hip_qwen_gdn_prefill_boundary_panel16)
GDN_SPY(lie_hip_qwen_gdn_prefill_panel16)
struct ihipStream_t;
#define MTP_ARGS const float *base,const float *alt,const int32_t *row,float *out,uint32_t n,uint32_t width,struct ihipStream_t *s
extern void __real__ZN4gufo6models17qwen38_flash_next4rocm9MtpHiddenEPKfS4_PKiPfjjP12ihipStream_t(MTP_ARGS);
void __wrap__ZN4gufo6models17qwen38_flash_next4rocm9MtpHiddenEPKfS4_PKiPfjjP12ihipStream_t(MTP_ARGS) {
    if(getenv("G01_CAPTURE_HC")) fprintf(stderr,"G01_DRAFT %d %u %u\n",!!active,n,width);
    __real__ZN4gufo6models17qwen38_flash_next4rocm9MtpHiddenEPKfS4_PKiPfjjP12ihipStream_t(base,alt,row,out,n,width,s);
}
