/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_SAMPLING_INTERNAL_H
#define LIE_CUDA_MODELOPT_SAMPLING_INTERNAL_H
#include "lie/draft.h"
#include <math.h>

static inline int lie_modelopt_sampling_valid(const lie_draft_sampling *s) {
    return s && s->present<=1 && (!s->present ||
        (isfinite(s->options.temperature) && isfinite(s->options.top_p) &&
         s->options.top_p>=0 && s->options.top_p<=1 &&
         isfinite(s->min_p) && s->min_p>=0));
}
static inline int lie_modelopt_sampling_equal(const lie_draft_sampling *a,
    const lie_draft_sampling *b) {
    if(a->present!=b->present)return 0;
    if(!a->present)return 1;
    return a->options.seed==b->options.seed &&
        a->options.temperature==b->options.temperature &&
        a->options.top_p==b->options.top_p &&
        a->options.top_k==b->options.top_k && a->min_p==b->min_p;
}
#endif
