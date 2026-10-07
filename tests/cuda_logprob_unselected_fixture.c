/* SPDX-License-Identifier: MIT */
/* Existing HOST-only collective controls do not select numerical logprobs.
 * These link endpoints REFUSE every nonnull GPU capture. They perform no
 * numerical work or synthetic successful collector/capture qualification.
 * The concrete owner needs separate grouped lifetime/SDK/GPU acceptance. */
#include "lie/cuda_logprob_capture.h"
#include <stdio.h>
static lie_status unavailable(lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"Original numerical logprob capture is unavailable in this HOST fixture");
    return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_logprob_capture_create(lie_cuda_memory *m,lie_cuda_completion *c,const lie_cuda_logprob_capture_options *o,
    const lie_cuda_logprob_lse_bundle *b,lie_cuda_logprob_capture **p,lie_error *e) {
    (void)m;(void)c;(void)o;(void)b;(void)p;return unavailable(e);
}
lie_status lie_cuda_logprob_capture_sizes_get(lie_cuda_logprob_capture *p,lie_cuda_logprob_capture_sizes *s,lie_error *e) {
    (void)p;(void)s;return unavailable(e);
}
lie_status lie_cuda_logprob_capture_binding(lie_cuda_logprob_capture *p,lie_cuda_memory *m,lie_cuda_completion *c,uint32_t V,
    uint32_t n,uint32_t source,lie_probabilities *collector,lie_error *e) {
    (void)p;(void)m;(void)c;(void)V;(void)n;(void)source;(void)collector;return unavailable(e);
}
lie_status lie_cuda_logprob_capture_begin(lie_cuda_logprob_capture *p,lie_cuda_span logits,uint32_t source,const int32_t *tokens,
    const uint64_t *positions,const int64_t *rows,uint32_t n,lie_cuda_span guard,lie_probabilities *collector,lie_error *e) {
    (void)p;(void)logits;(void)source;(void)tokens;(void)positions;(void)rows;(void)n;(void)guard;(void)collector;return unavailable(e);
}
lie_status lie_cuda_logprob_capture_observe(lie_cuda_logprob_capture *p,uint32_t *ready,lie_error *e) {(void)p;(void)ready;return unavailable(e);}
lie_status lie_cuda_logprob_capture_take(lie_cuda_logprob_capture *p,lie_error *e) {(void)p;return unavailable(e);}
lie_status lie_cuda_logprob_capture_snapshot(lie_cuda_logprob_capture *p,lie_cuda_logprob_capture_status *s,lie_error *e) {(void)p;(void)s;return unavailable(e);}
lie_status lie_cuda_logprob_capture_hold(lie_cuda_logprob_capture *p,lie_error *e) {(void)p;return unavailable(e);}
lie_status lie_cuda_logprob_capture_release(lie_cuda_logprob_capture *p,lie_error *e) {(void)p;return unavailable(e);}
lie_status lie_cuda_logprob_capture_abort(lie_cuda_logprob_capture *p,lie_error *e) {(void)p;return unavailable(e);}
lie_status lie_cuda_logprob_capture_close(lie_cuda_logprob_capture **p,lie_error *e) {
    return p && !*p?LIE_OK:unavailable(e);
}
