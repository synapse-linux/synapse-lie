/* SPDX-License-Identifier: MIT */
/* Existing HOST-only collective controls leave CUDA grammar UNSELECTED.
 * Every nonnull mask endpoint refuses; no successful numerical, lifecycle or
 * structured reply qualification is synthesized by these link endpoints.
 * Concrete mask/controller owners require separate grouped fault/lifetime
 * controls and installed original CUDA/TokenizerInfo acceptance. */
#include "lie/cuda_grammar_mask.h"
#include <stdio.h>
static lie_status unavailable(lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"Original CUDA grammar mask is unavailable in this HOST fixture");
    return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_grammar_mask_plan(const lie_cuda_grammar_mask_options *o,lie_cuda_grammar_mask_sizes *s,lie_error *e) {
    (void)o;(void)s;return unavailable(e);
}
lie_status lie_cuda_grammar_mask_create(lie_cuda_memory *m,lie_cuda_completion *c,const lie_cuda_grammar_mask_options *o,lie_cuda_grammar_mask **p,lie_error *e) {
    (void)m;(void)c;(void)o;(void)p;return unavailable(e);
}
lie_status lie_cuda_grammar_mask_begin(lie_cuda_grammar_mask *p,lie_cuda_span l,uint32_t columns,uint32_t offset,
    const lie_grammar_constraint_window *w,lie_cuda_span g,lie_error *e) {
    (void)p;(void)l;(void)columns;(void)offset;(void)w;(void)g;return unavailable(e);
}
lie_status lie_cuda_grammar_mask_observe(lie_cuda_grammar_mask *p,uint32_t *ready,lie_error *e) {(void)p;(void)ready;return unavailable(e);}
lie_status lie_cuda_grammar_mask_take(lie_cuda_grammar_mask *p,lie_error *e) {(void)p;return unavailable(e);}
lie_status lie_cuda_grammar_mask_snapshot(lie_cuda_grammar_mask *p,lie_cuda_grammar_mask_status *s,lie_error *e) {(void)p;(void)s;return unavailable(e);}
lie_status lie_cuda_grammar_mask_abort(lie_cuda_grammar_mask *p,lie_error *e) {(void)p;return unavailable(e);}
lie_status lie_cuda_grammar_mask_close(lie_cuda_grammar_mask **p,lie_error *e) {return p && !*p?LIE_OK:unavailable(e);}
