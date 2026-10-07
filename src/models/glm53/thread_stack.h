/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_THREAD_STACK_H
#define LIE_GLM53_THREAD_STACK_H
#include <signal.h>
/* Caller-owned per-thread signal stack. Device/JIT libraries may replace it;
 * restore the caller's configuration after their last call, including failed
 * admission. Never free or unmap a library's replacement allocation. Same
 * owner thread and externally pinned lifetime as the executor sequence. */
typedef struct {stack_t caller; int saved;} lie_glm53_stack_guard;
static inline int lie_glm53_stack_save(lie_glm53_stack_guard *g) {
    g->saved=0;
    if(sigaltstack(NULL,&g->caller)!=0)return -1;
    if(g->caller.ss_flags&SS_ONSTACK)return -1;
    g->saved=1;return 0;
}
static inline int lie_glm53_stack_restore(lie_glm53_stack_guard *g) {
    if(!g->saved)return 0;
    stack_t live;
    if(sigaltstack(NULL,&live)!=0)return -1;
    if(live.ss_sp!=g->caller.ss_sp || live.ss_size!=g->caller.ss_size ||
       (live.ss_flags&SS_DISABLE)!=(g->caller.ss_flags&SS_DISABLE)) {
        if(sigaltstack(&g->caller,NULL)!=0)return -1;
    }
    g->saved=0;return 0;
}
#endif
