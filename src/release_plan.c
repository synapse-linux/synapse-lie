/* SPDX-License-Identifier: MIT */
#include "lie/release_plan.h"
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
lie_status lie_release_plan_init(lie_release_plan *p,const lie_release_step *steps,
    size_t count,void *context,lie_error *e) {
    if(!p||p->initialized||(count&&!steps))return fail(e,LIE_INVALID,"Invalid release plan binding");
    for(size_t i=0;i<count;++i)if(!steps[i])return fail(e,LIE_INVALID,"Missing release step");
    *p=(lie_release_plan){.creator=pthread_self(),.steps=steps,.context=context,
        .count=count,.initialized=true};
    return LIE_OK;
}
lie_status lie_release_plan_run(lie_release_plan *p,lie_error *e) {
    if(!p||!p->initialized)return fail(e,LIE_INVALID,"Missing release plan owner");
    if(!pthread_equal(p->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Release plan belongs to another owner");
    if(p->busy)return fail(e,LIE_INVALID,"Release callback reentry");
    if(p->complete)return LIE_OK;
    p->busy=true;p->closing=true;
    while(p->next<p->count) {
        lie_error detail={{0}};
        lie_status rc=p->steps[p->next](p->context,&detail);
        if(rc!=LIE_OK) {
            if(!detail.message[0])snprintf(detail.message,sizeof(detail.message),"Release step %zu failed",p->next);
            if(!p->failed){p->first_status=rc;p->first_error=detail;}
            p->failed=true;p->busy=false;
            if(e)*e=detail;
            return rc;
        }
        ++p->next;
    }
    p->complete=true;p->busy=false;return LIE_OK;
}
