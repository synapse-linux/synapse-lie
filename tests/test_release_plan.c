/* SPDX-License-Identifier: MIT */
#include "lie/release_plan.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
typedef struct {lie_release_plan plan;unsigned calls[3];int fail_step;bool reenter;} fixture;
static lie_status step(fixture *f,unsigned i,lie_error *e) {
    ++f->calls[i];
    if(f->reenter) {lie_error nested={{0}};assert(lie_release_plan_run(&f->plan,&nested)==LIE_INVALID);}
    if(f->fail_step==(int)i) {snprintf(e->message,sizeof(e->message),"fault-%u",i);return LIE_BACKEND_FAILED;}
    return LIE_OK;
}
static lie_status a(void *p,lie_error *e){return step(p,0,e);}
static lie_status b(void *p,lie_error *e){return step(p,1,e);}
static lie_status c(void *p,lie_error *e){return step(p,2,e);}
static void *wrong(void *p) {
    fixture *f=p;lie_error e={{0}};
    assert(lie_release_plan_run(&f->plan,&e)==LIE_WRONG_OWNER);
    assert(!f->plan.closing&&!f->calls[0]);return NULL;
}
int main(void) {
    const lie_release_step steps[]={a,b,c};lie_error e={{0}};
    lie_release_plan bad={0};const lie_release_step invalid[]={NULL};
    assert(lie_release_plan_init(&bad,invalid,1,NULL,&e)==LIE_INVALID&&!bad.initialized);
    assert(lie_release_plan_run(&bad,&e)==LIE_INVALID);
    assert(lie_release_plan_init(&bad,NULL,0,NULL,&e)==LIE_OK);
    assert(lie_release_plan_run(&bad,&e)==LIE_OK&&bad.complete);
    for(int fail=0;fail<3;++fail) {
        fixture f={.fail_step=fail,.reenter=true};
        assert(lie_release_plan_init(&f.plan,steps,3,&f,&e)==LIE_OK);
        assert(lie_release_plan_init(&f.plan,steps,3,&f,&e)==LIE_INVALID);
        pthread_t t;assert(!pthread_create(&t,NULL,wrong,&f));assert(!pthread_join(t,NULL));
        assert(lie_release_plan_run(&f.plan,&e)==LIE_BACKEND_FAILED);
        assert(f.plan.next==(size_t)fail&&f.plan.closing&&f.plan.failed&&!f.plan.busy);
        const lie_error first=f.plan.first_error;
        assert(lie_release_plan_run(&f.plan,&e)==LIE_BACKEND_FAILED);
        assert(!strcmp(first.message,f.plan.first_error.message));
        f.fail_step=-1;
        assert(lie_release_plan_run(&f.plan,&e)==LIE_OK&&f.plan.complete);
        for(unsigned i=0;i<3;++i)assert(f.calls[i]==(i==(unsigned)fail?3u:1u));
        assert(f.plan.failed&&f.plan.first_status==LIE_BACKEND_FAILED);
        assert(!strcmp(first.message,f.plan.first_error.message));
        assert(lie_release_plan_run(&f.plan,&e)==LIE_OK);
        for(unsigned i=0;i<3;++i)assert(f.calls[i]==(i==(unsigned)fail?3u:1u));
    }
    puts("CPU C17 release plan: ordered faults/retry/owner/reentry pass; no GPU");
}
