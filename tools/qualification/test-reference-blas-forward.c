/* SPDX-License-Identifier: MIT */
/* CPU-only observation lifetime fixture; no BLAS/GPU/model invocation. */
#include "reference_blas_forward.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

static unsigned begins, finishes, cancels, forwards;
static bool begin_ok, finish_ok, reenter;
static int32_t result;
static lie_qual_reference_blas_forward *active;
bool lie_qual_hc_blas_begin(void) { ++begins; return begin_ok; }
bool lie_qual_hc_blas_finish(lie_qual_hc_blas_note *note) {
    ++finishes;
    if (!finish_ok) return false;
    *note = (lie_qual_hc_blas_note){.source=2,.m=320,.n=2048,.k=10240};
    return true;
}
void lie_qual_hc_blas_cancel(void) { ++cancels; }
static int32_t fake_forward(void *arg) {
    assert(arg == &result);
    ++forwards;
    if (reenter) {
        reenter = false;
        assert(lie_qual_reference_blas_forward_once(active, false, fake_forward, arg) == 1);
    }
    return result;
}
static void reset(lie_qual_reference_blas_forward *s) {
    memset(s,0,sizeof(*s)); active=s;
    begins=finishes=cancels=forwards=0;
    begin_ok=finish_ok=true;reenter=false;result=0;
}
int main(void) {
    lie_qual_reference_blas_forward s;
    reset(&s);
    assert(lie_qual_reference_blas_forward_once(&s,true,fake_forward,&result)==0);
    assert(s.complete&&!s.failed&&s.first_seen&&s.calls==1&&forwards==1&&begins==1&&finishes==1);
    assert(lie_qual_reference_blas_forward_once(&s,false,fake_forward,&result)==0);
    assert(s.calls==2&&forwards==2&&begins==1&&finishes==1);
    assert(lie_qual_reference_blas_forward_once(&s,true,fake_forward,&result)==1);
    assert(s.failed&&forwards==2);
    reset(&s);
    assert(lie_qual_reference_blas_forward_once(&s,true,fake_forward,&result)==0);
    reenter=true;
    assert(lie_qual_reference_blas_forward_once(&s,false,fake_forward,&result)==1);
    assert(s.failed&&forwards==2&&finishes==1);
    reset(&s);begin_ok=false;
    assert(lie_qual_reference_blas_forward_once(&s,true,fake_forward,&result)==1);
    assert(s.failed&&forwards==0&&begins==1&&finishes==0);
    reset(&s);finish_ok=false;
    assert(lie_qual_reference_blas_forward_once(&s,true,fake_forward,&result)==1);
    assert(s.failed&&s.first_forward_exit==0&&forwards==1&&cancels==1);
    reset(&s);result=-7;
    assert(lie_qual_reference_blas_forward_once(&s,true,fake_forward,&result)==-7);
    assert(s.failed&&s.first_forward_exit==-7&&forwards==1&&finishes==0&&cancels==1);
    reset(&s);
    assert(lie_qual_reference_blas_forward_once(&s,false,fake_forward,&result)==1);
    assert(s.failed&&forwards==0);
    reset(&s);s.calls=UINT32_MAX;
    assert(lie_qual_reference_blas_forward_once(&s,false,fake_forward,&result)==1&&s.failed&&forwards==0);
    reset(&s);reenter=true;
    assert(lie_qual_reference_blas_forward_once(&s,true,fake_forward,&result)==1);
    assert(s.failed&&forwards==1&&cancels==1&&!s.complete);
    reset(&s);
    assert(lie_qual_reference_blas_forward_once(&s,true,fake_forward,&result)==0);
    result=9;
    assert(lie_qual_reference_blas_forward_once(&s,false,fake_forward,&result)==9);
    assert(s.failed&&forwards==2);
    assert(lie_qual_reference_blas_forward_once(NULL,true,fake_forward,&result)==1);
    reset(&s);
    assert(lie_qual_reference_blas_forward_once(&s,true,NULL,&result)==1&&s.failed&&forwards==0);
    puts("reference BLAS forwarding CPU contracts passed; no GPU/model execution");
    return 0;
}
