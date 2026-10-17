/* SPDX-License-Identifier: MIT */
#include "lie/model_open.h"
#include <assert.h>

typedef struct { int next, fail; lie_status failure; } fixture;
static lie_status stage(void *raw,lie_model_open_stage current) {
    fixture *f=raw;
    assert((int)current==f->next++);
    return (int)current==f->fail?f->failure:LIE_OK;
}
int main(void) {
    lie_model_open_stage failed=LIE_MODEL_OPEN_METADATA;
    assert(lie_model_open_run(0,0,&failed)==LIE_INVALID);
    assert(failed==LIE_MODEL_OPEN_STAGE_COUNT);
    for(int fail=0;fail<LIE_MODEL_OPEN_STAGE_COUNT;++fail) {
        fixture f={.next=0,.fail=fail,.failure=LIE_BACKEND_FAILED};
        assert(lie_model_open_run(stage,&f,&failed)==LIE_BACKEND_FAILED);
        assert((int)failed==fail&&f.next==fail+1);
    }
    fixture invalid={.next=0,.fail=LIE_MODEL_OPEN_CATALOG,.failure=LIE_INVALID};
    assert(lie_model_open_run(stage,&invalid,&failed)==LIE_INVALID);
    assert(failed==LIE_MODEL_OPEN_CATALOG&&invalid.next==LIE_MODEL_OPEN_CATALOG+1);
    fixture all={.next=0,.fail=-1,.failure=LIE_OK};
    assert(lie_model_open_run(stage,&all,&failed)==LIE_OK);
    assert(failed==LIE_MODEL_OPEN_STAGE_COUNT);
    assert(all.next==LIE_MODEL_OPEN_STAGE_COUNT);
    return 0;
}
