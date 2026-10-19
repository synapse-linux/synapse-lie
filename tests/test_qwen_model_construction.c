/* SPDX-License-Identifier: MIT */
#include "lie/qwen_model_construction.h"
#include <assert.h>
#include <stddef.h>
typedef struct {int next,stop,calls;} witness;
static lie_status step(void *raw,lie_qwen_build_stage stage) {
    witness *w=raw;
    assert((int)stage==w->next++);
    ++w->calls;
    return (int)stage==w->stop?LIE_BACKEND_FAILED:LIE_OK;
}
int main(void) {
    lie_qwen_build_stage failed=LIE_QWEN_BUILD_OPTIONS;
    assert(lie_qwen_model_construct(NULL,NULL,&failed)==LIE_INVALID);
    assert(failed==LIE_QWEN_BUILD_STAGE_COUNT);
    for(int stop=0;stop<=LIE_QWEN_BUILD_STAGE_COUNT;++stop) {
        witness w={.stop=stop};
        lie_status result=lie_qwen_model_construct(step,&w,&failed);
        assert(result==(stop==LIE_QWEN_BUILD_STAGE_COUNT?LIE_OK:LIE_BACKEND_FAILED));
        assert((int)failed==stop);
        assert(w.calls==(stop==LIE_QWEN_BUILD_STAGE_COUNT?stop:stop+1));
    }
    return 0;
}
