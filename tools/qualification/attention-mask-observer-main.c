/* SPDX-License-Identifier: MIT */
/* Private captured-client extension; normal bench/server objects are untouched. */
#include "attention-mask-observer.h"
#include <stdlib.h>

int lie_diag_prefill_run(int argc,char **argv,int (*client_main)(int,char **)) {
    const char *phase=getenv("LIE_DIAG_PREFILL_BOUNDARIES");
    const char *directory=getenv("LIE_DIAG_ATTN_MASK_DIRECTORY");
    if(!client_main||(phase&&*phase))return 1;
    if(!directory||!*directory)return client_main(argc,argv);
    if(!lie_attn_mask_start(directory,lie_attn_mask_production_config()))return 1;
    const int actual=client_main(argc,argv);
    if(!actual&&!lie_attn_mask_error()&&!lie_attn_mask_capture_modules(directory))
        lie_attn_mask_fail(LIE_ATTN_MASK_MODULE);
    return lie_attn_mask_finish(actual);
}
