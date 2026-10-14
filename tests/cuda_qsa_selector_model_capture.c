/* SPDX-License-Identifier: MIT */
/* Read-only actual-model diagnostic, never linked into the production target. */
#include "cuda_output_slices_capture.c"
#include "lie/cuda_qsa.h"
static unsigned qsa_prompt_calls,qsa_decode_calls;
lie_status __real_lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *,lie_cuda_span,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span global,lie_cuda_span rows,lie_error *e) {
    int decode=a->rows==1;unsigned ordinal=qsa_decode_calls;
    if(decode) {
        check(ordinal<255u*12u && a->context==131073u+ordinal/12u && a->capacity==262144 && a->budget==2048 && a->ratio==4);
    } else {
        check(a->rows==256 && a->context<=131072 && a->context%2048==0 && qsa_prompt_calls<6144 && !qsa_decode_calls);
    }
    lie_status r=__real_lie_cuda_qsa_select_guarded_enqueue(a,global,rows,e);if(r!=LIE_OK)return r;
    if(decode) {
        unsigned round=ordinal/12u,layer=3u+4u*(ordinal%12u);
        if(round==0 || round==254) {
            /* Only the consumed prefix: no uninitialized score/ID padding. */
            char name[128];unsigned count=a->budget+a->context%a->ratio;
            const char *fields[]={"scores","ids","count","sparse"};
            lie_cuda_span spans[]={a->scores,a->ids,a->counts,a->sparse};
            size_t bytes[]={((size_t)a->context/a->ratio)*4u,(size_t)count*4u,4,4};
            for(unsigned i=0;i<4;++i) {
                check(bytes[i]<=spans[i].bytes);
                int n=snprintf(name,sizeof(name),"qsa-%03u-layer-%02u-%s",round,layer,fields[i]);
                check(n>0 && (size_t)n<sizeof(name));snapshot(name,spans[i].data,bytes[i],a->stream);
            }
        }
        ++qsa_decode_calls;
    } else ++qsa_prompt_calls;
    return r;
}
__attribute__((destructor)) static void finish_qsa_selector(void) {
    const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");if(!root)return;
    check(qsa_prompt_calls==6144 && qsa_decode_calls==3060);
    char path[1024];int n=snprintf(path,sizeof(path),"%s/qsa-dispatch.json",root);check(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"wx");check(f!=NULL);
    check(fprintf(f,"{\"prefill_calls\":%u,\"decode_calls\":%u,\"decode_tile_blocks\":8192,\"decode_warps\":16,\"captured_rounds\":[0,254],\"captured_fields\":96,\"prefill_context_policy\":\"whole-piece-end\"}\n",qsa_prompt_calls,qsa_decode_calls)>0);
    check(!fclose(f));
}
