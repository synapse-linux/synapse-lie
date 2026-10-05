/* SPDX-License-Identifier: MIT */
/* Current reserved-cache observer derived from tests/cuda_qsa_pool_model_capture.c
 * source SHA256 190fd29101f2a701f7d6d273d3a000eee3dfd09057f3ed4e20e485820d492a27.
 * Frozen predecessor diagnostics remain unchanged. */
/* Read-only actual-model dispatch/numerical witness; diagnostic waits only. */
#include "cuda_qwen_path_output_capture.c"
#include "lie/cuda_qsa_score.h"
static unsigned prompt_pool_calls,prompt_rows_calls,qsa_prompt_calls,qsa_decode_calls,prompt_attention_calls,decode_attention_calls,trace_calls;
static FILE *trace_file;
static void prompt_trace(unsigned stage,unsigned ordinal,lie_cuda_span position,unsigned rows,unsigned context,void *stream) {
    unsigned piece=ordinal/(stage==1?12u:96u),layer=3u+4u*(stage==1?ordinal%12u:(ordinal/8u)%12u);
    unsigned expected=piece*2048u+(stage==1?0u:(ordinal%8u)*256u),p=0;
    check(piece<64 && rows==(stage==1?2048u:256u) && context==expected+rows && position.data && position.bytes>=4);
    check(cudaMemcpyAsync(&p,position.data,4,cudaMemcpyDeviceToHost,(cudaStream_t)stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)stream)==cudaSuccess && p==expected);
    if(!trace_file) {
        const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");check(root!=NULL);
        char path[1024];int n=snprintf(path,sizeof(path),"%s/prefill-dispatch.json",root);check(n>0 && (size_t)n<sizeof(path));
        trace_file=fopen(path,"wx");check(trace_file && fputc('[',trace_file)!=EOF);
    }
    check(fprintf(trace_file,"%s[%u,%u,%u,%u,%u,%u]",trace_calls?",":"",stage,piece,layer,p,rows,context)>0);++trace_calls;
}
lie_status __real_lie_cuda_qsa_pool_guarded_enqueue(const lie_cuda_qsa_score_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_pool_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span guard,lie_error *e) {
    check(prompt_pool_calls<768 && !qsa_decode_calls && !a->queries.data && !a->scores.data && !a->row_status.data);
    prompt_trace(1,prompt_pool_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_qsa_pool_guarded_enqueue(a,guard,e);
}
lie_status __real_lie_cuda_qsa_rows_guarded_enqueue(const lie_cuda_qsa_score_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_rows_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span guard,lie_error *e) {
    check(prompt_rows_calls<6144 && prompt_rows_calls==qsa_prompt_calls && !qsa_decode_calls);
    prompt_trace(2,prompt_rows_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_qsa_rows_guarded_enqueue(a,guard,e);
}
lie_status __real_lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *,lie_cuda_span,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span global,lie_cuda_span rows,lie_error *e) {
    int decode=a->rows==1;unsigned ordinal=qsa_decode_calls;
    if(decode) {
        check(ordinal<255u*12u && a->context==131073u+ordinal/12u && a->capacity==262151 && a->budget==2048 && a->ratio==4);
    } else {
        check(qsa_prompt_calls<6144 && prompt_rows_calls==qsa_prompt_calls+1 && !qsa_decode_calls);
        prompt_trace(3,qsa_prompt_calls,a->position,a->rows,a->context,a->stream);
    }
    lie_status r=__real_lie_cuda_qsa_select_guarded_enqueue(a,global,rows,e);if(r!=LIE_OK)return r;
    if(decode) {
        unsigned round=ordinal/12u,layer=3u+4u*(ordinal%12u);
        if(round==0 || round==254) {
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
lie_status __real_lie_cuda_attention_enqueue(const lie_cuda_attention_args *,lie_error *);
lie_status __wrap_lie_cuda_attention_enqueue(const lie_cuda_attention_args *a,lie_error *e) {
    if(a->rows>1) {
        check(prompt_attention_calls<6144 && qsa_prompt_calls==prompt_attention_calls+1 && !qsa_decode_calls);
        prompt_trace(4,prompt_attention_calls++,a->position,a->rows,a->context,a->stream);
    } else { check(decode_attention_calls<3060 && qsa_decode_calls==decode_attention_calls+1);++decode_attention_calls; }
    return __real_lie_cuda_attention_enqueue(a,e);
}
__attribute__((destructor)) static void finish_qsa_pool(void) {
    const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");if(!root)return;
    check(prompt_pool_calls==768 && prompt_rows_calls==6144 && qsa_prompt_calls==6144 && qsa_decode_calls==3060 && prompt_attention_calls==6144 && decode_attention_calls==3060 && trace_calls==19200);
    check(trace_file && fputs("]\n",trace_file)!=EOF && !fclose(trace_file));trace_file=NULL;
    char path[1024];int n=snprintf(path,sizeof(path),"%s/qsa-dispatch.json",root);check(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"wx");check(f!=NULL);
    check(fprintf(f,"{\"prefill_calls\":%u,\"decode_calls\":%u,\"decode_tile_blocks\":8192,\"decode_warps\":16,\"captured_rounds\":[0,254],\"captured_fields\":96,\"prefill_pool_calls\":%u,\"prefill_rows_calls\":%u,\"prefill_attention_calls\":%u,\"prefill_trace_records\":%u,\"prefill_pool_policy\":\"once-per-piece\",\"prefill_context_policy\":\"window-end\"}\n",qsa_prompt_calls,qsa_decode_calls,prompt_pool_calls,prompt_rows_calls,prompt_attention_calls,trace_calls)>0);
    check(!fclose(f));
}
