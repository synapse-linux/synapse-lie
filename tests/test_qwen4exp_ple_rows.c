/* SPDX-License-Identifier: MIT */
/* Active-window physical PLE index planning; pure C, no model inference. */
#include "lie/cuda_qwen4exp_ple_rows.h"
#include <assert.h>
#include <string.h>

struct lie_qwen4exp_gguf { uint32_t marker; };
struct lie_cuda_qwen_state {
    lie_cuda_qwen_state_status status;
    lie_cuda_qwen_state_view view;
};
static lie_qwen4exp_gguf model;
static lie_cuda_qwen_state state;
const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    static const lie_qwen4exp_config c={.vocabulary=1000};return m?&c:NULL;
}

lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_status *out,lie_error *e) {
    (void)e;if(!s||!out)return LIE_INVALID;*out=s->status;return LIE_OK;
}
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_view *out,lie_error *e) {
    (void)e;if(!s||!out)return LIE_INVALID;*out=s->view;return LIE_OK;
}
lie_status lie_qwen4exp_ngram_options(const lie_qwen4exp_gguf *m,
    lie_qwen_ngram_options *out,lie_error *e) {
    (void)e;if(!m||!out)return LIE_INVALID;
    lie_qwen_ngram_options value;lie_qwen_ngram_options_init(&value);
    value.order=3;value.heads_per_order=2;value.eos_token=999;
    value.multipliers[0]=3;value.multipliers[1]=5;value.multipliers[2]=7;
    value.vocab[0]=101;value.vocab[1]=103;value.vocab[2]=107;value.vocab[3]=109;
    value.offsets[0]=0;value.offsets[1]=101;value.offsets[2]=204;value.offsets[3]=311;
    *out=value;return LIE_OK;
}

int main(void) {
    const int32_t history[]={1,2},tokens[]={3,4,5};
    state.status=(lie_cuda_qwen_state_status){.rows=3,.generation=41,
        .phase=LIE_QWEN_STATE_ACTIVE};
    state.view=(lie_cuda_qwen_state_view){.tokens=tokens,.history=history,
        .rows=3,.history_tokens=2};
    const uint32_t expected[]={3,104,208,315,3,104,217,324,27,128,218,325};
    uint32_t ids[12];memset(ids,0xA5,sizeof(ids));uint32_t count=0xFEEDu;
    lie_error error={0};
    assert(lie_cuda_qwen4exp_ple_rows_plan(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},ids,12,&count,&error)==LIE_OK);
    assert(count==12&&!memcmp(ids,expected,sizeof(expected)));

    const int32_t next[]={6,999,7};
    const int32_t raw_tail[]={5,4};
    lie_qwen_ngram_options profile;lie_qwen4exp_ngram_options(&model,&profile,&error);
    uint32_t forecast[12],reference[12];int32_t tail[2];
    assert(lie_qwen_ngram_plan(&profile,raw_tail,2,next,3,reference,12,tail,2));
    assert(lie_cuda_qwen4exp_ple_rows_forecast(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},next,3,forecast,12,&count,&error)==LIE_OK);
    assert(count==12&&!memcmp(forecast,reference,sizeof(reference)));
    assert(!memcmp(state.view.history,history,sizeof(history)));
    /* A one-token forecast uses the newest committed token as its second lag. */
    const int32_t one_non_eos[]={8},one_non_eos_tail[]={8,2};
    state.status.rows=1;state.view.rows=1;state.view.tokens=one_non_eos;
    assert(lie_qwen_ngram_plan(&profile,one_non_eos_tail,2,next,3,reference,12,tail,2));
    assert(lie_cuda_qwen4exp_ple_rows_forecast(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},next,3,forecast,12,&count,&error)==LIE_OK);
    assert(count==12&&!memcmp(forecast,reference,sizeof(reference)));

    /* EOS resets hashes while leaving the stored raw history unchanged. */
    const int32_t one[]={999},one_tail[]={999,2};
    state.view.tokens=one;
    assert(lie_qwen_ngram_plan(&profile,one_tail,2,next,3,reference,12,tail,2));
    assert(lie_cuda_qwen4exp_ple_rows_forecast(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},next,3,forecast,12,&count,&error)==LIE_OK);
    assert(!memcmp(forecast,reference,sizeof(reference)));
    assert(!memcmp(state.view.history,history,sizeof(history)));
    memset(forecast,0xA5,sizeof(forecast));count=0xFEEDu;
    const int32_t bad[]={1000};
    assert(lie_cuda_qwen4exp_ple_rows_forecast(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},bad,1,forecast,12,&count,&error)==LIE_INVALID);
    assert(count==0xFEEDu&&((unsigned char *)forecast)[0]==0xA5);
    assert(lie_cuda_qwen4exp_ple_rows_forecast(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,40},next,3,forecast,12,&count,&error)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_ple_rows_forecast(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},next,3,forecast,11,&count,&error)==LIE_BUFFER_SMALL);
    assert(count==0xFEEDu&&((unsigned char *)forecast)[0]==0xA5);
    assert(lie_cuda_qwen4exp_ple_rows_forecast(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},next,3,(uint32_t *)next,12,&count,&error)==LIE_INVALID);
    state.status.rows=3;state.view.rows=3;state.view.tokens=tokens;

    memset(ids,0xA5,sizeof(ids));count=0xFEEDu;
    assert(lie_cuda_qwen4exp_ple_rows_plan(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,40},ids,12,&count,&error)==LIE_INVALID);
    assert(count==0xFEEDu&&((unsigned char *)ids)[0]==0xA5);
    assert(lie_cuda_qwen4exp_ple_rows_plan(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},ids,11,&count,&error)==LIE_BUFFER_SMALL);
    assert(count==0xFEEDu&&((unsigned char *)ids)[0]==0xA5);
    assert(lie_cuda_qwen4exp_ple_rows_plan(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},ids,12,ids,&error)==LIE_INVALID);
    assert(((unsigned char *)ids)[0]==0xA5);
    state.view.history_tokens=1;
    assert(lie_cuda_qwen4exp_ple_rows_plan(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,41},ids,12,&count,&error)==LIE_INVALID);
    assert(count==0xFEEDu&&((unsigned char *)ids)[0]==0xA5);
    return 0;
}
