/* SPDX-License-Identifier: MIT */
#include "lie/qwen_mtp_length.h"
#include <assert.h>
#include <string.h>

int main(void) {
    lie_qwen_mtp_length a, b;
    lie_qwen_mtp_length_init(&a,7,1);
    assert(a.retry_period==16);
    assert(!lie_qwen_mtp_length_set_retry_period(NULL,0));
    assert(!lie_qwen_mtp_length_set_retry_period(&a,0));
    a.policy=LIE_QWEN_MTP_POLICY_CACHED_VECTOR;
    b=a;
    assert(!lie_qwen_mtp_length_set_retry_period(&b,17));
    assert(memcmp(&a,&b,sizeof(a))==0);
    assert(lie_qwen_mtp_length_set_retry_period(&b,0));
    for(unsigned n=0;n<16;++n) {
        lie_qwen_mtp_length_observe(&a,0,1,2048);
        lie_qwen_mtp_length_observe(&b,0,1,2048);
    }
    assert(a.state.retry_tokens==16 && b.state.retry_tokens==0);
    assert(lie_qwen_mtp_length_choose(&a,7,2048)==0);
    assert(lie_qwen_mtp_length_choose(&b,7,2048)==1);
    lie_qwen_mtp_length_state x=a.state;
    x.retry_tokens=0;
    assert(memcmp(&x,&b.state,sizeof(x))==0);
    assert(lie_qwen_mtp_length_restore(&b,&a.state));
    assert(b.state.retry_tokens==0);
    assert(lie_qwen_mtp_length_set_retry_period(&b,4));
    lie_qwen_mtp_length_observe(&b,0,1,2048);
    assert(b.state.retry_tokens==4);
    for(unsigned n=0;n<4;++n) {
        assert(lie_qwen_mtp_length_choose(&b,7,2048)==0);
        lie_qwen_mtp_length_observe_ar_token(&b);
    }
    assert(lie_qwen_mtp_length_choose(&b,7,2048)==1);
    lie_qwen_mtp_length_reset(&b);
    assert(b.retry_period==4 && b.state.retry_tokens==0);
    lie_qwen_mtp_length_set_exact_serial(&b,true);
    assert(!lie_qwen_mtp_length_set_retry_period(&b,0));
    lie_qwen_mtp_length_observe(&b,0,1,2048);
    assert(b.state.retry_tokens==128);
    lie_qwen_mtp_length_init(&b,7,2);
    b.policy=LIE_QWEN_MTP_POLICY_CACHED_VECTOR;
    assert(!lie_qwen_mtp_length_set_retry_period(&b,0));
    lie_qwen_mtp_length_init(&b,7,1);
    b.policy=LIE_QWEN_MTP_POLICY_CACHED_VECTOR;
    lie_qwen_mtp_length_set_ds4_cycle(&b,true);
    assert(!lie_qwen_mtp_length_set_retry_period(&b,0));
    return 0;
}
