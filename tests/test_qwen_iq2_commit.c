/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    lie_qwen_iq2_commit_request r = {
        {LIE_QWEN_ROUTED_IQ2_PAIR,16,128,512,640,2560,false},
        2048,512,10,true,true,true};
    assert(lie_qwen_iq2_commit_select(&r));
    assert(!lie_qwen_iq2_commit_select(NULL));
    lie_qwen_iq2_commit_request q=r;
    q.ordinary_prefill=false; assert(!lie_qwen_iq2_commit_select(&q));
    q=r; q.enabled=false; assert(!lie_qwen_iq2_commit_select(&q));
    q=r; q.qualified_target=false; assert(!lie_qwen_iq2_commit_select(&q));
    const uint32_t other_rows[]={0,1,2,4,8,16,128,2047,2049,4096};
    for(unsigned i=0;i<sizeof(other_rows)/sizeof(other_rows[0]);++i) {
        q=r; q.tokens=other_rows[i]; assert(!lie_qwen_iq2_commit_select(&q));
    }
    q=r; q.routed.tile_rows=64; assert(!lie_qwen_iq2_commit_select(&q));
    q=r; q.routed.m=639; assert(!lie_qwen_iq2_commit_select(&q));
    q=r; q.routed.k=2304; assert(!lie_qwen_iq2_commit_select(&q));
    q=r; q.routed.packed=true; assert(!lie_qwen_iq2_commit_select(&q));
    q=r; q.experts=256; assert(!lie_qwen_iq2_commit_select(&q));
    q=r; q.used=8; assert(!lie_qwen_iq2_commit_select(&q));
    lie_qwen_routed_plan p, before;
    memset(&before,0xa7,sizeof(before));p=before;
    assert(!lie_qwen_iq2_commit_plan(&r.routed,NULL,&p));
    assert(memcmp(&before,&p,sizeof(p))==0);
    puts("IQ2 commit shared model scope/refusal passed; no GPU work");
    return 0;
}
