/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    _Static_assert(sizeof(lie_qwen_iq2_commit_context_scope)==2*sizeof(uint32_t),
                   "IQ2 context scope layout remains unchanged");
    assert(lie_qwen_iq2_commit_enabled(true,NULL));
    assert(!lie_qwen_iq2_commit_enabled(false,NULL));
    for (unsigned target=0;target<2;++target) {
        assert(lie_qwen_iq2_commit_enabled(target,"1"));
        const char *refused[]={"","0","true","01","10"," 1","1 ","off"};
        for (unsigned i=0;i<sizeof(refused)/sizeof(refused[0]);++i)
            assert(!lie_qwen_iq2_commit_enabled(target,refused[i]));
    }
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
    const lie_qwen_iq2_commit_context_scope long_scope={65536,131072};
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,0,2048,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,63487,2048,262273));
    assert(lie_qwen_iq2_commit_context_allowed(&long_scope,63488,2048,262273));
    assert(lie_qwen_iq2_commit_context_allowed(&long_scope,63489,2048,262273));
    assert(lie_qwen_iq2_commit_context_allowed(&long_scope,129023,2048,262273));
    assert(lie_qwen_iq2_commit_context_allowed(&long_scope,129024,2048,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,129025,2048,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(NULL,63488,2048,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,63488,0,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,63488,2048,0));
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,63488,2048,65535));
    assert(lie_qwen_iq2_commit_context_allowed(&long_scope,63488,2048,65536));
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,UINT32_MAX,2048,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,UINT32_MAX,1,UINT32_MAX));
    assert(!lie_qwen_iq2_commit_context_allowed(&long_scope,UINT32_MAX-1024,2048,UINT32_MAX));
    const lie_qwen_iq2_commit_context_scope empty={0,131072},reversed={131072,65536};
    assert(!lie_qwen_iq2_commit_context_allowed(&empty,63488,2048,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(&reversed,63488,2048,262273));
    /* The same chunk size produces a different decision with a restored prefix. */
    const uint32_t prefixes[]={0,2048,61440,63488,65536,126976,129024,131072};
    const bool selected[]={false,false,false,true,true,true,true,false};
    for(unsigned i=0;i<sizeof(prefixes)/sizeof(prefixes[0]);++i)
        assert(lie_qwen_iq2_commit_context_allowed(&long_scope,prefixes[i],2048,262273)==selected[i]);
    /* Private 256K extension: the old 128K qualification remains distinct. */
    const lie_qwen_iq2_commit_context_scope extended={65536,262144};
    assert(lie_qwen_iq2_commit_context_allowed(&extended,131072,2048,262273));
    assert(lie_qwen_iq2_commit_context_allowed(&extended,260095,2048,262273));
    assert(lie_qwen_iq2_commit_context_allowed(&extended,260096,2048,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(&extended,260097,2048,262273));
    assert(lie_qwen_iq2_commit_context_allowed(&extended,260096,2048,262144));
    assert(!lie_qwen_iq2_commit_context_allowed(&extended,260096,2048,262143));
    assert(!lie_qwen_iq2_commit_context_allowed(&extended,0,2048,262273));
    assert(lie_qwen_iq2_commit_context_allowed(&extended,63488,2048,262273));
    /* Normal admission spans the complete R323 envelope, no fitted threshold. */
    const lie_qwen_iq2_commit_context_scope normal={2048,262144};
    for (uint32_t prefix=0;prefix<262144;prefix+=2048)
        assert(lie_qwen_iq2_commit_context_allowed(&normal,prefix,2048,262273));
    assert(!lie_qwen_iq2_commit_context_allowed(&normal,262144,2048,264192));
    const lie_qwen_iq2_prefill_scope first = {0, 2048, 16384, true, false};
    assert(lie_qwen_q2_pack_wave_max_allowed(&first));
    const lie_qwen_iq2_prefill_scope second = {2048, 2048, 16384, true, false};
    assert(lie_qwen_q2_pack_wave_max_allowed(&second));
    const lie_qwen_iq2_prefill_scope later = {4096, 2048, 16384, true, false};
    const lie_qwen_iq2_prefill_scope offset = {2047, 2048, 16384, true, false};
    const lie_qwen_iq2_prefill_scope partial = {2048, 2047, 16384, true, false};
    const lie_qwen_iq2_prefill_scope decode = {2048, 2048, 16384, false, false};
    const lie_qwen_iq2_prefill_scope too_small = {2048, 2048, 4095, true, false};
    assert(!lie_qwen_q2_pack_wave_max_allowed(&later));
    assert(!lie_qwen_q2_pack_wave_max_allowed(&offset));
    assert(!lie_qwen_q2_pack_wave_max_allowed(&partial));
    assert(!lie_qwen_q2_pack_wave_max_allowed(&decode));
    assert(!lie_qwen_q2_pack_wave_max_allowed(&too_small));
    assert(!lie_qwen_q2_pack_wave_max_allowed(NULL));
    puts("IQ2 commit shared model scope/refusal passed; no GPU work");
    return 0;
}
