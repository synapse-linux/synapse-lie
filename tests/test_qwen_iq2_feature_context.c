/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
#include <assert.h>
#include <stdio.h>

static bool expected(const lie_qwen_iq2_prefill_scope *s, bool extend) {
    if (!s || !s->ordinary_prefill || s->chunk_tokens != 2048) return false;
    const uint64_t frontier=(uint64_t)s->prefix_tokens+s->chunk_tokens;
    return frontier<=s->context_capacity && frontier>=2048 &&
           frontier<=(extend?262144u:8192u);
}
int main(void) {
    const uint32_t capacities[]={0,1,2047,2048,8192,8193,16384,131072,262144,262273,UINT32_MAX};
    unsigned cases=0, normal_cases=0;
    assert(!lie_qwen_iq2_feature_wide_context_select(NULL,false));
    assert(!lie_qwen_iq2_feature_wide_context_select(NULL,true));
    assert(!lie_qwen_iq2_feature_wide_normal_scope_allowed(NULL));
    for (unsigned c=0;c<sizeof(capacities)/sizeof(*capacities);++c) {
        for (uint32_t frontier=2048;frontier<=266240;frontier+=2048) {
            for (unsigned phase=0;phase<2;++phase) {
                const lie_qwen_iq2_prefill_scope s={frontier-2048,2048,capacities[c],phase!=0,false};
                assert(lie_qwen_iq2_feature_wide_normal_scope_allowed(&s)==expected(&s,false));
                ++normal_cases;
                for (unsigned mode=0;mode<2;++mode) {
                    assert(lie_qwen_iq2_feature_wide_context_select(&s,mode!=0)==expected(&s,mode!=0));
                    ++cases;
                }
            }
        }
    }
    const lie_qwen_iq2_prefill_scope edges[]={
        {6144,2048,8192,true,false},{6145,2048,262273,true,false},
        {260096,2048,262144,true,false},{260097,2048,262273,true,false},
        {UINT32_MAX,2048,UINT32_MAX,true,false},
        {UINT32_MAX-1024,2048,UINT32_MAX,true,false},
        {0,0,262273,true,false},{0,2047,262273,true,false},{0,2049,262273,true,false},
        {0,2048,2047,true,false},{0,2048,262273,false,false},
        {262144,2048,262273,true,false}};
    for (unsigned i=0;i<sizeof(edges)/sizeof(*edges);++i) {
        assert(lie_qwen_iq2_feature_wide_context_select(edges+i,false)==expected(edges+i,false));
        assert(lie_qwen_iq2_feature_wide_context_select(edges+i,true)==expected(edges+i,true));
        assert(lie_qwen_iq2_feature_wide_normal_scope_allowed(edges+i)==expected(edges+i,false));
    }
    const char *overrides[]={NULL,"0","1","","true","01","1x","2"," 1"};
    const lie_qwen_iq2_prefill_scope early={0,2048,262273,true,false};
    const lie_qwen_iq2_prefill_scope late={8192,2048,262273,true,false};
    for (unsigned i=0;i<sizeof(overrides)/sizeof(*overrides);++i) {
        const bool extend=lie_qwen_iq2_commit_enabled(false,overrides[i]);
        assert(lie_qwen_iq2_feature_wide_context_select(&early,extend));
        assert(lie_qwen_iq2_feature_wide_context_select(&late,extend)==(i==2));
        /* Normal context policy never reads the private comparison override. */
        assert(lie_qwen_iq2_feature_wide_normal_scope_allowed(&early));
        assert(!lie_qwen_iq2_feature_wide_normal_scope_allowed(&late));
    }
    assert(cases==5720 && normal_cases==2860);
    puts("IQ2 context: 5720 private and 2860 normal scope cases, bounds and exact overrides passed; no GPU work");
    return 0;
}
