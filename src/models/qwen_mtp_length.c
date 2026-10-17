/* SPDX-License-Identifier: MIT */
/* Original Gufo Flash-Next per-session draft-length policy, pin
 * f783fedb9bea2ec7de941f6da4e02f4a4596b29e. The arithmetic and
 * snapshot state layout are preserved; numerical GPU work remains separate. */
#include "lie/qwen_mtp_length.h"
#include "qwen_mtp_costs_internal.h"
#include <math.h>

static uint32_t min_u(uint32_t a,uint32_t b){return a<b?a:b;}
static uint32_t max_u(uint32_t a,uint32_t b){return a>b?a:b;}
static float probability(const lie_qwen_mtp_length *owner,unsigned depth) {
    const lie_qwen_mtp_length_state *s=&owner->state;
    return depth<s->explored_depth && (s->failed_depths&(1U<<depth))==0
        ? 1.0F:s->successes[depth]/(s->successes[depth]+s->failures[depth]);
}
static uint32_t best_length(const lie_qwen_mtp_length *owner,uint32_t cap,
    uint32_t context) {
    float costs[8];lie_qwen_mtp_cycle_costs(context,owner->concurrency,costs);
    float survival=1.0F,expected_tokens=1.0F,best_score=1.0F;
    uint32_t best=0;
    for(uint32_t length=1;length<=cap;++length) {
        const unsigned depth=length-1;
        const float p=probability(owner,depth);
        survival*=p;
        expected_tokens+=survival;
        const float cost=costs[length]/costs[0];
        const float score=expected_tokens/cost;
        if(score>best_score){best_score=score;best=length;}
    }
    return best;
}
void lie_qwen_mtp_length_reset(lie_qwen_mtp_length *owner) {
    if(!owner)return;
    for(size_t i=0;i<LIE_QWEN_MTP_MAX_DRAFT_TOKENS;++i) {
        owner->state.successes[i]=1.5F;
        owner->state.failures[i]=0.5F;
    }
    owner->state.retry_tokens=0;
    owner->state.probe_depth=0;
    owner->state.explored_depth=0;
    owner->state.probe_delay=0;
    owner->state.failed_depths=0;
}
void lie_qwen_mtp_length_init(lie_qwen_mtp_length *owner,uint32_t limit,
    uint32_t concurrency) {
    if(!owner)return;
    owner->limit=max_u(1U,min_u(limit,LIE_QWEN_MTP_MAX_DRAFT_TOKENS));
    owner->concurrency=max_u(1U,min_u(concurrency,8U));
    lie_qwen_mtp_length_reset(owner);
}
uint32_t lie_qwen_mtp_length_choose(const lie_qwen_mtp_length *owner,
    uint32_t budget,uint32_t context) {
    if(!owner || owner->limit<1 || owner->limit>7)return 0;
    const uint32_t cap=min_u(budget,owner->limit);
    if(cap==0 || owner->state.retry_tokens!=0)return 0;
    return min_u(cap,max_u(1U,max_u(best_length(owner,cap,context),
                                      owner->state.probe_depth)));
}
float lie_qwen_mtp_length_expected(const lie_qwen_mtp_length *owner,
    uint32_t drafts) {
    if(!owner || owner->limit<1 || owner->limit>7)return 1.0F;
    float expected=1.0F,survival=1.0F;
    for(unsigned depth=0;depth<min_u(drafts,owner->limit);++depth) {
        survival*=probability(owner,depth);
        expected+=survival;
    }
    return expected;
}
void lie_qwen_mtp_length_observe(lie_qwen_mtp_length *owner,size_t accepted,
    size_t drafted,uint32_t context) {
    if(!owner || owner->limit<1 || owner->limit>7 || drafted==0)return;
    if(drafted>owner->limit)drafted=owner->limit;
    if(accepted>drafted)accepted=drafted;
    const size_t observed=accepted+(accepted<drafted?1U:0U);
    lie_qwen_mtp_length_state *s=&owner->state;
    for(size_t depth=0;depth<observed;++depth) {
        s->successes[depth]=0.75F*s->successes[depth]+
            (depth<accepted?1.0F:0.0F);
        s->failures[depth]=0.75F*s->failures[depth]+
            (depth==accepted?1.0F:0.0F);
    }
    s->probe_depth=0;
    if(accepted==drafted && drafted<owner->limit) {
        if(drafted>=s->explored_depth || s->probe_delay==0) {
            s->probe_depth=min_u((uint32_t)(2*drafted),owner->limit);
            s->probe_delay=16;
        } else {
            --s->probe_delay;
        }
    }
    s->explored_depth=max_u(s->explored_depth,(uint32_t)observed);
    if(accepted<drafted)s->failed_depths|=1U<<accepted;
    if(best_length(owner,owner->limit,context)==0)s->retry_tokens=16;
}
void lie_qwen_mtp_length_observe_ar_token(lie_qwen_mtp_length *owner) {
    if(owner && owner->state.retry_tokens!=0)--owner->state.retry_tokens;
}
bool lie_qwen_mtp_length_restore(lie_qwen_mtp_length *owner,
    const lie_qwen_mtp_length_state *s) {
    if(!owner||!s||owner->limit<1||owner->limit>7||
       s->retry_tokens>16||s->probe_depth>owner->limit||
       s->explored_depth>owner->limit||s->probe_delay>16||
       s->failed_depths>=(1U<<owner->limit))return false;
    for(size_t depth=0;depth<LIE_QWEN_MTP_MAX_DRAFT_TOKENS;++depth) {
        const float success=s->successes[depth],failure=s->failures[depth];
        if(!isfinite(success)||!isfinite(failure)||success<0.0F||
           failure<0.0F||!isfinite(success+failure)||success+failure<=0.0F)
            return false;
    }
    owner->state=*s;
    return true;
}
