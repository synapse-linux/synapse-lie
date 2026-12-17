/* SPDX-License-Identifier: MIT */
/* Original Gufo Flash-Next per-session draft-length policy, pin
 * f783fedb9bea2ec7de941f6da4e02f4a4596b29e. The arithmetic and
 * snapshot state layout are preserved; numerical GPU work remains separate.
 * The opt-in Qwen 2/3-row scheduler follows MIT DS4 commit 0aaea5a238fb,
 * qwen4_spec_depth/qwen4_spec_note_first_draft in ds4.c. */
#include "lie/qwen_mtp_length.h"
#include "qwen_mtp_costs_internal.h"
#include <math.h>

static uint32_t min_u(uint32_t a,uint32_t b){return a<b?a:b;}
static uint32_t max_u(uint32_t a,uint32_t b){return a>b?a:b;}
static float empirical_probability(const lie_qwen_mtp_length_state *s,
                                   unsigned depth) {
    return s->successes[depth] / (s->successes[depth] + s->failures[depth]);
}

static float probability(const lie_qwen_mtp_length *owner,unsigned depth) {
    const lie_qwen_mtp_length_state *s=&owner->state;
    return depth<s->explored_depth && (s->failed_depths&(1U<<depth))==0
        ? 1.0F:empirical_probability(s,depth);
}

bool lie_qwen_mtp_length_batch_second_draft(const lie_qwen_mtp_length *owner) {
    if (!owner || owner->limit < 2 || owner->ds4_cycle_enabled ||
        owner->state.explored_depth == 0 ||
        !(empirical_probability(&owner->state, 0) >= 0.94F))
        return false;
    /* Fixed two-draft C8 expands target work on mixed prompts. Probe only
     * after the first draft is reliable, then require measured second-draft
     * acceptance before continuing to submit wider verification rows. */
    return owner->state.explored_depth == 1 ||
           empirical_probability(&owner->state, 1) >= 0.80F;
}

uint32_t lie_qwen_mtp_length_batch_second_draft_mask(
        const lie_qwen_mtp_batch_depth_row *rows, size_t count, bool cohort_gate) {
    if (!rows || count != 8)
        return 0;
    uint32_t mask = 0;
    unsigned eligible = 0;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i].max_tokens >= 3 && lie_qwen_mtp_length_batch_second_draft(rows[i].length)) {
            mask |= UINT32_C(1) << i;
            ++eligible;
        }
    }
    return cohort_gate && eligible < 6 ? 0 : mask;
}

static uint32_t best_length(const lie_qwen_mtp_length *owner,uint32_t cap,
    uint32_t context) {
    float costs[8];lie_qwen_mtp_cycle_costs_for(owner->policy,context,
        owner->concurrency,costs);
    /* The integrated Qwen exact verifier executes two singleton target
     * forwards for one draft. Its measured C1 cycle cost is at least 2.19 AR
     * cycles, rather than the vector-verifier curve above. Bound only the
     * explicitly selected serial route; keep the generic policy unchanged. */
    if(owner->exact_serial_verifier) {
        cap=min_u(cap,1);
        if(costs[1]<2.1F*costs[0])costs[1]=2.1F*costs[0];
    }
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
    owner->batch_seeded=false;
    owner->ds4_seeded=false;
    owner->ds4_pending_valid=false;
    owner->ds4_depth3_engaged=false;
    owner->ds4_first_accept_window=0;
    owner->ds4_cycles=0;
    owner->ds4_reject2_streak=0;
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
    owner->policy=LIE_QWEN_MTP_POLICY_LEGACY;
    owner->retry_period=16;
    owner->exact_serial_verifier=false;
    owner->ds4_cycle_enabled=false;
    owner->ds4_forced_depth=0;
    lie_qwen_mtp_length_reset(owner);
}
bool lie_qwen_mtp_length_set_retry_period(lie_qwen_mtp_length *owner,
    uint32_t tokens) {
    if(!owner || tokens>16 || owner->concurrency!=1 ||
       owner->policy!=LIE_QWEN_MTP_POLICY_CACHED_VECTOR ||
       owner->exact_serial_verifier || owner->ds4_cycle_enabled)return false;
    owner->retry_period=(uint8_t)tokens;
    if(owner->state.retry_tokens>tokens)owner->state.retry_tokens=tokens;
    return true;
}
void lie_qwen_mtp_length_set_exact_serial(lie_qwen_mtp_length *owner,bool enabled) {
    if(owner)owner->exact_serial_verifier=enabled;
}
void lie_qwen_mtp_length_set_ds4_cycle(lie_qwen_mtp_length *owner,bool enabled) {
    if(!owner || owner->ds4_cycle_enabled==enabled)return;
    owner->ds4_cycle_enabled=enabled;
    owner->ds4_seeded=false;
    owner->ds4_pending_valid=false;
    owner->ds4_depth3_engaged=false;
    owner->ds4_first_accept_window=0;
    owner->ds4_cycles=0;
    owner->ds4_reject2_streak=0;
}
void lie_qwen_mtp_length_enter_from_batch(lie_qwen_mtp_length *owner,
    uint32_t hidden_base, size_t tokens, uint32_t predictor) {
    if (!owner || owner->ds4_cycle_enabled) return;
    /* A one-draft verifier rewinds to the first kept hidden row on
     * both acceptance and rejection. Let PREPARE_CATCH_UP replay the
     * committed suffix and the new anchor before reading a proposal. */
    const bool ready = owner->concurrency == 8 && owner->batch_seeded &&
        owner->exact_serial_verifier && !owner->ds4_forced_depth &&
        predictor == hidden_base && tokens > hidden_base && tokens - hidden_base <= 2;
    lie_qwen_mtp_length_set_ds4_cycle(owner, true);
    owner->ds4_seeded = ready;
}
bool lie_qwen_mtp_length_defer_head(const lie_qwen_mtp_length *owner, bool tagged,
    bool speculative, size_t emitted, size_t grant) {
    if (!owner || !owner->ds4_cycle_enabled || owner->concurrency != 8 ||
        !tagged || !emitted || emitted >= grant)
        return false;
    /* A plain seed can be followed by a vector step that projects every
     * active row. A short grant can leave only one base token. Avoid
     * treating an ordinary full grant at a shallow depth as a short one. */
    return !speculative || (grant <= owner->limit && grant - emitted == 1);
}
void lie_qwen_mtp_length_set_ds4_depth(lie_qwen_mtp_length *owner,uint8_t depth) {
    if(owner && (depth==0 || depth==2 || depth==3))
        owner->ds4_forced_depth=depth;
}
void lie_qwen_mtp_length_invalidate_ds4_draft(lie_qwen_mtp_length *owner) {
    if(!owner)return;
    owner->batch_seeded=false;
    if(owner->ds4_cycle_enabled) {
        owner->ds4_seeded=false;
        owner->ds4_pending_valid=false;
    }
}
bool lie_qwen_mtp_length_batch_seeded(const lie_qwen_mtp_length *owner) {
    return owner && owner->batch_seeded;
}
bool lie_qwen_mtp_split_seeds(const lie_qwen_mtp_length *const *rows,
    size_t count, lie_qwen_mtp_seed_groups *groups) {
    if (!rows || !groups || count < 3 || count > 8) return false;
    lie_qwen_mtp_seed_groups result = {0};
    for (size_t i = 0; i < count; ++i) {
        if (!rows[i]) return false;
        if (lie_qwen_mtp_length_batch_seeded(rows[i]))
            result.ready[result.ready_count++] = (uint8_t)i;
        else
            result.initial[result.initial_count++] = (uint8_t)i;
    }
    if (result.ready_count < 2 || !result.initial_count) return false;
    *groups = result;
    return true;
}
void lie_qwen_mtp_length_set_ds4_pending(lie_qwen_mtp_length *owner,
    uint32_t position,int32_t parent) {
    if(!owner || !owner->ds4_cycle_enabled || parent<0)return;
    owner->ds4_pending_parent=parent;
    owner->ds4_pending_position=position;
    owner->ds4_pending_valid=true;
    owner->ds4_seeded=true;
}
bool lie_qwen_mtp_length_get_ds4_pending(const lie_qwen_mtp_length *owner,
    uint32_t position,int32_t *parent) {
    if(!owner || !parent || !owner->ds4_cycle_enabled ||
       !owner->ds4_pending_valid || owner->ds4_pending_position!=position)
        return false;
    *parent=owner->ds4_pending_parent;
    return true;
}
void lie_qwen_mtp_length_clear_ds4_pending(lie_qwen_mtp_length *owner) {
    if(owner)owner->ds4_pending_valid=false;
}
uint32_t lie_qwen_mtp_length_export_ds4_state(const lie_qwen_mtp_length *owner) {
    if(!owner || !owner->ds4_cycle_enabled)return 0;
    const uint32_t cycles=min_u(owner->ds4_cycles,15);
    const uint32_t rejects=min_u(owner->ds4_reject2_streak,3);
    return 0xD4000000U | ((uint32_t)owner->ds4_seeded<<23U) |
           ((uint32_t)owner->ds4_depth3_engaged<<22U) |
           ((uint32_t)owner->ds4_first_accept_window<<14U) |
           (cycles<<10U) | (rejects<<8U);
}
bool lie_qwen_mtp_length_import_ds4_state(lie_qwen_mtp_length *owner,
    uint32_t word) {
    if(!owner || (word && ((word&0xFF0000FFU)!=0xD4000000U ||
                         (((word>>10U)&15U)<8U && ((word>>22U)&1U)))))
        return false;
    owner->ds4_pending_valid=false;
    if(!owner->ds4_cycle_enabled || !word)return true;
    owner->ds4_seeded=((word>>23U)&1U)!=0;
    owner->ds4_depth3_engaged=((word>>22U)&1U)!=0;
    owner->ds4_first_accept_window=(uint8_t)((word>>14U)&255U);
    owner->ds4_cycles=(word>>10U)&15U;
    owner->ds4_reject2_streak=(word>>8U)&3U;
    return true;
}
uint32_t lie_qwen_mtp_length_choose(const lie_qwen_mtp_length *owner,
    uint32_t budget,uint32_t context) {
    if(!owner || owner->limit<1 || owner->limit>7)return 0;
    const uint32_t cap=min_u(budget,owner->limit);
    if(owner->ds4_cycle_enabled) {
        if(cap==0 || !owner->ds4_seeded)return 0;
        if(owner->ds4_forced_depth)
            return min_u(cap,(uint32_t)owner->ds4_forced_depth-1U);
        const uint32_t window=owner->ds4_first_accept_window;
        uint32_t accepts=0;
        for(uint32_t i=0;i<8;++i)accepts+=(window>>i)&1U;
        /* DS4's 2/3-row policy uses two rows until a perfect eight-cycle
         * first-draft window, then three rows while the chain still pays. */
        bool deep=owner->ds4_depth3_engaged;
        if(!deep)
            deep=accepts==8 && owner->ds4_cycles>=8 &&
                 owner->ds4_reject2_streak==0;
        else if(accepts<6 || owner->ds4_reject2_streak>=2)
            deep=false;
        return min_u(cap,deep?2U:1U);
    }
    if(cap==0 || owner->state.retry_tokens!=0)return 0;
    if(owner->exact_serial_verifier) {
        if(owner->state.explored_depth==0 || owner->state.probe_depth!=0)return 1;
        return best_length(owner,1,context);
    }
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
    owner->batch_seeded=true;
    if(drafted>owner->limit)drafted=owner->limit;
    if(accepted>drafted)accepted=drafted;
    if(owner->ds4_cycle_enabled) {
        owner->ds4_first_accept_window=(uint8_t)
            ((owner->ds4_first_accept_window<<1U)|(accepted>0?1U:0U));
        if(owner->ds4_cycles<UINT32_MAX)++owner->ds4_cycles;
        if(drafted>=2 && accepted>=2)owner->ds4_reject2_streak=0;
        else if(drafted>=2 && accepted==1 &&
                owner->ds4_reject2_streak<UINT32_MAX)
            ++owner->ds4_reject2_streak;
        uint32_t accepts=0;
        for(uint32_t i=0;i<8;++i)
            accepts+=(owner->ds4_first_accept_window>>i)&1U;
        if(owner->ds4_depth3_engaged) {
            if(accepts<6 || owner->ds4_reject2_streak>=2)
                owner->ds4_depth3_engaged=false;
        } else if(accepts==8 && owner->ds4_cycles>=8 &&
                  owner->ds4_reject2_streak==0) {
            owner->ds4_depth3_engaged=true;
        }
        return;
    }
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
    if(best_length(owner,owner->limit,context)==0)
        s->retry_tokens=owner->exact_serial_verifier?128:
            owner->policy==LIE_QWEN_MTP_POLICY_CACHED_VECTOR &&
            owner->concurrency==1?owner->retry_period:16;
}
void lie_qwen_mtp_length_observe_ar_token(lie_qwen_mtp_length *owner) {
    if(!owner)return;
    owner->batch_seeded=true;
    if(owner->ds4_cycle_enabled) {
        owner->ds4_seeded=true;
        return;
    }
    if(owner->state.retry_tokens!=0 &&
       --owner->state.retry_tokens==0 && owner->exact_serial_verifier)
        owner->state.probe_depth=1;
}
bool lie_qwen_mtp_length_restore(lie_qwen_mtp_length *owner,
    const lie_qwen_mtp_length_state *s) {
    if(!owner||!s||owner->limit<1||owner->limit>7||
       s->retry_tokens>(owner->exact_serial_verifier?128U:16U)||s->probe_depth>owner->limit||
       s->explored_depth>owner->limit||s->probe_delay>16||
       s->failed_depths>=(1U<<owner->limit))return false;
    for(size_t depth=0;depth<LIE_QWEN_MTP_MAX_DRAFT_TOKENS;++depth) {
        const float success=s->successes[depth],failure=s->failures[depth];
        if(!isfinite(success)||!isfinite(failure)||success<0.0F||
           failure<0.0F||!isfinite(success+failure)||success+failure<=0.0F)
            return false;
    }
    owner->state=*s;
    owner->batch_seeded=false;
    if(owner->policy==LIE_QWEN_MTP_POLICY_CACHED_VECTOR &&
       owner->concurrency==1 && !owner->exact_serial_verifier &&
       !owner->ds4_cycle_enabled &&
       owner->state.retry_tokens>owner->retry_period)
        owner->state.retry_tokens=owner->retry_period;
    /* The existing snapshot ABI stores Gufo's length history only. After a
     * restore, seed DS4's runtime scheduling window conservatively. */
    if(owner->ds4_cycle_enabled) {
        owner->ds4_seeded=false;
        owner->ds4_pending_valid=false;
        owner->ds4_depth3_engaged=false;
        owner->ds4_first_accept_window=0;
        owner->ds4_cycles=0;
        owner->ds4_reject2_streak=0;
    }
    return true;
}
