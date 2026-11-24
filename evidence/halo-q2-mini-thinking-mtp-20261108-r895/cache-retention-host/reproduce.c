/* SPDX-License-Identifier: MIT */
/* Synthetic C17 retention diagnostic. NOT-INFERENCE; no GPU or tokenizer.
 * The provider below holds only toy tokens/logits. The actual cache, metadata,
 * state allocation/copy and eviction policy are linked from repository source.
 * It does not assert that the native model has these frontier mismatches. */
#include "prefix_cache.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

struct lie_sequence { int32_t tokens[16]; unsigned count; };

bool lie_cache_ram_host_room(uint64_t retained, uint64_t *room) {
    (void)retained; (void)room;
    assert(!"This diagnostic uses explicit budgets, not automatic admission");
    return false;
}

lie_status lie_sequence_state_describe(lie_sequence *s,
        const lie_state_layout *from, lie_state_layout *out, lie_error *e) {
    (void)e;
    if (from) {
        if (s->count || from->domain != 1) return LIE_INVALID;
        *out = *from;
        return LIE_OK;
    }
    if (!s->count) return LIE_INVALID;
    *out = (lie_state_layout){.abi_version=LIE_STATE_ABI,
        .representation_version=1, .domain=1, .token_count=s->count,
        .context_tokens=16, .prefill_chunk=1};
    uint64_t tokens=s->count, logits=1;
    assert(lie_state_add(out,LIE_STATE_TOKENS,0,LIE_STATE_I32,1,&tokens));
    assert(lie_state_add(out,LIE_STATE_LOGITS,0,LIE_STATE_F32,1,&logits));
    return LIE_OK;
}

lie_status lie_sequence_state_read(lie_sequence *s,const lie_state_layout *l,
        void *bytes,size_t n,lie_error *e) {
    (void)e;
    assert(l->token_count==s->count && n>=s->count*sizeof(int32_t));
    memset(bytes,0,n);
    memcpy((char *)bytes+l->sections[0].offset,s->tokens,s->count*sizeof(int32_t));
    return LIE_OK;
}

lie_status lie_sequence_state_write(lie_sequence *s,const lie_state_layout *l,
        const void *bytes,size_t n,lie_error *e) {
    (void)e;
    assert(!s->count && l->token_count<=16 && n>=l->token_count*sizeof(int32_t));
    s->count=l->token_count;
    memcpy(s->tokens,(const char *)bytes+l->sections[0].offset,s->count*sizeof(int32_t));
    return LIE_OK;
}

static uint64_t planned(lie_sequence *s,unsigned count) {
    s->count=count;
    lie_state_layout l; uint64_t bytes=0; lie_error e={0};
    assert(lie_state_plan(s,&l,&bytes,&e)==LIE_OK);
    return bytes;
}

static void capture(lie_prefix_cache *c,lie_sequence *s,unsigned count,
        lie_cache_reason reason,size_t prompt) {
    s->count=count;
    lie_cache_metadata m={.reason=reason}; lie_error e={0};
    assert(lie_prefix_cache_capture_prompt(c,s,s->tokens,count,&m,prompt,0,&e)==LIE_OK);
}

static void scenario(bool tight) {
    lie_sequence old={.tokens={10,11,12,13,14,15,16,17}};
    uint64_t size4=planned(&old,4),size6=planned(&old,6),size8=planned(&old,8);
    uint64_t budget=size6+size8+(tight?0:size4);
    lie_prefix_cache c;lie_prefix_cache_init(&c,budget);
    capture(&c,&old,4,LIE_CACHE_COLD,0);
    capture(&c,&old,6,LIE_CACHE_CONTINUED,0);
    assert(lie_prefix_cache_find(&c,old.tokens,4));
    capture(&c,&old,8,LIE_CACHE_EVICT,6);
    assert(c.info.captures==3 && c.info.retained_bytes<=budget);
    assert((lie_prefix_cache_find(&c,old.tokens,4)!=NULL)==!tight);
    assert(lie_prefix_cache_find(&c,old.tokens,6));
    assert(lie_prefix_cache_find(&c,old.tokens,8));
    assert(c.info.evictions==(tight?1u:0u));

    /* Same first four physical tokens, different next-frame suffix.
     * This deliberately supplies a mismatch; it is NOT a tokenizer finding. */
    int32_t next[]={10,11,12,13,99,98,97,96};
    lie_sequence restored={0}; unsigned reused=99;lie_error e={0};
    assert(lie_prefix_cache_restore(&c,&restored,next,8,1,&reused,&e)==LIE_OK);
    assert(reused==(tight?0u:4u) && restored.count==reused);
    unsigned next_reused=reused;

    /* Protecting full input also has value: an unchanged prompt still hits. */
    restored=(lie_sequence){0};
    assert(lie_prefix_cache_restore(&c,&restored,old.tokens,6,1,&reused,&e)==LIE_OK);
    assert(reused==6 && restored.count==6);
    printf("{\"budget_case\":\"%s\",\"budget_bytes\":%llu,"
        "\"captures\":%llu,\"evictions\":%llu,\"changed_suffix_reused\":%u,"
        "\"identical_prompt_reused\":%u,\"NOT_INFERENCE\":true}\n",
        tight?"two_states":"three_states",(unsigned long long)budget,
        (unsigned long long)c.info.captures,(unsigned long long)c.info.evictions,
        next_reused,reused);
    lie_prefix_cache_clear(&c);
    assert(!c.info.entries && !c.info.retained_bytes && !c.info.index_bytes);
}

int main(void) {
    assert(LIE_CACHE_UTILITY==1 && !lie_state_compression_enabled());
    scenario(true);scenario(false);
    return 0;
}
