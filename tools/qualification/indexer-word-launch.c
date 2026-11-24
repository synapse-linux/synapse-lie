/* SPDX-License-Identifier: MIT */
/* Qualification-only C17 borrowed-launch owner; no device dereference/forward. */
#include "indexer-word-launch.h"
#include <string.h>
typedef struct {
    lie_indexer_word_launch_stats stats;
    lie_qwen_indexer_pair_binding binding;
    lie_qwen_indexer_plan plan;
    uintptr_t keys[3],stream;
    unsigned phase,calls;
    int error;
    bool candidate,failed;
} owner;
static _Thread_local owner current;
static void fail(void) { current.failed=true;++current.stats.refusals; }

bool lie_indexer_word_launch_reset(void) {
    if(current.stats.active){fail();return false;}
    memset(&current,0,sizeof current);return true;
}
bool lie_indexer_word_launch_begin(const lie_qwen_indexer_pair_binding *b,
                                  uintptr_t stream,bool candidate) {
    lie_qwen_indexer_plan p;
    if(current.stats.active){fail();return false;}
    if(!stream||!lie_qwen_indexer_float_carry_plan_make(b,&p)){fail();return false;}
    current.binding=*b;current.plan=p;current.stream=stream;
    current.phase=0;current.calls=0;current.error=0;
    current.candidate=candidate;current.failed=false;
    current.stats.active=true;return true;
}
bool lie_indexer_word_launch_active(void){return current.stats.active;}
bool lie_indexer_word_launch_discovery_allowed(void){return current.stats.active&&!current.stats.sealed&&!current.failed;}
unsigned lie_indexer_word_launch_role(uintptr_t function) {
    if(function)for(unsigned i=0;i<3;++i)if(current.keys[i]==function)return i+1;
    return LIE_INDEXER_WORD_UNKNOWN;
}
bool lie_indexer_word_launch_bind(unsigned role,uintptr_t function) {
    if(!lie_indexer_word_launch_discovery_allowed()||role<1||role>3||!function||
       current.keys[role-1]||lie_indexer_word_launch_role(function)){fail();return false;}
    current.keys[role-1]=function;++current.stats.discoveries;return true;
}
unsigned lie_indexer_word_launch_observe(unsigned role,const lie_indexer_word_launch_view *v) {
    const lie_qwen_indexer_pair_binding *b=&current.binding;
    if(!current.stats.active||current.failed||!v||role<1||role>3||
       !v->function||v->function!=current.keys[role-1]||v->stream!=current.stream||
       v->shared||v->block[0]!=256||v->block[1]!=1||v->block[2]!=1||v->grid[2]!=1||
       v->scores!=b->scores||v->position!=b->position||v->first!=b->first_token||
       v->ratio!=b->ratio||v->budget!=b->budget||v->blocks!=b->max_blocks){fail();return 0;}
    if(current.phase==0&&role==LIE_INDEXER_WORD_SCORE&&
       v->grid[0]==current.plan.score.x&&v->grid[1]==current.plan.score.y&&
       v->query==b->query&&v->keys==b->keys&&v->rows==b->rows){
        current.phase=1;++current.calls;return LIE_INDEXER_WORD_FORWARD;
    }
    if(v->mask!=b->mask||v->words!=b->mask_words||
       v->grid[0]!=current.plan.mark.x||v->grid[1]!=1){fail();return 0;}
    if(current.phase==1&&role==LIE_INDEXER_WORD_NATIVE){
        if(current.candidate){current.phase=2;++current.stats.suppressed_native_calls;return LIE_INDEXER_WORD_REPLACE;}
        current.phase=3;++current.calls;return LIE_INDEXER_WORD_FORWARD;
    }
    if(current.phase==2&&current.candidate&&role==LIE_INDEXER_WORD_CANDIDATE){
        current.phase=3;++current.calls;return LIE_INDEXER_WORD_FORWARD;
    }
    fail();return LIE_INDEXER_WORD_REFUSE;
}
bool lie_indexer_word_launch_binding(lie_qwen_indexer_pair_binding *out){
    if(!out||!current.stats.active||current.failed||!current.candidate||current.phase!=2)
        return false;
    *out=current.binding;return true;
}
void lie_indexer_word_launch_status(int status){
    if(!current.stats.active){fail();return;}
    ++current.stats.forwarded_calls;
    if(status){if(!current.error)current.error=status;fail();}
}
int lie_indexer_word_launch_error(void){return current.error;}
void lie_indexer_word_launch_fail(void){fail();}
bool lie_indexer_word_launch_end(bool actual) {
    if(!current.stats.active){fail();return false;}
    const bool ok=actual&&!current.failed&&current.phase==3&&current.calls==2;
    if(ok){if(current.candidate)++current.stats.candidate_chains;else++current.stats.control_chains;}
    else if(!current.failed)fail();
    current.stats.active=false;current.binding=(lie_qwen_indexer_pair_binding){0};
    current.plan=(lie_qwen_indexer_plan){0};current.stream=0;return ok;
}
bool lie_indexer_word_launch_seal(void){
    if(current.stats.active||current.stats.refusals||!current.keys[0]||!current.keys[1]||!current.keys[2]){fail();return false;}
    current.stats.sealed=true;return true;
}
bool lie_indexer_word_launch_keys(uintptr_t keys[3]){
    if(!keys||!current.stats.sealed||current.stats.active)return false;
    memcpy(keys,current.keys,sizeof current.keys);return true;
}
lie_indexer_word_launch_stats lie_indexer_word_launch_statistics(void){return current.stats;}
