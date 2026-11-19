/* SPDX-License-Identifier: MIT */
/* NOT-INFERENCE. Only diagnostic writer/control validation; no GPU/model. */
#include "lie/executor.h"
#include "lie/mtp.h"
#include "lie/sampling_observer.h"
#include "lie/state.h"
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
extern lie_status lie_sequence_sampling_logits(lie_sequence *,float *,size_t,size_t *,lie_error *);
extern lie_status __real_lie_state_restore(lie_sequence *,const lie_state *,lie_error *);
extern lie_status __real_lie_sequence_force_next_token(lie_sequence *,int32_t,lie_error *);
extern lie_status __real_lie_sequence_create(lie_model *,lie_sequence **,lie_error *);
extern lie_status __real_lie_sequence_configure(lie_sequence *,const lie_generation_options *,lie_error *);
static unsigned calls, creates;
static bool corrupt_restore, oracle_forcing, seen_restore;
static bool fault(const char *name) { const char *v=getenv("LIE_FRONTIER_FIXTURE_FAULT"); return v&&!strcmp(v,name); }
lie_status __wrap_lie_sequence_configure(lie_sequence *s,const lie_generation_options *o,lie_error *e) {
    const char *expected=getenv("LIE_FRONTIER_EXPECT_PENALTIES");
    if(expected) {
        lie_penalty_options p;
        if(!lie_penalty_options_resolve(NULL,&o->penalties,&p))return LIE_INVALID;
        if(!strcmp(expected,"standard-dry")) {
            if(p.dry.multiplier!=1 || p.dry.base!=1.75f || p.dry.allowed_length!=2 ||
               p.dry.penalty_last_n!=64 || p.breaker_count!=4 || strcmp(p.breakers[0],"\n") ||
               strcmp(p.breakers[1],":") || strcmp(p.breakers[2],"\"") || strcmp(p.breakers[3],"*"))return LIE_INVALID;
        } else if(!strcmp(expected,"no-quote-dry")) {
            if(p.dry.multiplier!=1 || p.dry.base!=1.75f || p.dry.allowed_length!=2 ||
               p.dry.penalty_last_n!=64 || p.breaker_count!=3 || strcmp(p.breakers[0],"\n") ||
               strcmp(p.breakers[1],":") || strcmp(p.breakers[2],"*"))return LIE_INVALID;
        } else if(!strcmp(expected,"custom-penalties")) {
            if(p.dry.multiplier!=1 || p.dry.base!=1.75f || p.dry.allowed_length!=8 ||
               p.dry.penalty_last_n!=64 || p.breaker_count || p.repeat_penalty!=1.25f ||
               p.repeat_last_n!=32 || o->frequency_penalty!=-.5 || o->presence_penalty!=.25)return LIE_INVALID;
        } else return LIE_INVALID;
    }
    return __real_lie_sequence_configure(s,o,e);
}
lie_status __wrap_lie_sequence_logits(lie_sequence *s,float *out,size_t n,size_t *used,lie_error *e) {
    lie_status rc=lie_sequence_sampling_logits(s,out,n,used,e);
    if(rc==LIE_OK) {
        if(fault("nan"))out[1]=NAN;
        if(corrupt_restore)out[0]+=1;
        if(oracle_forcing&&fault("oracle-row"))out[1]+=.25f;
        /* This negative control exists only before a restore into the
         * independently rebuilt third sequence. Restoring the common snapshot
         * into that oracle would hide the mutation and fail the contract. */
        if(creates==3&&!seen_restore&&fault("independent-prefix"))out[0]+=.5f;
    }
    return rc;
}
lie_status __wrap_lie_sequence_create(lie_model *m,lie_sequence **s,lie_error *e) {
    lie_status rc=__real_lie_sequence_create(m,s,e);
    if(rc==LIE_OK){++creates;seen_restore=false;}
    return rc;
}
lie_status __wrap_lie_state_restore(lie_sequence *s,const lie_state *state,lie_error *e) {
    if(fault("partial-restore") && lie_state_description(state)->token_count==2)
        return LIE_BACKEND_FAILED;
    lie_status rc=__real_lie_state_restore(s,state,e);
    seen_restore=true;
    oracle_forcing=false;
    if(rc==LIE_OK&&fault("restore"))corrupt_restore=true;
    return rc;
}
lie_status __wrap_lie_sequence_force_next_token(lie_sequence *s,int32_t token,lie_error *e) {
    oracle_forcing=token>=384;
    return __real_lie_sequence_force_next_token(s,token,e);
}
lie_status lie_sequence_decode_mtp_observed(lie_sequence *s,uint32_t limit,
    const lie_sampling_observer *observer,lie_mtp_outcome *out,lie_error *e) {
    ++calls;float row[2048];size_t count=0;lie_decode_result seed={0};
    lie_status rc=lie_sequence_sampling_logits(s,row,2048,&count,e);if(rc!=LIE_OK)return rc;
    rc=lie_sequence_decode(s,&seed,e);if(rc!=LIE_OK)return rc;
    *out=(lie_mtp_outcome){.status=LIE_OK,.emitted=seed.emitted,.stop=seed.stop,.position=seed.position};
    if(seed.emitted)out->tokens[0]=seed.token;
    lie_sampling_observation event={.abi_version=LIE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(event),
        .kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW,.token=(uint32_t)seed.token,.rng_before=42,.rng_after=43,
        .logits=row,.logit_count=count};
    if(!fault("missing"))observer->observe(observer->context,&event);
    for(unsigned k=1;k<limit&&!out->stop;++k) {
        rc=lie_sequence_sampling_logits(s,row,2048,&count,e);if(rc!=LIE_OK)return rc;
        if(fault("trace-nan"))row[1]=NAN;
        if(fault("repeat-row")&&calls==9&&k==1)row[1]+=.125f;
        event.kind=LIE_SAMPLING_OBSERVE_VERIFICATION;event.rng_before=42+k;event.rng_after=43+k;event.accepted=1;
        if(!fault("missing"))observer->observe(observer->context,&event);
        lie_decode_result next={0};rc=lie_sequence_decode(s,&next,e);if(rc!=LIE_OK)return rc;
        if(next.emitted)out->tokens[out->emitted++]=next.token;
        out->position=next.position;out->stop=next.stop;
        out->drafted=out->accepted=out->emitted-1;
    }
    if(fault("repeat-output")&&calls==9)out->tokens[0]+=1;
    if(fault("position"))out->position+=1;
    return LIE_OK;
}
