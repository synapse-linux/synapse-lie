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
static unsigned calls;
static bool corrupt_restore;
static bool fault(const char *name) { const char *v=getenv("LIE_FRONTIER_FIXTURE_FAULT"); return v&&!strcmp(v,name); }
lie_status __wrap_lie_sequence_logits(lie_sequence *s,float *out,size_t n,size_t *used,lie_error *e) {
    lie_status rc=lie_sequence_sampling_logits(s,out,n,used,e);
    if(rc==LIE_OK) {
        if(fault("nan"))out[1]=NAN;
        if(corrupt_restore)out[0]+=1;
    }
    return rc;
}
lie_status __wrap_lie_state_restore(lie_sequence *s,const lie_state *state,lie_error *e) {
    lie_status rc=__real_lie_state_restore(s,state,e);
    if(rc==LIE_OK&&fault("restore"))corrupt_restore=true;
    return rc;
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
    if(limit>1&&!seed.stop) {
        rc=lie_sequence_sampling_logits(s,row,2048,&count,e);if(rc!=LIE_OK)return rc;
        if(fault("trace-nan"))row[1]=NAN;
        if(fault("repeat-row")&&calls==9)row[1]+=.125f;
        event.kind=LIE_SAMPLING_OBSERVE_VERIFICATION;event.rng_before=43;event.rng_after=44;event.accepted=1;
        if(!fault("missing"))observer->observe(observer->context,&event);
        lie_mtp_outcome tail={0};uint32_t remaining=limit-1;lie_sequence *seqs[]={s};
        rc=lie_sequences_decode_mtp(seqs,&remaining,1,&tail,e);if(rc!=LIE_OK)return rc;
        memcpy(out->tokens+out->emitted,tail.tokens,tail.emitted*sizeof(int32_t));
        out->emitted+=tail.emitted;out->position=tail.position;out->stop=tail.stop;
        out->drafted=out->accepted=out->emitted-1;
    }
    if(fault("repeat-output")&&calls==9)out->tokens[0]+=1;
    if(fault("position"))out->position+=1;
    return LIE_OK;
}
