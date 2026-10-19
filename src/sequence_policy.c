/* SPDX-License-Identifier: MIT */
#include "lie/sequence_policy.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static lie_status refuse(lie_error *e, lie_status rc, const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return rc;
}
void lie_sequence_control_init(lie_sequence_control *s) {
    *s=(lie_sequence_control){.stop_at_eos=true,.forced_token=-1,
        .terminal_token=-1};
}
void lie_sequence_control_begin_live(lie_sequence_control *s) {
    lie_sequence_control_init(s);
    s->live_configuring=true;
}
void lie_sequence_control_begin_prefill(lie_sequence_control *s) {
    s->live_configuring=false;
}
void lie_sequence_control_begin_sampling(lie_sequence_control *s) {
    s->sampling_started=true;
    s->live_configuring=false;
}
void lie_sequence_control_force_token(lie_sequence_control *s,int32_t token) {
    s->forced_token=token;
}
void lie_sequence_control_set_eos(lie_sequence_control *s,lie_eos_policy policy) {
    s->stop_at_eos=policy==LIE_EOS_STOP;
}
void lie_sequence_control_configure_prefill(lie_sequence_control *s,
    uint32_t chunk,const unsigned char scope[32]) {
    memcpy(s->prefill_scope,scope,sizeof(s->prefill_scope));
    s->prefill_chunk=chunk;
}
uint32_t lie_sequence_control_chunk(const lie_sequence_control *s,
    uint32_t model_chunk) {
    return s->prefill_chunk?s->prefill_chunk:model_chunk;
}
int32_t lie_sequence_control_terminal(const lie_sequence_control *s) {
    return s->stopped?s->terminal_token:-1;
}
lie_status lie_sequence_plan_decode(const lie_sequence_frontier *rows,
    const uint32_t *limits,size_t count,uint32_t capacity,uint32_t maximum_burst,
    lie_sequence_decode_plan *out,lie_error *e) {
    if(!out)return refuse(e,LIE_INVALID,"invalid decode plan destination");
    *out=(lie_sequence_decode_plan){0};
    if(!rows||!limits||!count||count>LIE_DECODE_MAX_ROWS||
       !capacity||capacity>LIE_DECODE_MAX_ROWS||count>capacity||!maximum_burst)
        return refuse(e,LIE_INVALID,"invalid batch capacity");
    lie_sequence_decode_plan plan={.count=count};
    for(size_t i=0;i<count;++i) {
        const lie_sequence_frontier *s=&rows[i];
        if(!s->sequence||!s->model||s->model!=rows[0].model)
            return refuse(e,LIE_INVALID,"batch model mismatch");
        for(size_t j=0;j<i;++j)if(s->sequence==rows[j].sequence)
            return refuse(e,LIE_INVALID,"duplicate batch sequence");
        if(!limits[i]||limits[i]>maximum_burst||
           (s->forced_token>=0&&limits[i]!=1))
            return refuse(e,LIE_INVALID,"invalid verified-output reservation");
        plan.rows[i]=*s;plan.limits[i]=limits[i];
        if(s->cancelled)continue;
        if(!s->valid||s->stopped||!s->context||!s->vocab||
           !s->position||s->position>=s->context)
            return refuse(e,LIE_INVALID,"batch frontier unavailable/full/stopped");
        uint32_t remaining=s->context-s->position;
        plan.maximum[i]=s->position+(limits[i]<remaining?limits[i]:remaining);
        plan.indices[plan.active++]=i;
    }
    *out=plan;
    return LIE_OK;
}
lie_status lie_sequence_check_prefill(const lie_sequence_frontier *s,
    const int32_t *prior,size_t prior_count,const int32_t *prefix,size_t count,
    uint32_t chunk,lie_error *e) {
    if(!s||!prefix||!count||(!prior&&prior_count)||!chunk||!s->vocab)
        return refuse(e,LIE_INVALID,"empty/invalid prefill");
    if(s->cancelled)return refuse(e,LIE_CANCELLED,"cancelled before submission");
    if(s->stopped||!s->valid)return refuse(e,LIE_INVALID,"sequence cannot prefill");
    if(s->position!=prior_count||count<prior_count||count>s->context||count-prior_count>chunk)
        return refuse(e,LIE_INVALID,"prefix frontier/chunk mismatch");
    for(size_t i=0;i<prior_count;++i)if(prior[i]!=prefix[i])
        return refuse(e,LIE_INVALID,"prefix frontier/chunk mismatch");
    for(size_t i=0;i<count;++i)if(prefix[i]<0||(uint32_t)prefix[i]>=s->vocab)
        return refuse(e,LIE_INVALID,"prefill token outside vocabulary");
    return LIE_OK;
}
lie_status lie_sequence_check_prefill_complete(const lie_sequence_frontier *before,
    const lie_sequence_frontier *after,size_t count,size_t retained,lie_error *e) {
    if(!before||!after||!before->sequence||!before->model||!before->valid||
       before->stopped||before->cancelled||!count||!before->vocab||
       count<before->position||count>before->context||retained!=count||
       after->sequence!=before->sequence||after->model!=before->model||
       after->context!=before->context||after->vocab!=before->vocab||
       !after->valid||after->stopped||after->position!=count)
        return refuse(e,LIE_BACKEND_FAILED,"invalid_prefill_frontier");
    return after->cancelled ? refuse(e,LIE_CANCELLED,"cancelled after completed prefill") : LIE_OK;
}
lie_status lie_sequence_check_decode(const lie_sequence_frontier *s,
    uint32_t limit,const int32_t *tokens,size_t emitted,uint32_t stopped,
    uint32_t position,lie_error *e) {
    if(!s||!limit||!s->vocab||!s->position||s->position>=s->context||
       (!tokens&&emitted)||emitted>limit||emitted>s->context-s->position||
       stopped>1||(!emitted&&!stopped)||position!=(uint64_t)s->position+emitted)
        return refuse(e,LIE_BACKEND_FAILED,"invalid_decode_frontier");
    for(size_t i=0;i<emitted;++i)if(tokens[i]<0||(uint32_t)tokens[i]>=s->vocab)
        return refuse(e,LIE_BACKEND_FAILED,"invalid_decode_frontier");
    return LIE_OK;
}
lie_status lie_sequence_mtp_counter_delta(uint64_t before_drafted,
    uint64_t before_accepted,uint64_t after_drafted,uint64_t after_accepted,
    uint64_t *drafted_delta,uint64_t *accepted_delta,lie_error *e) {
    if(!drafted_delta||!accepted_delta)
        return refuse(e,LIE_INVALID,"invalid MTP counter destination");
    if(after_drafted<before_drafted||after_accepted<before_accepted)
        return refuse(e,LIE_BACKEND_FAILED,"MTP counters went backwards");
    *drafted_delta=after_drafted-before_drafted;
    *accepted_delta=after_accepted-before_accepted;
    return LIE_OK;
}
void lie_sequence_control_complete_decode(lie_sequence_control *s,bool stopped) {
    s->stopped=stopped;
    s->forced_token=-1;
}

lie_status lie_sequence_check_live_admission(bool plain_ar, bool cancelled,
    lie_error *e) {
    if (!plain_ar)
        return refuse(e, LIE_UNSUPPORTED, "live reuse requires plain AR state");
    if (cancelled)
        return refuse(e, LIE_CANCELLED, "cancelled live state");
    return LIE_OK;
}

lie_status lie_sequence_check_live(bool valid, size_t position,
    const int32_t *physical, size_t physical_count,
    const int32_t *expected, size_t expected_count, lie_error *e) {
    if ((!physical && physical_count) || (!expected && expected_count))
        return refuse(e, LIE_INVALID, "invalid live history");
    if (!valid || position != expected_count ||
        physical_count != expected_count ||
        (expected_count && memcmp(physical, expected,
                                   expected_count * sizeof(*expected))))
        return refuse(e, LIE_BACKEND_FAILED,
                      "resident physical frontier mismatch");
    return LIE_OK;
}

lie_status lie_sequence_check_prefill_options(uint32_t chunk,
    uint32_t reserved, const unsigned char scope[32], lie_error *e) {
    static const unsigned char zero_scope[32]={0};
    if (!scope || !chunk || chunk > reserved ||
        !memcmp(scope, zero_scope, sizeof(zero_scope)))
        return refuse(e, LIE_INVALID, "invalid sequence prefill configuration");
    return LIE_OK;
}

lie_status lie_sequence_check_prefill_setup(const lie_sequence_setup_state *s,
    lie_error *e) {
    if (!s || (s->position && !s->live_configuring) ||
        s->sampling_started || s->stopped || s->prefill_chunk)
        return refuse(e, LIE_INVALID,
                      "prefill configuration must precede inference");
    return LIE_OK;
}

lie_status lie_sequence_check_eos_setup(lie_eos_policy policy,
    const lie_sequence_setup_state *s, lie_error *e) {
    if (!s || (policy != LIE_EOS_STOP && policy != LIE_EOS_IGNORE) ||
        (policy == LIE_EOS_IGNORE && s->constrained) ||
        (s->position && !s->live_configuring) ||
        s->sampling_started || s->stopped)
        return refuse(e, LIE_INVALID,
                      "invalid EOS policy or started sequence");
    return LIE_OK;
}

bool lie_generation_numeric_valid(const lie_generation_options *o) {
    return o && isfinite(o->temperature) && o->temperature >= 0 &&
        o->temperature <= 2 && isfinite(o->top_p) && o->top_p >= 0 &&
        o->top_p <= 1 && o->top_k >= 0 && isfinite(o->min_p) &&
        o->min_p >= 0 && o->min_p <= 1 &&
        isfinite(o->frequency_penalty) && o->frequency_penalty >= -2 &&
        o->frequency_penalty <= 2 && isfinite(o->presence_penalty) &&
        o->presence_penalty >= -2 && o->presence_penalty <= 2 &&
        o->seed >= -1;
}

lie_status lie_sequence_check_generation_setup(const lie_sequence_setup_state *s,
    const lie_generation_options *o, lie_error *e) {
    if (!s || !o || o->abi_version != LIE_GENERATION_ABI ||
        o->struct_bytes != sizeof(*o) ||
        (s->position && !s->live_configuring) ||
        !lie_generation_numeric_valid(o))
        return refuse(e, LIE_INVALID,
                      "invalid generation controls or started sequence");
    return LIE_OK;
}

lie_status lie_sequence_check_constraint_setup(const lie_sequence_setup_state *s,
    bool stop_at_eos, lie_error *e) {
    if (!s || (s->position && !s->live_configuring))
        return refuse(e, LIE_INVALID, "generation already started");
    if (!stop_at_eos)
        return refuse(e, LIE_INVALID,
                      "fixed-budget decode cannot use constraints");
    return LIE_OK;
}

lie_status lie_sequence_check_forced_token_range(int32_t token,
    uint32_t vocabulary, lie_error *e) {
    if (token < 0 || (uint32_t)token >= vocabulary)
        return refuse(e, LIE_INVALID, "forced token frontier unavailable");
    return LIE_OK;
}

lie_status lie_sequence_check_forced_token_frontier(
    const lie_sequence_frontier *s, bool stop_token, lie_error *e) {
    if (!s || stop_token || s->forced_token >= 0 || s->stopped ||
        !s->valid || !s->position || s->position >= s->context)
        return refuse(e, LIE_INVALID, "forced token frontier unavailable");
    return LIE_OK;
}

lie_status lie_sequence_check_source_state(const lie_sequence_setup_state *s,
    bool has_source, lie_error *e) {
    if (!s || (has_source && (s->stopped || s->sampling_started)))
        return refuse(e, LIE_INVALID, "non-prefix state destination");
    return LIE_OK;
}
