/* SPDX-License-Identifier: MIT */
#include "token_loop_wire.h"

const char *lie_http_loop_mode_name(lie_loop_mode mode){
    return mode==LIE_LOOP_OFF?"off":mode==LIE_LOOP_STOP?"stop":"report";
}
json_object *lie_http_loop_info_json(const lie_loop_info *i){
    if(!i||i->abi_version!=LIE_TOKEN_LOOP_INFO_ABI||i->struct_bytes!=sizeof(*i))return NULL;
    json_object *j=json_object_new_object(),*policy=json_object_new_object(),*last=NULL;
    json_object_object_add(j,"scope",json_object_new_string("exact consecutive accepted output token IDs; suspected repetition, not a correctness verdict"));
    json_object_object_add(policy,"mode",json_object_new_string(lie_http_loop_mode_name(i->policy.mode)));
    json_object_object_add(policy,"max_period",json_object_new_int64(i->policy.max_period));
    json_object_object_add(policy,"min_repetitions",json_object_new_int64(i->policy.min_repetitions));
    json_object_object_add(policy,"min_tokens",json_object_new_int64(i->policy.min_tokens));
    json_object_object_add(j,"policy",policy);
#define LOOP_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(i->name))
    LOOP_FIELD(observed_tokens);LOOP_FIELD(detected_jobs);LOOP_FIELD(episodes);
    LOOP_FIELD(stopped_jobs);LOOP_FIELD(reasoning_episodes);LOOP_FIELD(answer_episodes);
#undef LOOP_FIELD
    if(i->episodes){
        last=json_object_new_object();
        json_object_object_add(last,"job_id",json_object_new_uint64(i->last_job_id));
        json_object_object_add(last,"mode",json_object_new_string(lie_http_loop_mode_name(i->last_mode)));
        json_object_object_add(last,"phase",json_object_new_string(i->last.reasoning?"reasoning":"answer"));
#define LOOP_LAST(name) json_object_object_add(last,#name,json_object_new_uint64(i->last.name))
        LOOP_LAST(start_offset);LOOP_LAST(detected_at);LOOP_LAST(end_offset);
        LOOP_LAST(period_tokens);LOOP_LAST(repetitions);
#undef LOOP_LAST
        json_object_object_add(last,"active_suffix",json_object_new_boolean(i->last.active));
        json_object_object_add(last,"job_retired",json_object_new_boolean(i->last_job_retired));
        json_object_object_add(last,"live_active_suffix",json_object_new_boolean(i->last.active&&!i->last_job_retired));
        json_object_object_add(last,"stopped",json_object_new_boolean(i->last.stopped));
    }
    json_object_object_add(j,"last",last);return j;
}
