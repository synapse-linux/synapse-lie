/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "lie/core.h"
#include "lie/inference.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>

lie_flow *lie_job_flow(lie_job *j) {
    if(!j||j->output_mode==2)return NULL;
    j->output_mode=1;return j->flow;
}
static bool semantic_mode(lie_job *j) {
    if(!j||j->output_mode==1)return false;
    if(!j->events){lie_job_info info;lie_job_snapshot(j,&info);
        j->events=lie_event_stream_create(j,j->flow,&j->request,info.max_decode_output_tokens,j->output_identity,&j->reasoning_format);}
    if(!j->events)return false;
    j->output_mode=2;atomic_store(&j->semantic_active,true);return true;
}
int lie_job_event_fd(lie_job *j){return semantic_mode(j)?lie_flow_fd(j->flow,LIE_FLOW_OUTPUT_READY):-1;}
lie_flow_status lie_job_event_drain(lie_job *j){return semantic_mode(j)?lie_flow_drain(j->flow,LIE_FLOW_OUTPUT_READY):LIE_FLOW_INVALID;}
lie_flow_status lie_job_event_request(lie_job *j,uint64_t n){return semantic_mode(j)?lie_flow_request(j->flow,n):LIE_FLOW_INVALID;}
lie_flow_status lie_job_event_next(lie_job *j,lie_event *e){
    if(!semantic_mode(j))return LIE_FLOW_INVALID;
    lie_flow_status rc=lie_event_stream_next(j->events,e);
    if(rc==LIE_FLOW_OK&&e->kind==LIE_EVENT_TURN_END)atomic_store(&j->semantic_done,true);
    return rc;
}
lie_flow_status lie_job_event_release(lie_job *j,lie_event_ticket t){return semantic_mode(j)?lie_event_stream_release(j->events,t):LIE_FLOW_INVALID;}
bool lie_job_semantic_cancelled(lie_job *j){return atomic_load(&j->cancel);}
void lie_job_semantic_result(lie_job *j,unsigned calls,const char *error){
    pthread_mutex_lock(&j->gate);
    bool first=!j->info.semantic_checked;
    if(first){j->info.semantic_checked=true;j->info.tool_calls=calls;
        if(error){j->info.output_invalid=true;j->info.finish=LIE_FINISH_INVALID;snprintf(j->info.error,256,"%s",error);}}
    pthread_mutex_unlock(&j->gate);
    if(first&&error){pthread_mutex_lock(&j->owner->gate);++j->owner->info.output_validation_errors;pthread_mutex_unlock(&j->owner->gate);}
}
