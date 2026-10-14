/* SPDX-License-Identifier: MIT */
/* Owner-side steering transitions and policy validation. Admission only
 * prepares a sequence; the core owner applies changes at its frontier. */
#include "worker_internal.h"
#include <math.h>
#include <stdio.h>

static lie_status steering_change_confirm(lie_job *j,
                                          const lie_steering_settings *settings,
                                          const char *mismatch, lie_error *e) {
    lie_status rc=lie_sequence_change_steering(j->sequence,settings,e);
    if(rc==LIE_OK&&lie_worker_steering_refresh(j,e)!=LIE_OK)
        rc=LIE_BACKEND_FAILED;
    if(rc==LIE_OK&&
       (j->steering.policy.settings.ffn!=settings->ffn||
        j->steering.policy.settings.attention!=settings->attention)){
        rc=LIE_BACKEND_FAILED;
        if(e)snprintf(e->message,sizeof(e->message),"%s",mismatch);
    }
    return rc;
}

lie_status lie_core_steering_apply(lie_job *j,lie_error *e){
    if(!j->owner->steering_path)return LIE_OK;
    pthread_mutex_lock(&j->gate);bool pending=j->steering.pending;
    lie_steering_settings settings=j->steering.requested;uint64_t ticket=j->steering.submitted;
    pthread_mutex_unlock(&j->gate);if(!pending)return LIE_OK;
    lie_status rc=steering_change_confirm(j,&settings,
        "steering change did not confirm requested scales",e);
    pthread_mutex_lock(&j->gate);
    j->steering.pending=false;j->steering.completed=ticket;j->steering.status=rc;
    if(rc==LIE_OK)j->steering.applied_position=j->position;
    snprintf(j->steering.error,sizeof(j->steering.error),"%s",rc!=LIE_OK&&e?e->message:"");
    pthread_mutex_unlock(&j->gate);
    lie_worker_signal_fd(j->owner->notice);lie_worker_signal_fd(lie_flow_fd(j->flow,LIE_FLOW_OUTPUT_READY));
    /* Pure refusal leaves this job usable. A mutating provider failure is
     * fatal to the shared model and is propagated to the owner below. */
    return rc==LIE_BACKEND_FAILED?rc:LIE_OK;
}
/* Existing owner only. A plan is fixed before publication; no client polling
 * decides where a change occurs, and no speculative burst may cross it. */
lie_status lie_core_steering_schedule_apply(lie_job *j,lie_error *e){
    uint64_t boundary=lie_worker_steering_boundary(j);
    if(boundary>j->position)return LIE_OK;
    if(boundary<j->position){
      if(e)snprintf(e->message,sizeof(e->message),"steering schedule boundary %llu crossed at %u",(unsigned long long)boundary,j->position);
      return LIE_BACKEND_FAILED;
    }
    size_t index=j->schedule->completed;
    lie_status rc=steering_change_confirm(j,
        &j->schedule->steps[index].settings,
        "steering schedule did not confirm requested scales",e);
    pthread_mutex_lock(&j->gate);
    j->schedule->results[index]=(lie_steering_step_result){true,rc==LIE_OK,rc,j->position};
    ++j->schedule->completed;if(rc==LIE_OK)++j->schedule->applied;
    pthread_mutex_unlock(&j->gate);
    lie_worker_signal_fd(j->owner->notice);
    return rc;
}
bool lie_core_steering_settings_valid(const lie_steering_settings *s){
    return s&&s->abi_version==LIE_STEERING_POLICY_ABI&&s->struct_bytes==sizeof(*s)&&
           isfinite(s->ffn)&&fabsf(s->ffn)<=100&&isfinite(s->attention)&&fabsf(s->attention)<=100;
}
