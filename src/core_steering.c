/* SPDX-License-Identifier: MIT */
/* Owner-side steering transitions and policy validation. Admission only
 * prepares a sequence; the core owner applies changes at its frontier. */
#include "worker_internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static lie_status steering_change_confirm(lie_job *j,
                                          const lie_steering_settings *settings,
                                          const char *mismatch, lie_error *e) {
    lie_status rc=lie_sequence_change_steering(j->sequence,settings,e);
    if(rc==LIE_OK&&lie_core_steering_refresh(j,e)!=LIE_OK)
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
    uint64_t boundary=lie_core_steering_boundary(j);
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

lie_status lie_job_change_steering(lie_job *j,const lie_steering_settings *settings,uint64_t *ticket,lie_error *e){
    if(!j||!ticket||!lie_core_steering_settings_valid(settings)){
        if(e)snprintf(e->message,sizeof(e->message),"invalid job steering scales");
        return LIE_INVALID;
    }
    lie_core *w=j->owner;lie_status rc=LIE_OK;
    pthread_mutex_lock(&j->gate);
    if(!w->steering_path)rc=LIE_UNSUPPORTED;
    else if(j->info.retired||j->info.finish!=LIE_FINISH_NONE||atomic_load(&j->cancel)||atomic_load(&w->stop))rc=LIE_CANCELLED;
    else if(j->schedule)rc=LIE_INVALID;
    else if(j->steering.pending||j->steering.submitted==UINT64_MAX)rc=LIE_RESOURCE_LIMIT;
    if(rc==LIE_OK){
        j->steering.requested=*settings;
        if(j->steering.requested.ffn==0)j->steering.requested.ffn=0;
        if(j->steering.requested.attention==0)j->steering.requested.attention=0;
        j->steering.pending=true;*ticket=++j->steering.submitted;
    }
    pthread_mutex_unlock(&j->gate);
    if(rc==LIE_OK)lie_worker_signal_fd(w->wake);
    else if(e)snprintf(e->message,sizeof(e->message),"job steering change refused (%d)",rc);
    return rc;
}

/* Existing inference owner only. Never compose a new policy with an already
 * composed scope. Refresh after every retained call, even when the boundary
 * settings repeat: the first call under a changed scale adds a history epoch. */
lie_status lie_core_steering_refresh(lie_job *j,lie_error *e){
    if(!j->owner->steering_path)return LIE_OK;
    lie_steering_policy_info policy={.abi_version=LIE_STEERING_POLICY_ABI,.struct_bytes=sizeof(policy)};
    unsigned char combined[32];lie_status rc=lie_sequence_steering_info(j->sequence,&policy,e);
    if(rc==LIE_OK&&policy.completed_positions!=j->position){
        rc=LIE_BACKEND_FAILED;if(e)snprintf(e->message,sizeof(e->message),"job and steering retained frontiers diverged");
    }
    if(rc==LIE_OK)rc=lie_sequence_steering_cache_scope(j->sequence,j->semantic_scope,combined,e);
    if(rc==LIE_OK){
        memcpy(j->cache_scope,combined,32);
        pthread_mutex_lock(&j->gate);j->steering.policy_ready=true;j->steering.policy=policy;
        memcpy(j->steering.semantic_scope,j->semantic_scope,32);memcpy(j->steering.combined_scope,combined,32);
        pthread_mutex_unlock(&j->gate);
    }
    return rc;
}

uint64_t lie_core_steering_boundary(const lie_job *j){
    return j->schedule&&j->schedule->completed<j->schedule->count?
           j->schedule->steps[j->schedule->completed].position:UINT64_MAX;
}
