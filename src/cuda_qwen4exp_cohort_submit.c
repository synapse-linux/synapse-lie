/* SPDX-License-Identifier: MIT */
/* One ordered CUDA submission and shared completion seal for a Q2 cohort. */
#include "lie/cuda_qwen4exp_state.h"
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int span(const void *p,size_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return at&&!(at%alignment)&&bytes<=UINTPTR_MAX-at;
}
static int overlap(const void *a,size_t an,const void *b,size_t bn) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    if(!an||!bn)return 0;
    if(!x||!y||an>UINTPTR_MAX-x||bn>UINTPTR_MAX-y)return 1;
    return x<y+bn&&y<x+an;
}

static lie_status seal_cancelled(lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    const lie_error *original_error,lie_error *e) {
    lie_error cleanup_error={0};
    lie_status cleanup=LIE_OK;
    for(uint32_t i=0;i<count;++i) {
        lie_error one={0};
        lie_status s=lie_cuda_qwen_state_seal(states[i],tickets[i],
            (lie_cuda_span){0},&one);
        if(s!=LIE_OK&&cleanup==LIE_OK) {cleanup=s;cleanup_error=one;}
    }
    if(cleanup!=LIE_OK) {if(e)*e=cleanup_error;return cleanup;}
    if(e&&original_error)*e=*original_error;
    return LIE_OK;
}

static lie_status submit_cohort_internal(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    lie_cuda_gdn_cycle *cycle,lie_pending_rows_ticket pending,
    uint32_t enqueue_model,lie_error *e) {
    if(!compute||!states||!tickets||count<2u||
       count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||!cycle||
       !pending.owner||!pending.generation||
       (uintptr_t)compute%_Alignof(lie_cuda_qwen4exp_compute_args)||
       compute->abi_version!=LIE_CUDA_QWEN4EXP_COMPUTE_ABI||
       compute->struct_bytes!=sizeof(*compute)||!compute->model||
       compute->decoder.abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
       compute->decoder.struct_bytes!=sizeof(compute->decoder)||
       !compute->decoder.ple_cohort||
       compute->decoder.ple!=&compute->decoder.ple_cohort->layer||
       compute->decoder.ple_cohort->segment_count!=count||
       !compute->decoder.rows||!compute->decoder.layers||
       compute->decoder.layer_count!=LIE_QWEN4EXP_Q2_LAYERS||
       !compute->embedding.stream||!compute->completion_status.data||
       compute->completion_status.bytes!=sizeof(uint32_t)||
       (uintptr_t)compute->completion_status.data%_Alignof(uint32_t)||
       overlap(compute,sizeof(*compute),compute->completion_status.data,
           compute->completion_status.bytes))
        return fail(e,LIE_INVALID,"Invalid bound Qwen4Exp cohort submit arguments");
    const size_t states_bytes=(size_t)count*sizeof(*states);
    const size_t tickets_bytes=(size_t)count*sizeof(*tickets);
    if(!span(states,states_bytes,_Alignof(lie_cuda_qwen_state *))||
       !span(tickets,tickets_bytes,_Alignof(lie_cuda_qwen_state_ticket))||
       overlap(states,states_bytes,tickets,tickets_bytes)||
       overlap(compute,sizeof(*compute),states,states_bytes)||
       overlap(compute,sizeof(*compute),tickets,tickets_bytes)||
       overlap(compute->completion_status.data,compute->completion_status.bytes,
           states,states_bytes)||
       overlap(compute->completion_status.data,compute->completion_status.bytes,
           tickets,tickets_bytes))
        return fail(e,LIE_INVALID,"Invalid or aliased Qwen4Exp cohort submit metadata");
    uint32_t rows=0;
    for(uint32_t i=0;i<count;++i) {
        if(!states[i]||tickets[i].owner!=states[i]||!tickets[i].generation)
            return fail(e,LIE_INVALID,"Qwen4Exp cohort submit has a stale State ticket");
        for(uint32_t prior=0;prior<i;++prior)if(states[prior]==states[i])
            return fail(e,LIE_INVALID,"Qwen4Exp cohort submit repeats a State owner");
        lie_cuda_qwen_state_status status;
        lie_status s=lie_cuda_qwen_state_snapshot(states[i],&status,e);
        if(s!=LIE_OK)return s;
        lie_cuda_qwen_state_view view;
        s=lie_cuda_qwen_state_borrow(states[i],&view,e);if(s!=LIE_OK)return s;
        if(status.phase!=LIE_QWEN_STATE_ACTIVE||
           status.generation!=tickets[i].generation||!status.rows||
           status.rows>UINT32_MAX-rows||view.stream!=compute->embedding.stream||
           view.rows!=status.rows||view.current!=status.current)
            return fail(e,LIE_INVALID,"Qwen4Exp cohort State changed before forward submit");
        rows+=status.rows;
    }
    if(rows!=compute->decoder.rows)
        return fail(e,LIE_INVALID,"Qwen4Exp cohort submit row count differs from bound graph");

    lie_status s=LIE_OK;
    if(enqueue_model) {
        s=lie_cuda_qwen4exp_compute_enqueue(compute,e);
        if(s!=LIE_OK) {
            lie_error original={0};if(e)original=*e;
            lie_error abort_error={0};
            lie_status aborted=lie_cuda_gdn_cycle_abort(cycle,pending,&abort_error);
            if(e)*e=original;
            lie_status sealed=seal_cancelled(states,tickets,count,&original,e);
            if(sealed!=LIE_OK)return sealed;
            if(aborted!=LIE_OK) {if(e)*e=abort_error;return aborted;}
            if(e)*e=original;
            return s;
        }
    }
    s=lie_cuda_gdn_cycle_seal(cycle,pending,compute->completion_status,
        LIE_PENDING_EXECUTED,e);
    if(s!=LIE_OK) {
        lie_error original={0};if(e)original=*e;
        lie_error abort_error={0};
        lie_status aborted=lie_cuda_gdn_cycle_abort(cycle,pending,&abort_error);
        if(e)*e=original;
        lie_status sealed=seal_cancelled(states,tickets,count,&original,e);
        if(sealed!=LIE_OK)return sealed;
        if(aborted!=LIE_OK) {if(e)*e=abort_error;return aborted;}
        if(e)*e=original;
        return s;
    }
    lie_status first=LIE_OK;lie_error first_error={0};
    for(uint32_t i=0;i<count;++i) {
        lie_error one={0};
        s=lie_cuda_qwen_state_seal(states[i],tickets[i],
            compute->completion_status,&one);
        if(s!=LIE_OK&&first==LIE_OK) {first=s;first_error=one;}
    }
    if(first!=LIE_OK&&e)*e=first_error;
    return first;
}

lie_status lie_cuda_qwen4exp_compute_submit_cohort(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    lie_cuda_gdn_cycle *cycle,lie_pending_rows_ticket pending,lie_error *e) {
    return submit_cohort_internal(compute,states,tickets,count,cycle,pending,1u,e);
}

lie_status lie_cuda_qwen4exp_compute_seal_cohort(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    lie_cuda_gdn_cycle *cycle,lie_pending_rows_ticket pending,lie_error *e) {
    return submit_cohort_internal(compute,states,tickets,count,cycle,pending,0u,e);
}

lie_status lie_cuda_qwen4exp_compute_poll_cohort(
    lie_cuda_gdn_cycle *cycle,lie_pending_rows_ticket pending,
    lie_cuda_qwen_state *const *states,const lie_cuda_qwen_state_ticket *tickets,
    uint32_t count,uint32_t *ready,lie_error *e) {
    if(!cycle||!pending.owner||!pending.generation||!states||!tickets||
       count<2u||count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||!ready||
       !span(ready,sizeof(*ready),_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp cohort completion poll arguments");
    size_t states_bytes=(size_t)count*sizeof(*states);
    size_t tickets_bytes=(size_t)count*sizeof(*tickets);
    if(!span(states,states_bytes,_Alignof(lie_cuda_qwen_state *))||
       !span(tickets,tickets_bytes,_Alignof(lie_cuda_qwen_state_ticket))||
       overlap(states,states_bytes,tickets,tickets_bytes)||
       overlap(ready,sizeof(*ready),states,states_bytes)||
       overlap(ready,sizeof(*ready),tickets,tickets_bytes))
        return fail(e,LIE_INVALID,"Invalid or aliased Qwen4Exp cohort poll metadata");
    *ready=0;
    lie_status first=LIE_OK;lie_error first_error={0};
    uint8_t eligible[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS]={0};
    uint32_t all_valid=1u;
    for(uint32_t i=0;i<count;++i) {
        if(!states[i]||tickets[i].owner!=states[i]||!tickets[i].generation) {
            if(first==LIE_OK)first=fail(&first_error,LIE_INVALID,
                "Qwen4Exp cohort poll has a stale State ticket");
            all_valid=0;continue;
        }
        uint32_t duplicate=0;
        for(uint32_t prior=0;prior<i;++prior)if(states[prior]==states[i])duplicate=1u;
        if(duplicate) {
            if(first==LIE_OK)first=fail(&first_error,LIE_INVALID,
                "Qwen4Exp cohort poll repeats a State owner");
            all_valid=0;continue;
        }
        eligible[i]=1u;
        lie_cuda_qwen_state_status status;lie_error snapshot_error={0};
        lie_status s=lie_cuda_qwen_state_snapshot(states[i],&status,&snapshot_error);
        if(s!=LIE_OK) {
            if(first==LIE_OK) {first=s;first_error=snapshot_error;}
            all_valid=0;
        } else if(status.generation!=tickets[i].generation||
           !(status.phase==LIE_QWEN_STATE_SEALED||status.phase==LIE_QWEN_STATE_READY)) {
            if(first==LIE_OK)first=fail(&first_error,LIE_INVALID,
                "Qwen4Exp cohort State has no sealed completion");
            all_valid=0;
        }
    }
    uint32_t cycle_done=0;
    lie_error cycle_error={0};
    lie_status s=lie_cuda_gdn_cycle_poll(cycle,pending,&cycle_done,&cycle_error);
    if(s!=LIE_OK&&first==LIE_OK) {first=s;first_error=cycle_error;}
    uint32_t all_done=cycle_done&&all_valid;
    for(uint32_t i=0;i<count;++i) {
        if(!eligible[i])continue;
        uint32_t state_done=0;lie_error state_error={0};
        s=lie_cuda_qwen_state_poll(states[i],tickets[i],&state_done,&state_error);
        if(s!=LIE_OK&&first==LIE_OK) {first=s;first_error=state_error;}
        if(!state_done)all_done=0;
        else {
            lie_cuda_qwen_state_status status;
            lie_error snapshot_error={0};
            s=lie_cuda_qwen_state_snapshot(states[i],&status,&snapshot_error);
            if(s!=LIE_OK) {
                all_done=0;
                if(first==LIE_OK) {first=s;first_error=snapshot_error;}
            } else if(status.phase!=LIE_QWEN_STATE_READY) {
                all_done=0;
                if(first==LIE_OK) {
                    first=fail(&first_error,LIE_BACKEND_FAILED,
                        "Qwen4Exp cohort State event retired outside READY");
                }
            }
        }
    }
    *ready=all_done;
    if(first!=LIE_OK&&e)*e=first_error;
    return first;
}

static lie_status abort_accept(lie_cuda_gdn_cycle *cycle,
    lie_pending_rows_ticket pending,lie_status original,
    const lie_error *original_error,lie_error *e) {
    lie_error abort_error={0};
    lie_status s=lie_cuda_gdn_cycle_abort(cycle,pending,&abort_error);
    if(s!=LIE_OK) {if(e)*e=abort_error;return s;}
    if(e&&original_error)*e=*original_error;
    return original;
}

lie_status lie_cuda_qwen4exp_compute_accept_cohort(
    lie_cuda_gdn_cycle *cycle,lie_pending_rows_ticket pending,
    lie_cuda_qwen_state *const *states,const lie_cuda_qwen_state_ticket *tickets,
    uint32_t count,const int32_t *kept_rows,lie_cuda_span completion_status,
    lie_error *e) {
    if(!cycle||!pending.owner||!pending.generation||!states||!tickets||
       count<2u||count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||!kept_rows||
       !completion_status.data||completion_status.bytes!=sizeof(uint32_t)||
       (uintptr_t)completion_status.data%_Alignof(uint32_t))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp cohort acceptance arguments");
    size_t states_bytes=(size_t)count*sizeof(*states);
    size_t tickets_bytes=(size_t)count*sizeof(*tickets);
    size_t kept_bytes=(size_t)count*sizeof(*kept_rows);
    if(!span(states,states_bytes,_Alignof(lie_cuda_qwen_state *))||
       !span(tickets,tickets_bytes,_Alignof(lie_cuda_qwen_state_ticket))||
       !span(kept_rows,kept_bytes,_Alignof(int32_t))||
       overlap(states,states_bytes,tickets,tickets_bytes)||
       overlap(kept_rows,kept_bytes,states,states_bytes)||
       overlap(kept_rows,kept_bytes,tickets,tickets_bytes)||
       overlap(completion_status.data,completion_status.bytes,states,states_bytes)||
       overlap(completion_status.data,completion_status.bytes,tickets,tickets_bytes)||
       overlap(completion_status.data,completion_status.bytes,kept_rows,kept_bytes))
        return fail(e,LIE_INVALID,"Invalid or aliased Qwen4Exp cohort acceptance buffers");
    for(uint32_t i=0;i<count;++i) {
        if(!states[i]||tickets[i].owner!=states[i]||!tickets[i].generation)
            return fail(e,LIE_INVALID,"Qwen4Exp cohort acceptance has a stale State ticket");
        for(uint32_t prior=0;prior<i;++prior)if(states[prior]==states[i])
            return fail(e,LIE_INVALID,"Qwen4Exp cohort acceptance repeats a State owner");
        lie_cuda_qwen_state_status status;
        lie_status s=lie_cuda_qwen_state_snapshot(states[i],&status,e);
        if(s!=LIE_OK)return s;
        if(status.phase!=LIE_QWEN_STATE_READY||
           status.generation!=tickets[i].generation||!status.rows||
           status.cancelled||status.numerical_status)
            return fail(e,status.cancelled?LIE_CANCELLED:LIE_BACKEND_FAILED,
                "Qwen4Exp cohort cannot accept a cancelled or invalid State");
        if(kept_rows[i]<=0||(uint32_t)kept_rows[i]!=status.rows)
            return fail(e,LIE_INVALID,"Qwen4Exp cohort acceptance must retain each complete State window");
    }
    lie_cuda_gdn_cycle_commit commit={0};
    lie_status s=lie_cuda_gdn_cycle_accept_begin(cycle,pending,kept_rows,count,
        &commit,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_cycle_accept_convolution(cycle,pending,e);
    if(s!=LIE_OK) {
        lie_error original={0};if(e)original=*e;
        return abort_accept(cycle,pending,s,&original,e);
    }
    if(!lie_cuda_gdn_cycle_paired(cycle)) {
        lie_status first=LIE_OK;lie_error first_error={0};
        for(uint32_t i=0;i<count;++i) {
            lie_error one={0};
            s=lie_cuda_qwen_state_resolve(states[i],tickets[i],1u,&one);
            if(s!=LIE_OK&&first==LIE_OK) {first=s;first_error=one;}
        }
        if(first!=LIE_OK)return abort_accept(cycle,pending,first,&first_error,e);
    }
    s=lie_cuda_gdn_cycle_accept_seal(cycle,pending,completion_status,e);
    if(s!=LIE_OK) {
        lie_error original={0};if(e)original=*e;
        return abort_accept(cycle,pending,s,&original,e);
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_compute_poll_accept_cohort(
    lie_cuda_gdn_cycle *cycle,lie_pending_rows_ticket pending,
    lie_cuda_qwen_state *const *states,const lie_cuda_qwen_state_ticket *tickets,
    uint32_t count,uint32_t *ready,lie_error *e) {
    if(!cycle||!pending.owner||!pending.generation||!states||!tickets||
       count<2u||count>LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS||!ready||
       !span(ready,sizeof(*ready),_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp cohort acceptance poll arguments");
    size_t states_bytes=(size_t)count*sizeof(*states);
    size_t tickets_bytes=(size_t)count*sizeof(*tickets);
    if(!span(states,states_bytes,_Alignof(lie_cuda_qwen_state *))||
       !span(tickets,tickets_bytes,_Alignof(lie_cuda_qwen_state_ticket))||
       overlap(states,states_bytes,tickets,tickets_bytes)||
       overlap(ready,sizeof(*ready),states,states_bytes)||
       overlap(ready,sizeof(*ready),tickets,tickets_bytes))
        return fail(e,LIE_INVALID,"Invalid or aliased Qwen4Exp acceptance poll metadata");
    const unsigned paired=lie_cuda_gdn_cycle_paired(cycle);
    lie_cuda_qwen_state_status before[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS]={{0}};
    uint8_t eligible[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS]={0};
    uint8_t synchronous[LIE_CUDA_QWEN4EXP_COHORT_MAX_SLOTS]={0};
    uint32_t all_valid=1u;lie_status first=LIE_OK;lie_error first_error={0};
    for(uint32_t i=0;i<count;++i) {
        if(!states[i]||tickets[i].owner!=states[i]||!tickets[i].generation) {
            if(first==LIE_OK)first=fail(&first_error,LIE_INVALID,
                "Qwen4Exp acceptance poll has a stale State ticket");
            all_valid=0u;continue;
        }
        uint32_t duplicate=0u;
        for(uint32_t prior=0;prior<i;++prior)if(states[prior]==states[i])duplicate=1u;
        if(duplicate) {
            if(first==LIE_OK)first=fail(&first_error,LIE_INVALID,
                "Qwen4Exp acceptance poll repeats a State owner");
            all_valid=0u;continue;
        }
        eligible[i]=1u;
        lie_error snapshot_error={0};
        lie_status s=lie_cuda_qwen_state_snapshot(states[i],&before[i],&snapshot_error);
        if(s!=LIE_OK) {
            if(first==LIE_OK) {first=s;first_error=snapshot_error;}
            all_valid=0u;continue;
        }
        if(before[i].generation!=tickets[i].generation||
           !(before[i].phase==LIE_QWEN_STATE_IDLE||
             before[i].phase==LIE_QWEN_STATE_COMMITTING||
             (paired&&before[i].phase==LIE_QWEN_STATE_READY))) {
            if(first==LIE_OK)first=fail(&first_error,LIE_INVALID,
                "Qwen4Exp cohort State has no admitted acceptance commit");
            all_valid=0u;
            if(paired)eligible[i]=0u;
        } else synchronous[i]=(uint8_t)(before[i].phase==LIE_QWEN_STATE_IDLE);
        if(paired&&before[i].phase==LIE_QWEN_STATE_READY&&
           (before[i].cancelled||before[i].numerical_status||before[i].holds)) {
            all_valid=0u;
            if(first==LIE_OK)first=fail(&first_error,before[i].cancelled?
                LIE_CANCELLED:LIE_BACKEND_FAILED,"Qwen4Exp cohort State is not ready to publish");
        }
    }
    *ready=0;
    uint32_t cycle_done=0;lie_error cycle_error={0};
    lie_status s=lie_cuda_gdn_cycle_accept_poll(cycle,pending,&cycle_done,&cycle_error);
    if(s!=LIE_OK&&first==LIE_OK) {first=s;first_error=cycle_error;}
    if(paired&&!cycle_done) {
        if(first!=LIE_OK&&e)*e=first_error;
        return first;
    }
    const uint32_t publish=all_valid&&s==LIE_OK;
    uint32_t all_done=cycle_done&&all_valid;
    for(uint32_t i=0;i<count;++i) {
        if(!eligible[i]||synchronous[i])continue;
        uint32_t state_done=0;lie_error state_error={0};
        if(paired&&before[i].phase==LIE_QWEN_STATE_READY) {
            s=lie_cuda_qwen_state_resolve(states[i],tickets[i],publish,&state_error);
            if(s!=LIE_OK) {
                if(first==LIE_OK) {first=s;first_error=state_error;}
                all_done=0u;continue;
            }
            lie_cuda_qwen_state_status after;
            s=lie_cuda_qwen_state_snapshot(states[i],&after,&state_error);
            if(s!=LIE_OK) {
                if(first==LIE_OK) {first=s;first_error=state_error;}
                all_done=0u;continue;
            }
            if(after.phase==LIE_QWEN_STATE_IDLE)continue;
        }
        s=lie_cuda_qwen_state_poll(states[i],tickets[i],&state_done,&state_error);
        if(s!=LIE_OK&&first==LIE_OK) {first=s;first_error=state_error;}
        if(!state_done)all_done=0;
        else {
            lie_cuda_qwen_state_status after;lie_error snapshot_error={0};
            s=lie_cuda_qwen_state_snapshot(states[i],&after,&snapshot_error);
            if(s!=LIE_OK) {
                all_done=0;
                if(first==LIE_OK) {first=s;first_error=snapshot_error;}
            } else if(after.phase!=LIE_QWEN_STATE_IDLE) {
                all_done=0;
                if(first==LIE_OK)first=fail(&first_error,LIE_BACKEND_FAILED,
                    "Qwen4Exp State acceptance event retired outside IDLE");
            }
        }
    }
    *ready=paired&&first!=LIE_OK?cycle_done:all_done;
    if(first!=LIE_OK&&e)*e=first_error;
    return first;
}
