/* SPDX-License-Identifier: MIT */
/* Shared forward enqueue, GDN seal and per-State completion frontier. */
#include "lie/cuda_qwen4exp_state.h"
#include <assert.h>
#include <string.h>

struct lie_cuda_qwen_state {
    lie_cuda_qwen_state_status status;
    lie_cuda_qwen_state_view view;
};
struct lie_cuda_gdn_cycle { uint32_t marker; };

static struct lie_cuda_qwen_state state_storage[2];
static struct lie_cuda_gdn_cycle cycle={9u};
static int stream;
static uint32_t completion_word;
static lie_cuda_qwen4exp_ple_cohort_args ple_cohort;
static lie_cuda_qwen4exp_decoder_layer layers[LIE_QWEN4EXP_Q2_LAYERS];
static lie_cuda_qwen4exp_compute_args compute;
static lie_pending_rows_ticket pending_ticket;
static lie_status enqueue_status=LIE_OK,cycle_seal_status=LIE_OK,abort_status=LIE_OK;
static lie_status state_seal_status[2]={LIE_OK,LIE_OK};
static lie_status cycle_poll_status=LIE_OK,state_poll_status[2]={LIE_OK,LIE_OK};
static lie_status accept_begin_status=LIE_OK,accept_convolution_status=LIE_OK,
    accept_seal_status=LIE_OK,accept_poll_status=LIE_OK,
    state_resolve_status[2]={LIE_OK,LIE_OK};
static uint32_t cycle_done,state_done[2],cycle_poll_calls,state_poll_calls;
static uint32_t accept_poll_done,accept_poll_calls,resolve_async;
static uint32_t paired_cycle,discarded_states;
static uint32_t enqueue_calls,cycle_seal_calls,abort_calls,state_seal_calls;
static uint32_t cancel_seals,completed_seals;
static uint32_t accept_begin_calls,accept_convolution_calls,accept_seal_calls,
    state_resolve_calls,sequence_count,sequence[8],accepted_rows[2];

lie_status lie_cuda_qwen4exp_compute_enqueue(
    const lie_cuda_qwen4exp_compute_args *args,lie_error *e) {
    (void)e;assert(args==&compute);++enqueue_calls;return enqueue_status;
}
lie_status lie_cuda_gdn_cycle_seal(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,lie_cuda_span status,uint32_t outcome,lie_error *e) {
    (void)e;assert(owner==&cycle&&ticket.owner==pending_ticket.owner&&
        ticket.generation==pending_ticket.generation&&status.data==&completion_word&&
        status.bytes==sizeof(completion_word)&&outcome==LIE_PENDING_EXECUTED);
    ++cycle_seal_calls;return cycle_seal_status;
}
lie_status lie_cuda_gdn_cycle_abort(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,lie_error *e) {
    (void)e;assert(owner==&cycle&&ticket.owner==pending_ticket.owner&&
    ticket.generation==pending_ticket.generation);++abort_calls;return abort_status;
}
lie_status lie_cuda_gdn_cycle_poll(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,uint32_t *done,lie_error *e) {
    (void)e;assert(owner==&cycle&&ticket.owner==pending_ticket.owner&&
        ticket.generation==pending_ticket.generation&&done);
    ++cycle_poll_calls;*done=cycle_done;return cycle_poll_status;
}
lie_status lie_cuda_gdn_cycle_accept_begin(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,const int32_t *kept,uint32_t count,
    lie_cuda_gdn_cycle_commit *out,lie_error *e) {
    (void)e;assert(owner==&cycle&&ticket.owner==pending_ticket.owner&&
        ticket.generation==pending_ticket.generation&&count==2u&&out);
    ++accept_begin_calls;sequence[sequence_count++]=1u;
    accepted_rows[0]=(uint32_t)kept[0];accepted_rows[1]=(uint32_t)kept[1];
    if(accept_begin_status==LIE_OK)*out=(lie_cuda_gdn_cycle_commit){.streams=2u,.rows=3u};
    return accept_begin_status;
}
lie_status lie_cuda_gdn_cycle_accept_convolution(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,lie_error *e) {
    (void)e;assert(owner==&cycle&&ticket.owner==pending_ticket.owner);
    ++accept_convolution_calls;sequence[sequence_count++]=2u;
    return accept_convolution_status;
}
lie_status lie_cuda_gdn_cycle_accept_seal(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,lie_cuda_span status,lie_error *e) {
    (void)e;assert(owner==&cycle&&ticket.owner==pending_ticket.owner&&
        status.data==&completion_word&&status.bytes==sizeof(completion_word));
    ++accept_seal_calls;sequence[sequence_count++]=5u;return accept_seal_status;
}
lie_status lie_cuda_gdn_cycle_accept_poll(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,uint32_t *done,lie_error *e) {
    (void)e;assert(owner==&cycle&&ticket.owner==pending_ticket.owner&&done);
    ++accept_poll_calls;*done=accept_poll_done;return accept_poll_status;
}
int lie_cuda_gdn_cycle_paired(const lie_cuda_gdn_cycle *owner) {
    assert(owner==&cycle);
    return paired_cycle!=0u;
}
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_status *out,lie_error *e) {
    (void)e;if(!state||!out)return LIE_INVALID;*out=state->status;return LIE_OK;
}
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_view *out,lie_error *e) {
    (void)e;if(!state||!out)return LIE_INVALID;*out=state->view;return LIE_OK;
}
lie_status lie_cuda_qwen_state_poll(lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,uint32_t *done,lie_error *e) {
    (void)e;assert(state&&ticket.owner==state&&done);
    uint32_t slot=state==&state_storage[0]?0u:1u;
    ++state_poll_calls;*done=state_done[slot];
    if(state_poll_status[slot]!=LIE_OK)return state_poll_status[slot];
    if(*done) {
        if(state->status.phase==LIE_QWEN_STATE_COMMITTING) {
            state->status.phase=LIE_QWEN_STATE_IDLE;state->status.rows=0u;
        } else state->status.phase=LIE_QWEN_STATE_READY;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_state_seal(lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,lie_cuda_span status,lie_error *e) {
    (void)e;assert(ticket.owner==state&&ticket.generation==state->status.generation);
    uint32_t slot=state==&state_storage[0]?0u:1u;
    ++state_seal_calls;
    if(state_seal_status[slot]!=LIE_OK)return state_seal_status[slot];
    if(status.data) {
        assert(status.data==&completion_word&&status.bytes==sizeof(completion_word));
        ++completed_seals;
    } else ++cancel_seals;
    state->status.phase=LIE_QWEN_STATE_SEALED;return LIE_OK;
}
lie_status lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket ticket,uint32_t accept,lie_error *e) {
    (void)e;assert(state&&ticket.owner==state&&accept<=1u);
    uint32_t slot=state==&state_storage[0]?0u:1u;
    ++state_resolve_calls;sequence[sequence_count++]=3u+slot;
    if(state_resolve_status[slot]!=LIE_OK)return state_resolve_status[slot];
    if(accept)state->status.current^=1u;
    else ++discarded_states;
    state->status.phase=resolve_async?LIE_QWEN_STATE_COMMITTING:LIE_QWEN_STATE_IDLE;
    if(!resolve_async)state->status.rows=0u;
    return LIE_OK;
}

static void reset(void) {
    memset(state_storage,0,sizeof(state_storage));
    for(uint32_t i=0;i<2u;++i)state_storage[i].status=(lie_cuda_qwen_state_status){
        .rows=1u,.current=i,.generation=31u+i,.phase=LIE_QWEN_STATE_ACTIVE};
    state_storage[0].view=(lie_cuda_qwen_state_view){.stream=&stream,.rows=1u,.current=0u};
    state_storage[1].view=(lie_cuda_qwen_state_view){.stream=&stream,.rows=1u,.current=1u};
    memset(&ple_cohort,0,sizeof(ple_cohort));
    ple_cohort.segment_count=2u;
    memset(&compute,0,sizeof(compute));
    compute.abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI;
    compute.struct_bytes=sizeof(compute);compute.model=(void *)(uintptr_t)0x1234u;
    compute.embedding.stream=&stream;
    compute.decoder.abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI;
    compute.decoder.struct_bytes=sizeof(compute.decoder);compute.decoder.rows=2u;
    compute.decoder.layers=layers;compute.decoder.layer_count=LIE_QWEN4EXP_Q2_LAYERS;
    compute.decoder.ple_cohort=&ple_cohort;compute.decoder.ple=&ple_cohort.layer;
    compute.completion_status=(lie_cuda_span){&completion_word,sizeof(completion_word)};
    pending_ticket=(lie_pending_rows_ticket){.owner=(const lie_pending_rows *)(uintptr_t)0x5678u,.generation=17u};
    enqueue_status=cycle_seal_status=abort_status=LIE_OK;
    state_seal_status[0]=state_seal_status[1]=LIE_OK;
    cycle_poll_status=state_poll_status[0]=state_poll_status[1]=LIE_OK;
    accept_begin_status=accept_convolution_status=accept_seal_status=LIE_OK;
    accept_poll_status=LIE_OK;accept_poll_done=accept_poll_calls=resolve_async=0u;
    paired_cycle=discarded_states=0u;
    state_resolve_status[0]=state_resolve_status[1]=LIE_OK;
    cycle_done=state_done[0]=state_done[1]=cycle_poll_calls=state_poll_calls=0u;
    enqueue_calls=cycle_seal_calls=abort_calls=state_seal_calls=0u;
    cancel_seals=completed_seals=0u;
    accept_begin_calls=accept_convolution_calls=accept_seal_calls=state_resolve_calls=0u;
    sequence_count=accepted_rows[0]=accepted_rows[1]=0u;
}

int main(void) {
    reset();lie_cuda_qwen_state *states[]={&state_storage[0],&state_storage[1]};
    lie_cuda_qwen_state_ticket tickets[]={{states[0],31u},{states[1],32u}};
    assert(lie_cuda_qwen4exp_compute_submit_cohort(&compute,states,tickets,2u,
        &cycle,pending_ticket,NULL)==LIE_OK);
    assert(enqueue_calls==1u&&cycle_seal_calls==1u&&!abort_calls&&
        state_seal_calls==2u&&completed_seals==2u&&!cancel_seals&&
        state_storage[0].status.phase==LIE_QWEN_STATE_SEALED&&
        state_storage[1].status.phase==LIE_QWEN_STATE_SEALED);
    reset();
    assert(lie_cuda_qwen4exp_compute_seal_cohort(&compute,states,tickets,2u,
        &cycle,pending_ticket,NULL)==LIE_OK);
    assert(!enqueue_calls&&cycle_seal_calls==1u&&!abort_calls&&
        state_seal_calls==2u&&completed_seals==2u&&!cancel_seals&&
        state_storage[0].status.phase==LIE_QWEN_STATE_SEALED&&
        state_storage[1].status.phase==LIE_QWEN_STATE_SEALED);
    uint32_t ready=1u;state_done[0]=1u;state_done[1]=0u;cycle_done=0u;
    assert(lie_cuda_qwen4exp_compute_poll_cohort(&cycle,pending_ticket,states,
        tickets,2u,&ready,NULL)==LIE_OK&&!ready&&cycle_poll_calls==1u&&
        state_poll_calls==2u);
    cycle_done=1u;state_done[1]=1u;
    assert(lie_cuda_qwen4exp_compute_poll_cohort(&cycle,pending_ticket,states,
        tickets,2u,&ready,NULL)==LIE_OK&&ready&&cycle_poll_calls==2u&&
        state_poll_calls==4u);

    reset();state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_SEALED;
    cycle_done=state_done[0]=state_done[1]=1u;
    lie_cuda_qwen_state_ticket stale_tickets[]={tickets[0],{states[1],99u}};
    assert(lie_cuda_qwen4exp_compute_poll_cohort(&cycle,pending_ticket,states,
        stale_tickets,2u,&ready,NULL)==LIE_INVALID&&!ready&&
        cycle_poll_calls==1u&&state_poll_calls==2u);

    reset();enqueue_status=LIE_OK;
    assert(lie_cuda_qwen4exp_compute_submit_cohort(&compute,states,tickets,2u,
        &cycle,pending_ticket,NULL)==LIE_OK);
    cycle_done=1u;state_done[0]=state_done[1]=1u;
    cycle_poll_status=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_compute_poll_cohort(&cycle,pending_ticket,states,
        tickets,2u,&ready,NULL)==LIE_BACKEND_FAILED&&ready&&
        state_poll_calls==2u);

    reset();enqueue_status=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_compute_submit_cohort(&compute,states,tickets,2u,
        &cycle,pending_ticket,NULL)==LIE_BACKEND_FAILED);
    assert(enqueue_calls==1u&&!cycle_seal_calls&&abort_calls==1u&&
        state_seal_calls==2u&&cancel_seals==2u&&!completed_seals);

    reset();cycle_seal_status=LIE_INVALID;
    assert(lie_cuda_qwen4exp_compute_submit_cohort(&compute,states,tickets,2u,
        &cycle,pending_ticket,NULL)==LIE_INVALID);
    assert(enqueue_calls==1u&&cycle_seal_calls==1u&&abort_calls==1u&&
        state_seal_calls==2u&&cancel_seals==2u);

    reset();state_seal_status[0]=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_compute_submit_cohort(&compute,states,tickets,2u,
        &cycle,pending_ticket,NULL)==LIE_BACKEND_FAILED);
    assert(enqueue_calls==1u&&cycle_seal_calls==1u&&!abort_calls&&
        state_seal_calls==2u&&completed_seals==1u);

    reset();state_storage[1].status.generation++;
    assert(lie_cuda_qwen4exp_compute_submit_cohort(&compute,states,tickets,2u,
        &cycle,pending_ticket,NULL)==LIE_INVALID);
    assert(!enqueue_calls&&!cycle_seal_calls&&!abort_calls&&!state_seal_calls);

    reset();state_storage[0].status.rows=1u;state_storage[1].status.rows=2u;
    state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_READY;
    const int32_t kept[]={1,2};
    assert(lie_cuda_qwen4exp_compute_accept_cohort(&cycle,pending_ticket,states,
        tickets,2u,kept,compute.completion_status,NULL)==LIE_OK);
    assert(accept_begin_calls==1u&&accept_convolution_calls==1u&&
        state_resolve_calls==2u&&accept_seal_calls==1u&&
        accepted_rows[0]==1u&&accepted_rows[1]==2u&&sequence_count==5u&&
        sequence[0]==1u&&sequence[1]==2u&&sequence[2]==3u&&
        sequence[3]==4u&&sequence[4]==5u);

    reset();resolve_async=1u;state_storage[0].status.rows=1u;
    state_storage[1].status.rows=2u;
    state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_READY;
    assert(lie_cuda_qwen4exp_compute_accept_cohort(&cycle,pending_ticket,states,
        tickets,2u,kept,compute.completion_status,NULL)==LIE_OK);
    state_done[0]=1u;state_done[1]=0u;accept_poll_done=0u;
    uint32_t accept_ready=1u;
    assert(lie_cuda_qwen4exp_compute_poll_accept_cohort(&cycle,pending_ticket,
        states,tickets,2u,&accept_ready,NULL)==LIE_OK&&!accept_ready&&
        accept_poll_calls==1u&&state_poll_calls==2u);
    state_done[1]=1u;accept_poll_done=1u;
    assert(lie_cuda_qwen4exp_compute_poll_accept_cohort(&cycle,pending_ticket,
        states,tickets,2u,&accept_ready,NULL)==LIE_OK&&accept_ready&&
        accept_poll_calls==2u&&state_poll_calls==3u);

    reset();state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_COMMITTING;
    state_done[0]=state_done[1]=accept_poll_done=1u;
    lie_cuda_qwen_state_ticket stale_accept_tickets[]={tickets[0],{states[1],99u}};
    assert(lie_cuda_qwen4exp_compute_poll_accept_cohort(&cycle,pending_ticket,
        states,stale_accept_tickets,2u,&accept_ready,NULL)==LIE_INVALID&&
        !accept_ready&&accept_poll_calls==1u&&state_poll_calls==2u);

    reset();state_storage[0].status.rows=1u;state_storage[1].status.rows=2u;
    state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_READY;
    const int32_t partial[]={1,1};
    assert(lie_cuda_qwen4exp_compute_accept_cohort(&cycle,pending_ticket,states,
        tickets,2u,partial,compute.completion_status,NULL)==LIE_INVALID);
    assert(!accept_begin_calls&&!accept_convolution_calls&&!state_resolve_calls);

    reset();state_storage[0].status.rows=1u;state_storage[1].status.rows=2u;
    state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_READY;
    accept_convolution_status=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_compute_accept_cohort(&cycle,pending_ticket,states,
        tickets,2u,kept,compute.completion_status,NULL)==LIE_BACKEND_FAILED);
    assert(accept_begin_calls==1u&&accept_convolution_calls==1u&&
        abort_calls==1u&&!state_resolve_calls&&!accept_seal_calls);

    reset();state_storage[0].status.rows=1u;state_storage[1].status.rows=2u;
    state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_READY;
    state_resolve_status[0]=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_compute_accept_cohort(&cycle,pending_ticket,states,
        tickets,2u,kept,compute.completion_status,NULL)==LIE_BACKEND_FAILED);
    assert(state_resolve_calls==2u&&abort_calls==1u&&!accept_seal_calls);

    reset();state_storage[0].status.rows=1u;state_storage[1].status.rows=2u;
    state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_READY;
    accept_seal_status=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_compute_accept_cohort(&cycle,pending_ticket,states,
        tickets,2u,kept,compute.completion_status,NULL)==LIE_BACKEND_FAILED);
    assert(state_resolve_calls==2u&&accept_seal_calls==1u&&abort_calls==1u);
    for(unsigned failed=0;failed<2u;++failed) {
        reset();paired_cycle=1u;
        state_storage[0].status.phase=state_storage[1].status.phase=LIE_QWEN_STATE_READY;
        assert(lie_cuda_qwen4exp_compute_accept_cohort(&cycle,pending_ticket,states,
            tickets,2u,partial,compute.completion_status,NULL)==LIE_OK);
        assert(accept_seal_calls==1u&&!state_resolve_calls);
        assert(lie_cuda_qwen4exp_compute_poll_accept_cohort(&cycle,pending_ticket,
            states,tickets,2u,&accept_ready,NULL)==LIE_OK&&!accept_ready&&!state_resolve_calls);
        assert(state_storage[0].status.current==0u&&state_storage[1].status.current==1u);
        accept_poll_done=1u;
        accept_poll_status=failed?LIE_BACKEND_FAILED:LIE_OK;
        assert(lie_cuda_qwen4exp_compute_poll_accept_cohort(&cycle,pending_ticket,
            states,tickets,2u,&accept_ready,NULL)==accept_poll_status&&accept_ready);
        assert(state_resolve_calls==2u&&discarded_states==2u*failed);
        assert(state_storage[0].status.current==1u-failed&&state_storage[1].status.current==failed);
    }
    return 0;
}
