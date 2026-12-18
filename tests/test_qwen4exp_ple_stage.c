/* SPDX-License-Identifier: MIT */
/* Active state -> exact PLE IDs -> bounded SSD gather admission contract. */
#include "lie/cuda_qwen4exp_ple_stage.h"
#include <assert.h>
#include <string.h>

struct lie_qwen4exp_gguf { lie_qwen4exp_config config; };
struct lie_cuda_qwen_state {
    lie_cuda_qwen_state_status status;
    lie_cuda_qwen_state_view view;
};
struct lie_qwen4exp_ple_table { uint32_t marker; };
struct lie_io { uint32_t marker; };

static struct lie_qwen4exp_gguf model;
static struct lie_cuda_qwen_state state;
static struct lie_qwen4exp_ple_table table;
static struct lie_io queue;
static const uint32_t expected[]={3,104,208,315,3,104,217,324,27,128,218,325};
static lie_status gather_result=LIE_OK;
static uint32_t gather_would_block;
static unsigned gather_calls;
static lie_qwen4exp_ple_table_gather_request observed;

lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_status *out,lie_error *e) {
    (void)e;if(!s||!out)return LIE_INVALID;*out=s->status;return LIE_OK;
}
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_view *out,lie_error *e) {
    (void)e;if(!s||!out)return LIE_INVALID;*out=s->view;return LIE_OK;
}
lie_status lie_qwen4exp_ngram_options(const lie_qwen4exp_gguf *m,
    lie_qwen_ngram_options *out,lie_error *e) {
    (void)e;if(!m||!out)return LIE_INVALID;
    lie_qwen_ngram_options value;lie_qwen_ngram_options_init(&value);
    value.order=3;value.heads_per_order=2;value.eos_token=999;
    value.multipliers[0]=3;value.multipliers[1]=5;value.multipliers[2]=7;
    value.vocab[0]=101;value.vocab[1]=103;value.vocab[2]=107;value.vocab[3]=109;
    value.offsets[0]=0;value.offsets[1]=101;value.offsets[2]=204;value.offsets[3]=311;
    *out=value;return LIE_OK;
}
const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    return m==&model?&m->config:NULL;
}
lie_status lie_qwen4exp_ple_table_gather_try_submit(lie_io *q,
    const lie_qwen4exp_ple_table_gather_request *r,
    lie_qwen4exp_ple_table_ticket *t,uint32_t *would_block,lie_error *e) {
    (void)e;
    if(would_block)*would_block=gather_would_block;
    ++gather_calls;
    if(q!=&queue||!r||!t)return LIE_INVALID;
    observed=*r;
    if(gather_result!=LIE_OK)return gather_result;
    *t=(lie_qwen4exp_ple_table_ticket){.table=r->table,
        .io={.owner=q,.generation=71,.slot=2}};
    return LIE_OK;
}
lie_status lie_qwen4exp_ple_table_gather_layout(const lie_qwen4exp_ple_table *t,
    uint32_t count,size_t *output_bytes,size_t *scratch_bytes,lie_error *e) {
    (void)e;
    if(t!=&table||(count!=12u&&count!=20u)||!output_bytes||!scratch_bytes)return LIE_INVALID;
    *output_bytes=(size_t)count*320u;*scratch_bytes=(size_t)count*4u;return LIE_OK;
}

int main(void) {
    const int32_t history[]={1,2},tokens[]={3,4,5};
    state.status=(lie_cuda_qwen_state_status){.rows=3,.generation=41,
        .phase=LIE_QWEN_STATE_ACTIVE};
    state.view=(lie_cuda_qwen_state_view){.tokens=tokens,.history=history,
        .rows=3,.history_tokens=2};
    model.config.ple_heads=4;model.config.ple_dimension=160;
    uint32_t ids[12]={0};unsigned char output[3840]={0},scratch[48]={0};
    lie_row_read_stats stats={0};lie_error error={0};
    lie_cuda_qwen4exp_ple_stage_ticket submitted={0};
    lie_cuda_qwen_state_ticket active={&state,41};
    assert(lie_cuda_qwen4exp_ple_stage_submit(&model,&state,active,&table,
        &queue,ids,12,output,sizeof(output),scratch,sizeof(scratch),NULL,&stats,
        &submitted,&error)==LIE_OK);
    assert(gather_calls==1&&observed.table==&table&&observed.row_ids==ids&&
        observed.count==12&&observed.output==output&&observed.scratch==scratch&&
        observed.stats==&stats);
    assert(!memcmp(ids,expected,sizeof(expected))&&submitted.row_count==12&&
        submitted.state.owner==&state&&submitted.state.generation==41&&
        submitted.gather.table==&table&&submitted.gather.io.owner==&queue&&
        submitted.gather.io.generation==71&&submitted.gather.io.slot==2);

    lie_io_result result={.ticket=submitted.gather.io,.status=LIE_OK,.invoked=1,
        .arguments=&observed,.argument_bytes=sizeof(observed)};
    lie_cuda_qwen4exp_compute_args compute={
        .abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI,
        .struct_bytes=sizeof(compute),.model=&model};
    compute.decoder.rows=3;
    assert(lie_cuda_qwen4exp_compute_bind_ple_stage(&compute,&state,active,
        &submitted,&result,&error)==LIE_OK);
    assert(compute.ple_words_host.data==output&&
        compute.ple_words_host.bytes==sizeof(output));

    lie_cuda_qwen4exp_compute_args prebound={
        .abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI,
        .struct_bytes=sizeof(prebound),.model=&model,
        .ple_words_host={output,sizeof(output)}};
    prebound.decoder.rows=3;
    assert(lie_cuda_qwen4exp_compute_bind_ple_stage(&prebound,&state,active,
        &submitted,&result,&error)==LIE_OK);
    assert(prebound.ple_words_host.data==output&&
        prebound.ple_words_host.bytes==sizeof(output));
    lie_cuda_qwen4exp_compute_args mismatched=prebound;
    unsigned char other_output[sizeof(output)]={0};
    mismatched.ple_words_host.data=other_output;
    assert(lie_cuda_qwen4exp_compute_bind_ple_stage(&mismatched,&state,active,
        &submitted,&result,&error)==LIE_INVALID);
    assert(mismatched.ple_words_host.data==other_output);

    lie_cuda_qwen4exp_compute_args unbound={
        .abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI,
        .struct_bytes=sizeof(unbound),.model=&model};
    unbound.decoder.rows=3;
    assert(lie_cuda_qwen4exp_compute_bind_ple_stage(&unbound,&state,
        (lie_cuda_qwen_state_ticket){&state,40},&submitted,&result,&error)==LIE_INVALID);
    assert(!unbound.ple_words_host.data&&!unbound.ple_words_host.bytes);
    result.status=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_compute_bind_ple_stage(&unbound,&state,active,
        &submitted,&result,&error)==LIE_BACKEND_FAILED);
    assert(!unbound.ple_words_host.data&&!unbound.ple_words_host.bytes);
    result.status=LIE_OK;

    memset(ids,0xA5,sizeof(ids));
    lie_cuda_qwen4exp_ple_stage_ticket untouched={.row_count=0xFADEu};
    assert(lie_cuda_qwen4exp_ple_stage_submit(&model,&state,active,&table,
        &queue,ids,12,ids,sizeof(ids),scratch,sizeof(scratch),NULL,&stats,
        &untouched,&error)==LIE_INVALID);
    assert(gather_calls==1&&untouched.row_count==0xFADEu&&
        ((unsigned char *)ids)[0]==0xA5);

    memset(ids,0xA5,sizeof(ids));
    gather_result=LIE_RESOURCE_LIMIT;
    assert(lie_cuda_qwen4exp_ple_stage_submit(&model,&state,active,&table,
        &queue,ids,12,output,sizeof(output),scratch,sizeof(scratch),NULL,&stats,
        &untouched,&error)==LIE_RESOURCE_LIMIT);
    assert(gather_calls==2&&untouched.row_count==0xFADEu&&
        !memcmp(ids,expected,sizeof(expected)));

    gather_result=LIE_RESOURCE_LIMIT;gather_would_block=1;
    uint32_t blocked=0;
    assert(lie_cuda_qwen4exp_ple_stage_try_submit(&model,&state,active,&table,
        &queue,ids,12,output,sizeof(output),scratch,sizeof(scratch),NULL,&stats,
        &untouched,&blocked,&error)==LIE_RESOURCE_LIMIT);
    assert(blocked==1&&gather_calls==3);

    assert(lie_cuda_qwen4exp_ple_stage_submit(&model,&state,active,&table,
        &queue,ids,12,output,sizeof(output)-1,scratch,sizeof(scratch),NULL,&stats,
        &untouched,&error)==LIE_BUFFER_SMALL);
    assert(gather_calls==3&&untouched.row_count==0xFADEu);

    gather_result=LIE_OK;gather_would_block=0;
    memset(ids,0xA5,sizeof(ids));
    assert(lie_cuda_qwen4exp_ple_stage_submit(&model,&state,
        (lie_cuda_qwen_state_ticket){&state,40},&table,&queue,ids,12,output,
        sizeof(output),scratch,sizeof(scratch),NULL,&stats,&untouched,&error)==
        LIE_INVALID);
    assert(gather_calls==3&&untouched.row_count==0xFADEu&&
        ((unsigned char *)ids)[0]==0xA5);

    struct lie_cuda_qwen_state peer={0};
    const int32_t peer_tokens[]={7,8},peer_history[]={1,2};int stream=0;
    state.view.stream=&stream;peer.status=(lie_cuda_qwen_state_status){
        .rows=2u,.generation=42u,.phase=LIE_QWEN_STATE_ACTIVE};
    peer.view=(lie_cuda_qwen_state_view){.stream=&stream,.tokens=peer_tokens,
        .history=peer_history,.rows=2u,.history_tokens=2u};
    lie_cuda_qwen_state *members[]={&state,&peer};
    lie_cuda_qwen_state_ticket tickets[]={{&state,41u},{&peer,42u}};
    int32_t joined_ids[5]={0};uint32_t joined_ple_ids[20]={0},ple_ids_scratch[20]={0};
    unsigned char cohort_output[6400]={0},cohort_scratch[80]={0};
    lie_row_read_stats cohort_stats={0};
    lie_cuda_qwen4exp_ple_cohort_stage_ticket cohort_ticket={0};
    assert(lie_cuda_qwen4exp_ple_cohort_stage_try_submit(&model,members,tickets,
        2u,&table,&queue,joined_ids,5u,joined_ple_ids,20u,ple_ids_scratch,20u,
        cohort_output,sizeof(cohort_output),cohort_scratch,sizeof(cohort_scratch),
        NULL,&cohort_stats,&cohort_ticket,NULL,&error)==LIE_OK);
    assert(gather_calls==4u&&observed.count==20u&&observed.row_ids==joined_ple_ids&&
        observed.output==cohort_output&&observed.scratch==cohort_scratch&&
        !memcmp(joined_ids,(int32_t[]){3,4,5,7,8},sizeof(joined_ids))&&
        !memcmp(joined_ple_ids,expected,sizeof(expected))&&
        cohort_ticket.model==&model&&cohort_ticket.count==2u&&
        cohort_ticket.rows==5u&&cohort_ticket.ple_row_count==20u&&
        cohort_ticket.states[0].owner==&state&&cohort_ticket.states[1].owner==&peer&&
        cohort_ticket.joined_ids==joined_ids&&cohort_ticket.ple_row_ids==joined_ple_ids&&
        cohort_ticket.gather.io.owner==&queue);
    lie_qwen_ngram_options options;assert(lie_qwen4exp_ngram_options(&model,&options,NULL)==LIE_OK);
    uint32_t expected_peer[8];int32_t peer_tail[2];
    const int32_t peer_lags[]={peer_history[1],peer_history[0]};
    assert(lie_qwen_ngram_plan(&options,peer_lags,2u,peer_tokens,2u,
        expected_peer,8u,peer_tail,2u));
    assert(!memcmp(joined_ple_ids+12u,expected_peer,sizeof(expected_peer)));
    cohort_ticket.rows=0xdeadbeefu;gather_result=LIE_RESOURCE_LIMIT;
    gather_would_block=1u;uint32_t cohort_blocked=0;
    assert(lie_cuda_qwen4exp_ple_cohort_stage_try_submit(&model,members,tickets,
        2u,&table,&queue,joined_ids,5u,joined_ple_ids,20u,ple_ids_scratch,20u,
        cohort_output,sizeof(cohort_output),cohort_scratch,sizeof(cohort_scratch),
        NULL,&cohort_stats,&cohort_ticket,&cohort_blocked,&error)==LIE_RESOURCE_LIMIT);
    assert(cohort_blocked==1u&&gather_calls==5u&&cohort_ticket.rows==0xdeadbeefu&&
        observed.count==20u&&observed.row_ids==joined_ple_ids);
    return 0;
}
