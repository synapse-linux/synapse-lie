/* SPDX-License-Identifier: MIT */
/* Joined PLE gather witness -> complete cohort compute binder handoff. */
#include "lie/cuda_qwen4exp_ple_stage.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

struct lie_qwen4exp_gguf { uint32_t marker; };
struct lie_cuda_qwen_state { lie_cuda_qwen_state_status status; };
struct lie_qwen4exp_ple_table { uint32_t marker; };
struct lie_io { uint32_t marker; };

static struct lie_qwen4exp_gguf model;
static struct lie_cuda_qwen_state states_storage[2];
static struct lie_qwen4exp_ple_table table;
static struct lie_io queue;
static unsigned calls;
static lie_status bind_status=LIE_OK;
static lie_cuda_span seen_ids,seen_ple;
static uint32_t seen_count,seen_mode;
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_status *out,lie_error *e) {
    (void)e;if(!state||!out)return LIE_INVALID;*out=state->status;return LIE_OK;
}
const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    static lie_qwen4exp_config config={.ple_heads=4u};return m?&config:NULL;
}

lie_status lie_cuda_qwen4exp_compute_bind_cohort(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *tickets,uint32_t count,
    lie_cuda_qwen4exp_decoder_layer *layers,uint32_t layer_count,
    lie_cuda_qwen4exp_ple_cohort_args *ple,lie_cuda_span ids,
    lie_cuda_span words,uint32_t mode,lie_error *e) {
    (void)e;assert(compute&&states&&tickets&&layers&&ple);
    assert(count==2u&&layer_count==48u&&states[0]==tickets[0].owner&&
        states[1]==tickets[1].owner);
    ++calls;seen_ids=ids;seen_ple=words;seen_count=count;seen_mode=mode;
    return bind_status;
}

int main(void) {
    states_storage[0].status=(lie_cuda_qwen_state_status){
        .rows=1u,.generation=31u,.phase=LIE_QWEN_STATE_ACTIVE};
    states_storage[1].status=(lie_cuda_qwen_state_status){
        .rows=2u,.generation=42u,.phase=LIE_QWEN_STATE_ACTIVE};
    lie_cuda_qwen_state *states[]={&states_storage[0],&states_storage[1]};
    lie_cuda_qwen_state_ticket tickets[]={{states[0],31u},{states[1],42u}};
    int32_t joined_ids[]={11,22,33},joined_ids_device[3]={0};uint32_t ple_ids[12]={0};
    uint16_t ple_words[96]={0};uint8_t gather_scratch[64]={0};
    lie_qwen4exp_ple_table_gather_request request={
        .table=&table,.row_ids=ple_ids,.count=12u,.output=ple_words,
        .output_bytes=sizeof(ple_words),.scratch=gather_scratch,
        .scratch_bytes=sizeof(gather_scratch)};
    lie_cuda_qwen4exp_ple_cohort_stage_ticket stage={
        .model=&model,.count=2u,.rows=3u,.ple_row_count=12u,
        .joined_ids=joined_ids,.ple_row_ids=ple_ids,.ple_words_host=ple_words,
        .ple_words_bytes=sizeof(ple_words),
        .gather={.table=&table,.io={.owner=&queue,.generation=9u,.slot=1u}}};
    stage.states[0]=tickets[0];stage.states[1]=tickets[1];
    lie_cuda_qwen4exp_compute_args compute={.model=&model};
    lie_cuda_qwen4exp_decoder_layer layers[48]={{0}};
    lie_cuda_qwen4exp_ple_cohort_args ple={.segment_count=2u};
    lie_io_result result={.ticket=stage.gather.io,.status=LIE_OK,.invoked=1u,
        .arguments=&request,.argument_bytes=sizeof(request)};
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){0},LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){joined_ids,sizeof(joined_ids)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){(uint8_t *)joined_ids+sizeof(int32_t),sizeof(joined_ids)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
    assert(calls==0u);
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){joined_ids_device,sizeof(joined_ids_device)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_OK);
    assert(calls==1u&&seen_count==2u&&seen_mode==LIE_CUDA_QMM_DECODE&&
        seen_ids.data==joined_ids_device&&seen_ids.bytes==sizeof(joined_ids_device)&&
        seen_ple.data==ple_words&&seen_ple.bytes==sizeof(ple_words));

    result.ticket.generation++;
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){joined_ids_device,sizeof(joined_ids_device)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
    assert(calls==1u);result.ticket=stage.gather.io;
    result.status=LIE_BACKEND_FAILED;
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){joined_ids_device,sizeof(joined_ids_device)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_BACKEND_FAILED);
    assert(calls==1u);result.status=LIE_OK;result.cancelled=1u;
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){joined_ids_device,sizeof(joined_ids_device)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_CANCELLED);
    assert(calls==1u);result.cancelled=0;
    lie_qwen4exp_ple_table_gather_request wrong=request;wrong.row_ids=(uint32_t *)joined_ids;
    result.arguments=&wrong;
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){joined_ids_device,sizeof(joined_ids_device)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
    assert(calls==1u);result.arguments=&request;
    states_storage[1].status.phase=LIE_QWEN_STATE_IDLE;
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){joined_ids_device,sizeof(joined_ids_device)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
    assert(calls==1u);states_storage[1].status.phase=LIE_QWEN_STATE_ACTIVE;
    tickets[1].generation++;
    assert(lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(&compute,states,
        tickets,2u,layers,48u,&ple,&stage,&result,
        (lie_cuda_span){joined_ids_device,sizeof(joined_ids_device)},
        LIE_CUDA_QMM_DECODE,NULL)==LIE_INVALID);
    assert(calls==1u);
    return 0;
}
