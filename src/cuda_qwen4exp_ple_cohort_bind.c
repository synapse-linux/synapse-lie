/* SPDX-License-Identifier: MIT */
/* Bind a completed joined PLE gather to the transactional cohort preflight. */
#include "lie/cuda_qwen4exp_ple_stage.h"
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int span(const void *p,uint64_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return at&&!(at%alignment)&&bytes<=UINTPTR_MAX-at;
}
static int overlap(const void *a,uint64_t an,const void *b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    if(!an||!bn)return 0;
    if(!x||!y||an>UINTPTR_MAX-x||bn>UINTPTR_MAX-y)return 1;
    return x<y+bn&&y<x+an;
}

lie_status lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *const *states,
    const lie_cuda_qwen_state_ticket *state_tickets,uint32_t count,
    lie_cuda_qwen4exp_decoder_layer *layers,uint32_t layer_count,
    lie_cuda_qwen4exp_ple_cohort_args *ple_cohort,
    const lie_cuda_qwen4exp_ple_cohort_stage_ticket *stage,
    const lie_io_result *result,lie_cuda_span joined_ids_device,
    uint32_t mode,lie_error *e) {
    if(!compute||!states||!state_tickets||!layers||!ple_cohort||!stage||!result||
       !stage->model||compute->model!=stage->model||count<2u||
       count>LIE_CUDA_QWEN4EXP_PLE_COHORT_MAX_SLOTS||stage->count!=count||
       !stage->rows||!stage->ple_row_count||!stage->joined_ids||
       !stage->ple_row_ids||!stage->ple_words_host||!stage->ple_words_bytes||
       !stage->gather.table||!stage->gather.io.owner||!stage->gather.io.generation||
       ple_cohort->segment_count!=count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp completed PLE cohort stage");
    if(result->ticket.owner!=stage->gather.io.owner||
       result->ticket.generation!=stage->gather.io.generation||
       result->ticket.slot!=stage->gather.io.slot)
        return fail(e,LIE_INVALID,"PLE cohort result ticket differs from its submitted gather");
    if(result->status!=LIE_OK)
        return fail(e,result->status,"Qwen4Exp PLE cohort SSD gather failed");
    if(result->cancelled)
        return fail(e,LIE_CANCELLED,"Qwen4Exp PLE cohort SSD gather was cancelled");
    if(!result->invoked||!result->arguments||
       result->argument_bytes!=sizeof(lie_qwen4exp_ple_table_gather_request))
        return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort result has no request witness");
    const lie_qwen4exp_ple_table_gather_request *request=result->arguments;
    if(request->table!=stage->gather.table||request->row_ids!=stage->ple_row_ids||
       request->count!=stage->ple_row_count||request->output!=stage->ple_words_host||
       request->output_bytes!=stage->ple_words_bytes||!request->scratch||
       !request->scratch_bytes)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort result differs from the staged buffers");
    for(uint32_t i=0;i<count;++i)
        if(!states[i]||state_tickets[i].owner!=states[i]||
           stage->states[i].owner!=states[i]||
           !state_tickets[i].generation||
           state_tickets[i].generation!=stage->states[i].generation)
            return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort State generation changed after gather");
    uint32_t active_rows=0;
    for(uint32_t i=0;i<count;++i) {
        lie_cuda_qwen_state_status state;
        lie_status s=lie_cuda_qwen_state_snapshot(states[i],&state,e);
        if(s!=LIE_OK)return s;
        if(state.phase!=LIE_QWEN_STATE_ACTIVE||
           state.generation!=stage->states[i].generation||!state.rows||
           state.rows>UINT32_MAX-active_rows)
            return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort State is no longer active");
        active_rows+=state.rows;
    }
    const lie_qwen4exp_config *profile=lie_qwen4exp_gguf_config(stage->model);
    if(!profile||active_rows!=stage->rows||!profile->ple_heads||
       (uint64_t)stage->rows*profile->ple_heads!=stage->ple_row_count)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort result row geometry changed after gather");
    uint64_t id_bytes=(uint64_t)stage->rows*sizeof(int32_t);
    if(!span(stage->joined_ids,id_bytes,_Alignof(int32_t))||
       !span(joined_ids_device.data,id_bytes,_Alignof(int32_t))||
       joined_ids_device.bytes<id_bytes||
       overlap(joined_ids_device.data,id_bytes,stage->joined_ids,id_bytes)||
       !span(stage->ple_words_host,stage->ple_words_bytes,_Alignof(uint16_t)))
        return fail(e,LIE_INVALID,"Qwen4Exp PLE cohort host outputs or device IDs are no longer valid");
    return lie_cuda_qwen4exp_compute_bind_cohort(compute,states,state_tickets,
        count,layers,layer_count,ple_cohort,
        (lie_cuda_span){joined_ids_device.data,id_bytes},
        (lie_cuda_span){stage->ple_words_host,stage->ple_words_bytes},mode,e);
}
