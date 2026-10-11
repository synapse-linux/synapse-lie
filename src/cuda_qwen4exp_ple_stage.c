/* SPDX-License-Identifier: MIT */
/* Connect active-state Antirez row planning to the existing bounded SSD queue. */
#include "lie/cuda_qwen4exp_ple_stage.h"
#include <stdint.h>
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static lie_status invalid(lie_error *e,const char *message) {
    return fail(e,LIE_INVALID,message);
}
static int span(const void *pointer,size_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)pointer;
    return at&&!(at%alignment)&&bytes<=UINTPTR_MAX-at;
}
static int overlap(const void *a,size_t an,const void *b,size_t bn) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    if(!an||!bn)return 0;
    if(!x||!y||an>UINTPTR_MAX-x||bn>UINTPTR_MAX-y)return 1;
    return x<y+bn&&y<x+an;
}
static int mul_size(size_t a,size_t b,size_t *out) {
    if(a&&b>SIZE_MAX/a)return 0;
    *out=a*b;return 1;
}

lie_status lie_cuda_qwen4exp_ple_stage_try_submit(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket state_ticket,lie_qwen4exp_ple_table *table,
    lie_io *queue,uint32_t *row_ids,size_t row_id_capacity,
    void *pinned_output,size_t output_bytes,void *scratch,size_t scratch_bytes,
    const lie_io_batch *row_read_io,lie_row_read_stats *stats,
    lie_cuda_qwen4exp_ple_stage_ticket *ticket,uint32_t *would_block,
    lie_error *e) {
    if(!model||!state||!table||!queue||!row_ids||!pinned_output||!scratch||
       !ticket||state_ticket.owner!=state||!state_ticket.generation)
        return invalid(e,"Invalid active Qwen4Exp PLE stage request");
    size_t row_id_capacity_bytes=0;
    if(!mul_size(row_id_capacity,sizeof(*row_ids),&row_id_capacity_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE stage row ID capacity overflows host size");
    if(would_block) {
        if(!span(would_block,sizeof(*would_block),_Alignof(uint32_t))||
           overlap(would_block,sizeof(*would_block),row_ids,row_id_capacity_bytes)||
           overlap(would_block,sizeof(*would_block),pinned_output,output_bytes)||
           overlap(would_block,sizeof(*would_block),scratch,scratch_bytes)||
           overlap(would_block,sizeof(*would_block),ticket,sizeof(*ticket))||
           (stats&&overlap(would_block,sizeof(*would_block),stats,sizeof(*stats))))
            return invalid(e,"Invalid or aliased Qwen4Exp PLE backpressure output");
        *would_block=0;
    }
    if(!span(row_ids,row_id_capacity_bytes,_Alignof(uint32_t))||
       !span(ticket,sizeof(*ticket),_Alignof(lie_cuda_qwen4exp_ple_stage_ticket))||
       overlap(row_ids,row_id_capacity_bytes,pinned_output,output_bytes)||
       overlap(row_ids,row_id_capacity_bytes,scratch,scratch_bytes)||
       overlap(ticket,sizeof(*ticket),row_ids,row_id_capacity_bytes)||
       (stats&&(!span(stats,sizeof(*stats),_Alignof(lie_row_read_stats))||
          overlap(stats,sizeof(*stats),row_ids,row_id_capacity_bytes))))
        return invalid(e,"Invalid or aliased active Qwen4Exp PLE planning spans");

    uint32_t rows=0;
    lie_status s=lie_cuda_qwen4exp_ple_rows_plan(model,state,state_ticket,
        row_ids,row_id_capacity,&rows,e);
    if(s!=LIE_OK)return s;

    size_t row_id_bytes=0,output_required=0,scratch_required=0;
    if(!mul_size((size_t)rows,sizeof(*row_ids),&row_id_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE stage row IDs overflow host size");
    s=lie_qwen4exp_ple_table_gather_layout(table,rows,&output_required,
        &scratch_required,e);
    if(s!=LIE_OK)return s;
    if(output_bytes<output_required||scratch_bytes<scratch_required)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp PLE stage buffers are too small");
    if(!span(row_ids,row_id_bytes,_Alignof(uint32_t))||
       !span(pinned_output,output_required,2u)||
       !span(scratch,scratch_required,8u)||
       !span(ticket,sizeof(*ticket),_Alignof(lie_cuda_qwen4exp_ple_stage_ticket))||
       (stats&&!span(stats,sizeof(*stats),_Alignof(lie_row_read_stats)))||
       overlap(row_ids,row_id_bytes,pinned_output,output_required)||
       overlap(row_ids,row_id_bytes,scratch,scratch_required)||
       overlap(pinned_output,output_required,scratch,scratch_required)||
       overlap(ticket,sizeof(*ticket),row_ids,row_id_bytes)||
       overlap(ticket,sizeof(*ticket),pinned_output,output_required)||
       overlap(ticket,sizeof(*ticket),scratch,scratch_required)||
       (stats&&(overlap(stats,sizeof(*stats),row_ids,row_id_bytes)||
          overlap(stats,sizeof(*stats),pinned_output,output_required)||
          overlap(stats,sizeof(*stats),scratch,scratch_required)||
          overlap(stats,sizeof(*stats),ticket,sizeof(*ticket)))))
        return invalid(e,"Invalid or aliased active Qwen4Exp PLE stage spans");

    const lie_qwen4exp_ple_table_gather_request request={
        .table=table,.row_ids=row_ids,.count=rows,.output=pinned_output,
        .output_bytes=output_bytes,.scratch=scratch,
        .scratch_bytes=scratch_bytes,.row_read_io=row_read_io,.stats=stats};
    lie_qwen4exp_ple_table_ticket gather={0};
    s=lie_qwen4exp_ple_table_gather_try_submit(queue,&request,&gather,
        would_block,e);
    if(s!=LIE_OK)return s;

    *ticket=(lie_cuda_qwen4exp_ple_stage_ticket){
        .model=model,.state=state_ticket,.gather=gather,.row_count=rows};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_ple_stage_submit(
    const lie_qwen4exp_gguf *model,lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket state_ticket,lie_qwen4exp_ple_table *table,
    lie_io *queue,uint32_t *row_ids,size_t row_id_capacity,
    void *pinned_output,size_t output_bytes,void *scratch,size_t scratch_bytes,
    const lie_io_batch *row_read_io,lie_row_read_stats *stats,
    lie_cuda_qwen4exp_ple_stage_ticket *ticket,lie_error *e) {
    return lie_cuda_qwen4exp_ple_stage_try_submit(model,state,state_ticket,
        table,queue,row_ids,row_id_capacity,pinned_output,output_bytes,scratch,
        scratch_bytes,row_read_io,stats,ticket,NULL,e);
}

lie_status lie_cuda_qwen4exp_compute_bind_ple_stage(
    lie_cuda_qwen4exp_compute_args *compute,lie_cuda_qwen_state *state,
    lie_cuda_qwen_state_ticket state_ticket,
    const lie_cuda_qwen4exp_ple_stage_ticket *stage,
    const lie_io_result *result,lie_error *e) {
    if(!compute||!state||!stage||!result||
       compute->abi_version!=LIE_CUDA_QWEN4EXP_COMPUTE_ABI||
       compute->struct_bytes!=sizeof(*compute)||!compute->model||
       compute->model!=stage->model||state_ticket.owner!=state||
       !state_ticket.generation||stage->state.owner!=state||
       stage->state.generation!=state_ticket.generation||!stage->row_count||
       !stage->gather.table||!stage->gather.io.owner||
       !stage->gather.io.generation||
       result->ticket.owner!=stage->gather.io.owner||
       result->ticket.generation!=stage->gather.io.generation||
       result->ticket.slot!=stage->gather.io.slot)
        return invalid(e,"PLE gather result does not match the active Qwen4Exp stage");
    if(result->status!=LIE_OK)
        return fail(e,result->status,"Qwen4Exp PLE SSD gather failed");
    if(result->cancelled)
        return fail(e,LIE_CANCELLED,"Qwen4Exp PLE SSD gather was cancelled");
    if(!result->invoked||!result->arguments||
       result->argument_bytes!=sizeof(lie_qwen4exp_ple_table_gather_request))
        return invalid(e,"Qwen4Exp PLE gather result has no request witness");

    lie_cuda_qwen_state_status active;
    lie_status s=lie_cuda_qwen_state_snapshot(state,&active,e);if(s!=LIE_OK)return s;
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(stage->model);
    if(!config||active.phase!=LIE_QWEN_STATE_ACTIVE||
       active.generation!=state_ticket.generation||!active.rows||
       compute->decoder.rows!=active.rows||!config->ple_heads||
       !config->ple_dimension)
        return invalid(e,"Qwen4Exp PLE gather no longer matches its active window");

    const lie_qwen4exp_ple_table_gather_request *request=result->arguments;
    uint64_t ids=(uint64_t)active.rows*config->ple_heads;
    if(ids>UINT32_MAX||ids!=stage->row_count||request->table!=stage->gather.table||
       request->count!=stage->row_count||!request->output||!request->output_bytes)
        return invalid(e,"Qwen4Exp PLE gather request differs from model row geometry");
    if(ids>UINT64_MAX/config->ple_dimension)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE staged output size overflows");
    uint64_t elements=ids*config->ple_dimension;
    if(elements>UINT64_MAX/sizeof(uint16_t))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE staged output size overflows");
    uint64_t required=elements*sizeof(uint16_t);
    if(required>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE output exceeds host address space");
    if(request->output_bytes<required)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp PLE gather output is too small for the active window");
    if(!span(request->output,(size_t)required,2u)||
       overlap(compute,sizeof(*compute),request->output,(size_t)required))
        return invalid(e,"Qwen4Exp PLE output is invalid or aliases the compute descriptor");
    if(compute->ple_words_host.data||compute->ple_words_host.bytes) {
        if(compute->ple_words_host.data!=request->output||
           compute->ple_words_host.bytes<required||
           compute->ple_words_host.bytes<request->output_bytes)
            return invalid(e,"Qwen4Exp compute PLE host rows differ from the completed gather");
        return LIE_OK;
    }
    compute->ple_words_host=(lie_cuda_span){request->output,request->output_bytes};
    return LIE_OK;
}
