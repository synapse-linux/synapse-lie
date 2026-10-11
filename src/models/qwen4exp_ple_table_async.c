/* SPDX-License-Identifier: MIT */
/* Nonblocking SSD row-gather admission for the reactive Qwen4Exp caller. */
#include "lie/qwen4exp_ple_table.h"
#include "qwen4exp_ple_table_internal.h"
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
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
static lie_status io_status(lie_io_status status,lie_error *e) {
    switch(status) {
    case LIE_IO_OK:return LIE_OK;
    case LIE_IO_WOULD_BLOCK:
    case LIE_IO_BUSY:
    case LIE_IO_NOMEM:
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE row queue has no admitted slot");
    case LIE_IO_WRONG_OWNER:
        return fail(e,LIE_WRONG_OWNER,"Qwen4Exp PLE row queue belongs to another owner");
    case LIE_IO_CLOSED:
        return fail(e,LIE_INVALID,"Qwen4Exp PLE row queue is closed");
    case LIE_IO_FAILED:
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp PLE row queue failed");
    default:
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE row queue request");
    }
}
static lie_status gather_run(const lie_io_task *task,void *arguments,size_t bytes,
    lie_error *e) {
    (void)task;
    if(!task||!arguments||bytes!=sizeof(lie_qwen4exp_ple_table_gather_request))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE row task descriptor");
    const lie_qwen4exp_ple_table_gather_request *r=arguments;
    const lie_io_batch *batch=r->row_read_io;
    if(!batch)batch=lie_io_task_batch(task);
    return lie_qwen4exp_ple_table_gather(r->table,r->row_ids,r->count,r->output,
        r->output_bytes,r->scratch,r->scratch_bytes,batch,r->stats,e);
}

lie_status lie_qwen4exp_ple_table_gather_try_submit(lie_io *queue,
    const lie_qwen4exp_ple_table_gather_request *request,
    lie_qwen4exp_ple_table_ticket *ticket,uint32_t *would_block,
    lie_error *e) {
    if(!queue||!request||!ticket||!request->table||!request->row_ids||
       !request->output||!request->scratch||!request->count)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE asynchronous gather request");
    if(would_block) {
        if(!span(would_block,sizeof(*would_block),_Alignof(uint32_t))||
           overlap(would_block,sizeof(*would_block),request,sizeof(*request))||
           overlap(would_block,sizeof(*would_block),ticket,sizeof(*ticket)))
            return fail(e,LIE_INVALID,"Invalid or aliased Qwen4Exp PLE backpressure output");
        *would_block=0;
    }
    size_t output_bytes=0,scratch_bytes=0;
    lie_status s=lie_qwen4exp_ple_table_gather_layout(request->table,
        request->count,&output_bytes,&scratch_bytes,e);
    if(s!=LIE_OK)return s;
    if(request->output_bytes<output_bytes||request->scratch_bytes<scratch_bytes)
        return fail(e,LIE_BUFFER_SMALL,"Qwen4Exp PLE asynchronous gather buffers are too small");
    s=lie_qwen4exp_ple_table_async_retain(request->table,e);if(s!=LIE_OK)return s;
    lie_io_ticket io_ticket={0};
    lie_io_status queued=lie_io_submit(queue,gather_run,request,sizeof(*request),&io_ticket);
    if(queued==LIE_IO_WOULD_BLOCK&&would_block)*would_block=1;
    s=io_status(queued,e);
    if(s!=LIE_OK) {
        lie_qwen4exp_ple_table_async_release(request->table);return s;
    }
    *ticket=(lie_qwen4exp_ple_table_ticket){.table=request->table,.io=io_ticket};
    return LIE_OK;
}

lie_status lie_qwen4exp_ple_table_gather_submit(lie_io *queue,
    const lie_qwen4exp_ple_table_gather_request *request,
    lie_qwen4exp_ple_table_ticket *ticket,lie_error *e) {
    return lie_qwen4exp_ple_table_gather_try_submit(queue,request,ticket,NULL,e);
}

lie_status lie_qwen4exp_ple_table_gather_release(lie_io *queue,
    lie_qwen4exp_ple_table_ticket ticket,lie_error *e) {
    if(!queue||!ticket.table||ticket.io.owner!=queue||!ticket.io.generation)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE asynchronous gather ticket");
    lie_io_status released=lie_io_release(queue,ticket.io);
    lie_status s=io_status(released,e);if(s!=LIE_OK)return s;
    lie_qwen4exp_ple_table_async_release(ticket.table);
    return LIE_OK;
}
