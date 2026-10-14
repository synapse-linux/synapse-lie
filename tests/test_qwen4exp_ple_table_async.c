/* SPDX-License-Identifier: MIT */
/* Async PLE row gather admission and borrowed-pointer lifetime contract. */
#include "lie/qwen4exp_ple_table.h"
#include <assert.h>
#include <string.h>

struct lie_io_task { uint32_t marker; };
static lie_io_run saved_run;
static unsigned char saved_arguments[sizeof(lie_qwen4exp_ple_table_gather_request)];
static size_t saved_argument_bytes;
static lie_io_status queue_status=LIE_IO_OK;
static lie_status retain_status=LIE_OK;
static uint32_t submits,gathers,expected_count=7;
static lie_status gather_status=LIE_OK;
static uint32_t table_refs,table_releases,io_releases;
static const uint32_t *expected_ids;
static void *expected_output,*expected_scratch;
static lie_row_read_stats *expected_stats;
static const lie_io_batch *expected_io;
static const lie_io_batch task_batch={0};

lie_status lie_qwen4exp_ple_table_gather_layout(const lie_qwen4exp_ple_table *table,
    uint32_t count,size_t *output_bytes,size_t *scratch_bytes,lie_error *e) {
    (void)e;if(!table||count!=expected_count||!output_bytes||!scratch_bytes)return LIE_INVALID;
    *output_bytes=128;*scratch_bytes=256;return LIE_OK;
}
lie_status lie_qwen4exp_ple_table_gather(lie_qwen4exp_ple_table *table,
    const uint32_t *ids,uint32_t count,void *output,size_t output_bytes,
    void *scratch,size_t scratch_bytes,const lie_io_batch *io,
    lie_row_read_stats *stats,lie_error *e) {
    (void)e;
    assert(table&&ids==expected_ids&&count==expected_count&&output==expected_output&&
        output_bytes>=128&&scratch==expected_scratch&&scratch_bytes>=256&&
        stats==expected_stats&&io==expected_io);
    ++gathers;return gather_status;
}
lie_io_status lie_io_submit(lie_io *queue,lie_io_run run,const void *arguments,
    size_t argument_bytes,lie_io_ticket *ticket) {
    assert(queue&&run&&arguments&&ticket&&
        argument_bytes==sizeof(lie_qwen4exp_ple_table_gather_request));
    ++submits;
    if(queue_status==LIE_IO_OK) {
        saved_run=run;saved_argument_bytes=argument_bytes;
        memcpy(saved_arguments,arguments,argument_bytes);
        *ticket=(lie_io_ticket){.owner=queue,.generation=19,.slot=3};
    }
    return queue_status;
}
lie_status lie_qwen4exp_ple_table_async_retain(lie_qwen4exp_ple_table *table,
    lie_error *e) {(void)e;assert(table);if(retain_status==LIE_OK)++table_refs;return retain_status;}
void lie_qwen4exp_ple_table_async_release(lie_qwen4exp_ple_table *table) {
    assert(table&&table_refs);--table_refs;++table_releases;
}
lie_io_status lie_io_take_ticket(lie_io *queue,lie_io_ticket ticket,
    lie_io_result *result) {
    assert(queue&&ticket.owner==queue&&result);
    *result=(lie_io_result){.ticket=ticket,.status=LIE_OK,.invoked=1};
    return LIE_IO_OK;
}
lie_io_status lie_io_release(lie_io *queue,lie_io_ticket ticket) {
    assert(queue&&ticket.owner==queue);++io_releases;return LIE_IO_OK;
}
const lie_io_batch *lie_io_task_batch(const lie_io_task *task) {
    assert(task);return &task_batch;
}

int main(void) {
    int table_marker,queue_marker;
    uint32_t ids[expected_count];unsigned char output[128],scratch[256];
    lie_row_read_stats stats={0};lie_error error={0};
    lie_qwen4exp_ple_table_gather_request request={
        .table=(lie_qwen4exp_ple_table *)&table_marker,.row_ids=ids,
        .count=expected_count,.output=output,.output_bytes=sizeof(output),
        .scratch=scratch,.scratch_bytes=sizeof(scratch),.stats=&stats};
    expected_ids=ids;expected_output=output;expected_scratch=scratch;expected_stats=&stats;
    lie_qwen4exp_ple_table_ticket ticket={.table=(lie_qwen4exp_ple_table *)&table_marker,
        .io={.owner=(const lie_io *)&table_marker,.generation=77,.slot=9}};
    const lie_qwen4exp_ple_table_ticket unchanged=ticket;

    request.output_bytes--;
    assert(lie_qwen4exp_ple_table_gather_submit((lie_io *)&queue_marker,&request,
        &ticket,&error)==LIE_BUFFER_SMALL);
    assert(submits==0&&ticket.io.generation==unchanged.io.generation&&
        ticket.io.slot==unchanged.io.slot&&table_refs==0);
    request.output_bytes++;

    queue_status=LIE_IO_WOULD_BLOCK;
    uint32_t would_block=0;
    assert(lie_qwen4exp_ple_table_gather_try_submit((lie_io *)&queue_marker,
        &request,&ticket,&would_block,&error)==LIE_RESOURCE_LIMIT);
    assert(would_block==1);
    assert(submits==1&&ticket.io.generation==unchanged.io.generation&&
        ticket.io.slot==unchanged.io.slot&&table_refs==0&&table_releases==1);

    queue_status=LIE_IO_OK;retain_status=LIE_RESOURCE_LIMIT;would_block=1;
    assert(lie_qwen4exp_ple_table_gather_try_submit((lie_io *)&queue_marker,
        &request,&ticket,&would_block,&error)==LIE_RESOURCE_LIMIT);
    assert(would_block==0&&submits==1&&table_refs==0);
    retain_status=LIE_OK;

    assert(lie_qwen4exp_ple_table_gather_submit((lie_io *)&queue_marker,&request,
        &ticket,&error)==LIE_OK);
    assert(submits==2&&saved_run&&saved_argument_bytes==sizeof(request)&&table_refs==1);
    assert(ticket.table==request.table&&ticket.io.owner==(const lie_io *)&queue_marker&&
        ticket.io.generation==19&&ticket.io.slot==3);
    struct lie_io_task task={0};
    expected_io=&task_batch;
    assert(saved_run(&task,saved_arguments,saved_argument_bytes,&error)==LIE_OK);
    assert(gathers==1);
    lie_io_result result;
    assert(lie_io_take_ticket((lie_io *)&queue_marker,ticket.io,&result)==LIE_IO_OK);
    assert(lie_qwen4exp_ple_table_gather_release((lie_io *)&queue_marker,ticket,&error)==LIE_OK);
    assert(table_refs==0);
    static const lie_io_batch explicit_batch={0};
    request.row_read_io=&explicit_batch;
    assert(lie_qwen4exp_ple_table_gather_submit((lie_io *)&queue_marker,&request,
        &ticket,&error)==LIE_OK);
    expected_io=&explicit_batch;
    assert(saved_run(&task,saved_arguments,saved_argument_bytes,&error)==LIE_OK);
    assert(gathers==2);
    assert(lie_io_take_ticket((lie_io *)&queue_marker,ticket.io,&result)==LIE_IO_OK);
    assert(lie_qwen4exp_ple_table_gather_release((lie_io *)&queue_marker,ticket,&error)==LIE_OK);
    assert(table_refs==0);
    request.row_read_io=NULL;
    gather_status=LIE_BACKEND_FAILED;
    expected_io=&task_batch;
    assert(lie_qwen4exp_ple_table_gather_submit((lie_io *)&queue_marker,&request,
        &ticket,&error)==LIE_OK);
    assert(saved_run(&task,saved_arguments,saved_argument_bytes,&error)==LIE_BACKEND_FAILED);
    assert(gathers==3);
    assert(lie_io_take_ticket((lie_io *)&queue_marker,ticket.io,&result)==LIE_IO_OK);
    assert(lie_qwen4exp_ple_table_gather_release((lie_io *)&queue_marker,ticket,&error)==LIE_OK);
    assert(io_releases==3&&table_refs==0&&table_releases==4);
    return 0;
}
