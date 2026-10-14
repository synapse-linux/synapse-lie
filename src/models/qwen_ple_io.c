/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ple_io.h"
#include <stdio.h>
#include <string.h>
lie_status lie_qwen_ple_read_run(const lie_io_task *task,void *args,size_t bytes,lie_error *e) {
    if(!args || bytes!=sizeof(lie_qwen_ple_read)) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid PLE I/O descriptor");
        return LIE_INVALID;
    }
    lie_qwen_ple_read *r=args;memset(&r->stats,0,sizeof(r->stats));
    if(lie_io_task_cancelled(task))return LIE_CANCELLED;
    return lie_qwen_ple_weights_gather_with_io(r->weights,r->ids,r->count,r->output,r->output_bytes,
                                     r->scratch,r->scratch_bytes,&r->stats,lie_io_task_batch(task),e);
}
