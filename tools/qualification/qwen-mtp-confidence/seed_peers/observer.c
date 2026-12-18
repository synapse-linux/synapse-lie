/* SPDX-License-Identifier: MIT */
/* Test-only. Observe the actual completion of each subgroup, without changing its inputs. */
#include "lie/inference.h"
#include "lie/qwen_session_control.h"
#include "lie/qwen_mtp_length.h"
#include <stdio.h>
static _Thread_local size_t ready,initial,batched,batches;
bool __real_lie_qwen_mtp_split_seeds(const lie_qwen_mtp_length *const *,size_t,lie_qwen_mtp_seed_groups *);
bool __wrap_lie_qwen_mtp_split_seeds(const lie_qwen_mtp_length *const *rows,size_t count,
                                    lie_qwen_mtp_seed_groups *g) {
    bool split=__real_lie_qwen_mtp_split_seeds(rows,count,g);
    if(split) {
        ready+=g->ready_count;
        initial+=g->initial_count;
    }
    return split;
}
bool __real_lie_qwen_batch_complete(lie_qwen_batch_kind,const lie_qwen_batch_completion_row *,
    size_t,const lie_qwen_batch_completion_operations *,void *);
bool __wrap_lie_qwen_batch_complete(lie_qwen_batch_kind kind,const lie_qwen_batch_completion_row *rows,
    size_t count,const lie_qwen_batch_completion_operations *ops,void *ctx) {
    bool ok=__real_lie_qwen_batch_complete(kind,rows,count,ops,ctx);
    if(ok && kind==LIE_QWEN_BATCH_DECODE) {batched+=count; ++batches;}
    return ok;
}
lie_status __real_lie_inference_run(lie_inference_batch *,lie_error *);
#ifdef G01_DECODE_WAITS
void g01_decode_start(size_t);
void g01_decode_end(void);
#endif
lie_status __wrap_lie_inference_run(lie_inference_batch *b,lie_error *e) {
    ready=initial=batched=batches=0;
#ifdef G01_DECODE_WAITS
    g01_decode_start(b->selected);
#endif
    lie_status status=__real_lie_inference_run(b,e);
#ifdef G01_DECODE_WAITS
    g01_decode_end();
#endif
    if(ready || initial)
        fprintf(stderr,"G01_SEED selected=%zu ready=%zu initial=%zu batches=%zu batched=%zu status=%d\n",
            b->selected,ready,initial,batches,batched,(int)status);
    return status;
}
