/* SPDX-License-Identifier: MIT */
/* CPU plumbing exercise for the isolated observer with synthetic outcomes. */
#include "lie/inference.h"
#include "lie/qwen_session_control.h"
#include "lie/qwen_mtp_length.h"
#include <assert.h>

lie_status __wrap_lie_inference_run(lie_inference_batch *,lie_error *);
lie_status __wrap_lie_qwen_decode_prepare(lie_qwen_mtp_length *,lie_qwen_decode_prepare_state *,
    lie_qwen_decode_prepare_leaf,void *,lie_error *);
lie_status __real_lie_qwen_decode_prepare(lie_qwen_mtp_length *length,
    lie_qwen_decode_prepare_state *row, lie_qwen_decode_prepare_leaf leaf,void *context,lie_error *err) {
    (void)length;(void)leaf;(void)err;
    const lie_inference_row *r=context;
    row->anchor=r->burst.tokens[0];
    row->base=r->position;
    row->width=row->max_tokens;
    return LIE_OK;
}
lie_status __real_lie_inference_run(lie_inference_batch *batch,lie_error *e) {
    for(size_t i=0;i<batch->count;++i) {
        lie_inference_row *r=&batch->rows[i];
        if(!r->selected || r->step_tokens==1)continue;
        lie_qwen_mtp_length l={0};
        lie_qwen_decode_prepare_state state={.has_batch_drafts=true,.batch_drafts=1,.max_tokens=2};
        assert(__wrap_lie_qwen_decode_prepare(&l,&state,NULL,r,e)==LIE_OK);
    }
    return LIE_OK;
}
int main(void) {
    int flow[8];
    lie_inference_row rows[8]={0};
    lie_inference_batch batch={rows,8,8};
    for(int i=0;i<8;i++){
        rows[i]=(lie_inference_row){.selected=true,.flow=(void*)&flow[i],.position=2048,
            .step_tokens=2,.reservation={.tokens=2},.burst={.emitted=1,.drafted=1,.tokens={50+i},.position=2049}};
    }
    assert(__wrap_lie_inference_run(&batch,NULL)==LIE_OK);
    for(int i=7;i>=0;i--){
        rows[i].position++;
        rows[i].reservation.tokens=rows[i].step_tokens=1;
        rows[i].burst=(lie_mtp_outcome){.emitted=1,.tokens={55+i},.position=2050};
        batch=(lie_inference_batch){&rows[i],1,1};
        assert(__wrap_lie_inference_run(&batch,NULL)==LIE_OK);
    }
}
