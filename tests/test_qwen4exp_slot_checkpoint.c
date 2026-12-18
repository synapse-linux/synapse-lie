/* SPDX-License-Identifier: MIT */
/* CPU fixture. Exercises ownership and copy boundaries with no CUDA device. */
#include "../src/cuda_qwen4exp_runtime.c"
#include <assert.h>

static lie_cuda_qwen_state_status records[8];
static unsigned copies;
cudaError_t cudaGetDevice(int *device){*device=0;return cudaSuccess;}
const char *cudaGetErrorString(cudaError_t code){(void)code;return "fixture";}
cudaError_t cudaMemcpy(void *dst,const void *src,size_t bytes,int direction) {
    assert(direction==cudaMemcpyHostToDevice);
    ++copies;memcpy(dst,src,bytes);return cudaSuccess;
}
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *s,
    lie_cuda_qwen_state_status *out,lie_error *e) {
    (void)e;*out=*(lie_cuda_qwen_state_status *)(void *)s;return LIE_OK;
}

int main(void) {
    lie_cuda_qwen4exp_runtime *r=calloc(1,sizeof(*r));assert(r);
    lie_cuda_qwen_state *slots[8],*borrow=NULL;
    for(unsigned i=0;i<8;i++) {
        records[i].phase=LIE_QWEN_STATE_IDLE;records[i].position=11u+i;
        slots[i]=(lie_cuda_qwen_state *)(void *)&records[i];
    }
    r->owner=pthread_self();r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;
    r->state_count=r->state_slots=8;r->states=slots;
    r->state=slots[1];r->active_slot=1;
    lie_error e={0};
    assert(lie_cuda_qwen4exp_runtime_checkpoint_state(r,&borrow,&e)!=LIE_OK);
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot(r,8,19,&borrow,&e)!=LIE_OK);
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot(r,7,12,&borrow,&e)!=LIE_OK);
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot(r,7,0,&borrow,&e)!=LIE_OK);
    assert(!borrow);
#define BUSY(field) do { (field)=1; \
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot(r,7,18,&borrow,&e)!=LIE_OK); \
    assert(!borrow); (field)=0; } while(0)
    BUSY(r->sampling_active);BUSY(r->closing);BUSY(r->grammar_pending);
    BUSY(r->cohort_count);BUSY(records[7].holds);
#undef BUSY
    r->phase=LIE_QWEN4EXP_RUNTIME_READY;
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot(r,7,18,&borrow,&e)!=LIE_OK);
    r->phase=LIE_QWEN4EXP_RUNTIME_IDLE;
    for(unsigned i=0;i<8;i++) {
        assert(lie_cuda_qwen4exp_runtime_checkpoint_slot(r,i,11+i,&borrow,&e)==LIE_OK);
        assert(borrow==slots[i]&&r->state==slots[1]);
    }
    uint16_t device[3]={0};
    r->vocabulary=3;
    r->compute.head.logits.data=device;r->compute.head.logits.bytes=sizeof(device);
    float head[]={1.0f,-2.0f,0.1f};
    records[7].position=0;
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot(r,7,0,&borrow,&e)==LIE_OK);
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot_logits_write(r,7,18,head,3,&e)!=LIE_OK);
    records[7].position=18;
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot_logits_write(r,7,18,head,3,&e)!=LIE_OK);
    head[2]=0.5f;
    assert(lie_cuda_qwen4exp_runtime_checkpoint_logits_write(r,head,3,&e)!=LIE_OK);
    assert(!copies&&r->phase==LIE_QWEN4EXP_RUNTIME_IDLE&&r->active_slot==1);
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot_logits_write(r,7,18,head,3,&e)==LIE_OK);
    assert(copies==1&&device[0]==0x3f80&&device[1]==0xc000&&device[2]==0x3f00);
    assert(r->phase==LIE_QWEN4EXP_RUNTIME_READY&&r->committed&&r->wants_logits);
    assert(r->active_slot==7&&r->state==slots[7]&&records[1].position==12);
    assert(lie_cuda_qwen4exp_runtime_checkpoint_slot_logits_write(r,1,12,head,3,&e)!=LIE_OK);
    assert(copies==1&&r->state==slots[7]);
    free(r);return 0;
}
