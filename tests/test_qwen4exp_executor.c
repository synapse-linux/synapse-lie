/* SPDX-License-Identifier: MIT */
/* CPU contract fixture: simulated completion/IDs, never numerical inference. */
#define main tokenizer_fixture_main
#include "test_qwen_gguf_tokenizer.c"
#undef main
#include "../src/cuda_qwen4exp_executor.c"
static int calls,closed,discarded,fail_forward,cancel_forward;
static int32_t pick=260;
static lie_sequence *running;
static lie_qwen4exp_config config={.vocabulary=263};
const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m){assert(m);return &config;}
lie_status lie_cuda_qwen4exp_runtime_create(const lie_qwen4exp_gguf *m,lie_cuda_qwen4exp_weights *w,
    lie_qwen4exp_ple_table *p,lie_io *i,lie_cuda_memory *a,const lie_cuda_qwen4exp_runtime_options *o,
    lie_cuda_qwen4exp_runtime **r,lie_error *e) {
    (void)m;(void)w;(void)p;(void)i;(void)a;(void)o;(void)e;*r=(void *)&calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_begin_slot_window(lie_cuda_qwen4exp_runtime *r,uint32_t slot,
    const int32_t *t,uint32_t n,uint32_t mode,uint32_t logits,lie_error *e) {
    (void)e;assert(r&&slot==0&&t&&n&&logits&&(mode==LIE_CUDA_QMM_PREFILL||mode==LIE_CUDA_QMM_DECODE));
    ++calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_advance(lie_cuda_qwen4exp_runtime *r,uint32_t *ready,lie_error *e) {
    (void)e;assert(r);if(cancel_forward)lie_sequence_cancel(running);
    *ready=1;return fail_forward?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_io_drain(lie_cuda_qwen4exp_runtime *r,lie_error *e){(void)e;assert(r);return LIE_OK;}
int lie_cuda_qwen4exp_runtime_io_fd(const lie_cuda_qwen4exp_runtime *r,unsigned k){(void)r;(void)k;return -1;}
lie_status lie_cuda_qwen4exp_runtime_snapshot(lie_cuda_qwen4exp_runtime *r,lie_cuda_qwen4exp_runtime_status *s,lie_error *e) {
    (void)e;assert(r);*s=(lie_cuda_qwen4exp_runtime_status){.phase=LIE_QWEN4EXP_RUNTIME_READY};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_runtime_logits_discard(lie_cuda_qwen4exp_runtime *r,lie_error *e){(void)e;assert(r);++discarded;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_argmax(lie_cuda_qwen4exp_runtime *r,int32_t *t,lie_error *e){(void)e;assert(r);*t=pick;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_close(lie_cuda_qwen4exp_runtime **r,lie_error *e){(void)e;assert(*r);*r=NULL;++closed;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_sampling_configure(lie_cuda_qwen4exp_runtime *r,const lie_cuda_qwen4exp_sampling_options *o,lie_error *e){(void)r;(void)o;(void)e;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_sampling_begin(lie_cuda_qwen4exp_runtime *r,lie_error *e){(void)r;(void)e;return LIE_OK;}
lie_status lie_cuda_qwen4exp_runtime_sampling_advance(lie_cuda_qwen4exp_runtime *r,uint32_t *ready,int32_t *t,lie_error *e){(void)r;(void)e;*ready=1;*t=pick;return LIE_OK;}
int lie_cuda_qwen4exp_runtime_sampling_fd(const lie_cuda_qwen4exp_runtime *r,unsigned k){(void)r;(void)k;return -1;}
static void *wrong_thread(void *q) {
    lie_decode_result out;lie_error e={0};assert(lie_sequence_decode(q,&out,&e)==LIE_WRONG_OWNER);return NULL;
}
int main(void) {
    char path[]="/tmp/lie-executor-fixture-XXXXXX";int fd=mkstemp(path);assert(fd>=0);close(fd);fixture(path);
    lie_model m={.owner=pthread_self(),.model=(void *)&config};lie_error e={0};
    m.plan.resolved.context=32;m.plan.resolved.chunk=4;
    assert(lie_gguf_open(path,&m.file,&e)==LIE_OK);
    assert(lie_qwen_gguf_tokenizer_create(m.file,1048576,&m.tokenizer,&e)==LIE_OK);
    lie_sequence *q=NULL;assert(lie_sequence_create(&m,&q,&e)==LIE_OK);running=q;
    lie_generation_options generation=q->generation;
    lie_penalty_options_init(&generation.penalties);
    generation.penalties.set=LIE_PENALTY_FIELDS;
    assert(lie_sequence_configure(q,&generation,&e)==LIE_OK);
    generation.penalties.repeat_penalty=1.1f;
    assert(lie_sequence_configure(q,&generation,&e)==LIE_UNSUPPORTED);
    generation.penalties.repeat_penalty=1.0f;
    assert(lie_sequence_configure(q,&generation,&e)==LIE_OK);
    int32_t ids[]={97,98,99,100,101};
    assert(lie_sequence_prefill(q,ids,5,&e)==LIE_INVALID&&calls==0);
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_OK&&calls==1);
    int32_t wrong[]={97,99,99};
    assert(lie_sequence_prefill(q,wrong,3,&e)==LIE_INVALID&&calls==1);
    assert(lie_sequence_prefill(q,ids,3,&e)==LIE_OK&&calls==2&&discarded==1);
    pthread_t thread;assert(!pthread_create(&thread,NULL,wrong_thread,q));assert(!pthread_join(thread,NULL));
    lie_decode_result out={0};assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.emitted&&out.token==260&&out.position==4&&calls==2);
    assert(lie_sequence_force_next_token(q,97,&e)==LIE_OK);
    assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.token==97&&out.position==5&&calls==3);
    pick=256;assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.stop&&!out.emitted&&out.position==5);
    int32_t terminal=-1;assert(lie_sequence_terminal_token(q,&terminal,&e)==LIE_OK&&terminal==256);
    assert(lie_sequence_close(&q,&e)==LIE_OK&&!q&&!m.sequence&&closed==1);
    assert(lie_sequence_create(&m,&q,&e)==LIE_OK);running=q;
    assert(lie_sequence_set_eos_policy(q,LIE_EOS_IGNORE,&e)==LIE_OK);
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_OK);
    assert(lie_sequence_decode(q,&out,&e)==LIE_OK&&out.emitted&&!out.stop&&out.token==256);
    assert(lie_sequence_close(&q,&e)==LIE_OK);
    assert(lie_sequence_create(&m,&q,&e)==LIE_OK);running=q;cancel_forward=1;
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_CANCELLED);
    out.token=-77;assert(lie_sequence_decode(q,&out,&e)==LIE_CANCELLED&&out.token==-77);
    assert(lie_sequence_close(&q,&e)==LIE_OK);cancel_forward=0;
    assert(lie_sequence_create(&m,&q,&e)==LIE_OK);running=q;fail_forward=1;
    assert(lie_sequence_prefill(q,ids,2,&e)==LIE_BACKEND_FAILED&&m.failed);
    assert(lie_sequence_decode(q,&out,&e)==LIE_BACKEND_FAILED);
    assert(lie_sequence_close(&q,&e)==LIE_OK);
    lie_qwen_gguf_tokenizer_close(&m.tokenizer);lie_gguf_close(&m.file);assert(!unlink(path));
    return 0;
}
