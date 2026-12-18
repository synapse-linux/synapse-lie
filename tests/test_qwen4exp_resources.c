/* SPDX-License-Identifier: MIT */
/* Lifecycle fixture only: no model payload, CUDA operations or inference. */
#include "lie/cuda_qwen4exp_resources.h"
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
static int step,fail_start,fail_close,worker_done,live_memory,live_reader,live_weights,live_table,live_io;
static int id_memory,id_reader,id_weights,id_table,id_io,id_model,id_raw;
static uint32_t gdn_choice;
static lie_status next(void) {return ++step==fail_start?LIE_BACKEND_FAILED:LIE_OK;}
lie_status lie_cuda_memory_create_queued(const lie_cuda_memory_options *o,uint32_t n,lie_cuda_memory **v,lie_error *e) {
    (void)e;assert(o&&n==128u);*v=(void *)&id_memory;live_memory=1;return next();
}
lie_status lie_cuda_direct_reader_create(lie_cuda_memory *m,uint64_t b,lie_cuda_direct_reader **v,lie_error *e) {
    (void)e;assert(m&&(b==4096u));*v=(void *)&id_reader;live_reader=1;return next();
}
lie_direct_reader *lie_cuda_direct_reader_reader(lie_cuda_direct_reader *r) {assert(r);return (void *)&id_raw;}
lie_status lie_cuda_qwen4exp_weights_create_gdn(const lie_qwen4exp_gguf *m,lie_direct_reader *r,lie_cuda_memory *a,const lie_cuda_qwen4exp_weights_options *o,uint32_t gdn_admitted,lie_cuda_qwen4exp_weights **w,lie_error *e) {
    (void)e;assert(m&&r&&a&&o);gdn_choice=gdn_admitted;*w=(void *)&id_weights;live_weights=1;return next();
}
lie_status lie_cuda_qwen4exp_weights_load(lie_cuda_qwen4exp_weights *w,lie_error *e) {(void)e;assert(w);return next();}
lie_status lie_cuda_direct_reader_synchronize(lie_cuda_direct_reader *r,lie_error *e) {(void)e;assert(r);return next();}
lie_status lie_qwen4exp_ple_table_create(const lie_qwen4exp_gguf *m,const lie_qwen4exp_ple_table_options *o,lie_qwen4exp_ple_table **t,lie_error *e) {
    (void)e;assert(m&&o);*t=(void *)&id_table;live_table=1;return next();
}
lie_io_status lie_io_create(const lie_io_options *o,lie_io **i) {assert(o);*i=(void *)&id_io;live_io=1;return next()==LIE_OK?LIE_IO_OK:LIE_IO_FAILED;}
lie_io_status lie_io_stop(lie_io *i) {assert(i&&live_io);return LIE_IO_OK;}
lie_io_status lie_io_drain(lie_io *i) {assert(i&&live_io);return LIE_IO_OK;}
lie_io_status lie_io_snapshot(lie_io *i,lie_io_state *s) {assert(i);*s=(lie_io_state){.worker_done=worker_done};return LIE_IO_OK;}
int lie_io_fd(const lie_io *i) {assert(i);return 17;}
lie_io_status lie_io_close(lie_io **i) {
    assert(*i&&worker_done);if(fail_close==1)return LIE_IO_FAILED;
    *i=NULL;live_io=0;return LIE_IO_OK;
}
lie_status lie_qwen4exp_ple_table_close(lie_qwen4exp_ple_table **t,lie_error *e) {
    (void)e;assert(*t&&!live_io&&live_memory);if(fail_close==2)return LIE_BACKEND_FAILED;
    *t=NULL;live_table=0;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_close(lie_cuda_qwen4exp_weights **w,lie_error *e) {
    (void)e;assert(*w&&!live_table&&live_reader&&live_memory);if(fail_close==3)return LIE_BACKEND_FAILED;
    *w=NULL;live_weights=0;return LIE_OK;
}
lie_status lie_cuda_direct_reader_close(lie_cuda_direct_reader **r,lie_error *e) {
    (void)e;assert(*r&&!live_weights&&live_memory);if(fail_close==4)return LIE_BACKEND_FAILED;
    *r=NULL;live_reader=0;return LIE_OK;
}
lie_status lie_cuda_memory_empty(lie_cuda_memory *m,lie_error *e) {
    (void)e;assert(m&&!live_reader&&!live_weights&&!live_table&&!live_io);
    return fail_close==5?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_memory_close(lie_cuda_memory **m,lie_error *e) {
    (void)e;assert(*m&&!live_reader);if(fail_close==6)return LIE_BACKEND_FAILED;
    *m=NULL;live_memory=0;return LIE_OK;
}
static void *foreign(void *arg) {
    lie_cuda_qwen4exp_resources *r=arg;lie_error e={0};
    lie_cuda_qwen4exp_resources_view v;
    assert(lie_cuda_qwen4exp_resources_borrow(r,&v,&e)==LIE_WRONG_OWNER);
    assert(lie_cuda_qwen4exp_resources_retire_step(&r,&e)==LIE_WRONG_OWNER);
    assert(r==arg);return NULL;
}
int main(void) {
    const lie_cuda_qwen4exp_resources_options o={
        .abi_version=LIE_CUDA_QWEN4EXP_RESOURCES_ABI,.struct_bytes=sizeof(o),
        .memory_events=128u,.reader_budget_bytes=4096u};
    lie_error e={0};lie_cuda_qwen4exp_resources_view v;
    for(int failure=1;failure<=7;++failure) {
        step=0;fail_start=failure;worker_done=1;
        lie_cuda_qwen4exp_resources *r=NULL;
        assert(lie_cuda_qwen4exp_resources_create((void *)&id_model,&o,&r,&e)==LIE_BACKEND_FAILED);
        assert(r&&step==failure);
        assert(lie_cuda_qwen4exp_resources_borrow(r,&v,&e)==LIE_INVALID);
        assert(lie_cuda_qwen4exp_resources_retire_step(&r,&e)==LIE_OK&&!r);
        assert(!live_memory&&!live_reader&&!live_weights&&!live_table&&!live_io);
    }
    for(int failure=1;failure<=6;++failure) {
        step=fail_start=0;worker_done=0;lie_cuda_qwen4exp_resources *r=NULL;
        assert(lie_cuda_qwen4exp_resources_create((void *)&id_model,&o,&r,&e)==LIE_OK);
        assert(lie_cuda_qwen4exp_resources_borrow(r,&v,&e)==LIE_OK);
        assert(gdn_choice==1u);
        assert(v.memory&&v.weights&&v.table&&v.io);
        pthread_t t;assert(!pthread_create(&t,NULL,foreign,r));assert(!pthread_join(t,NULL));
        assert(lie_cuda_qwen4exp_resources_retire_step(&r,&e)==LIE_OK&&r);
        assert(live_memory&&live_reader&&live_weights&&live_table&&live_io);
        assert(lie_cuda_qwen4exp_resources_fd(r)==17);
        assert(lie_cuda_qwen4exp_resources_borrow(r,&v,&e)==LIE_INVALID);
        worker_done=1;fail_close=failure;
        assert(lie_cuda_qwen4exp_resources_retire_step(&r,&e)==LIE_BACKEND_FAILED&&r);
        assert(live_memory);fail_close=0;
        assert(lie_cuda_qwen4exp_resources_retire_step(&r,&e)==LIE_OK&&!r);
        assert(lie_cuda_qwen4exp_resources_retire_step(&r,&e)==LIE_OK);
    }
    step=0;
    lie_cuda_qwen4exp_resources *r=NULL;
    assert(lie_cuda_qwen4exp_resources_create_gdn((void *)&id_model,&o,2u,&r,&e)==LIE_INVALID);
    assert(!r&&step==0);
    assert(lie_cuda_qwen4exp_resources_create_gdn((void *)&id_model,&o,0u,&r,&e)==LIE_OK);
    assert(gdn_choice==0u);
    assert(lie_cuda_qwen4exp_resources_retire_step(&r,&e)==LIE_OK&&!r);
    return 0;
}
