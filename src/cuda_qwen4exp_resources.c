/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_resources.h"
#include "cuda_qwen4exp_weights_internal.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#if LIE_SPARK_IQ2_FIXED2048_PREFILL
#include "cuda_spark_iq2_header_cache.h"
#endif
#if LIE_SPARK_Q2_FIXED2048_PREFILL
#include "cuda_spark_q2_native_params.h"
#endif
struct lie_cuda_qwen4exp_resources {
    pthread_t owner;
    lie_cuda_qwen4exp_resources_view view;
    lie_cuda_direct_reader *reader;
    unsigned ready,closing;
};
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status owner(lie_cuda_qwen4exp_resources *r,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing Qwen4Exp resources");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Qwen4Exp resources belong to their creator");
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_resources_create(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_resources_options *o,lie_cuda_qwen4exp_resources **out,
    lie_error *e) {
    return lie_cuda_qwen4exp_resources_create_gdn(model,o,1u,out,e);
}
lie_status lie_cuda_qwen4exp_resources_create_gdn(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_resources_options *o,uint32_t gdn_admitted,
    lie_cuda_qwen4exp_resources **out,lie_error *e) {
    if(!model||!o||!out||*out||o->abi_version!=LIE_CUDA_QWEN4EXP_RESOURCES_ABI||
       o->struct_bytes!=sizeof(*o)||!o->reader_budget_bytes||!o->memory_events||
       gdn_admitted>1u)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp resource admission");
    lie_cuda_qwen4exp_resources *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp resource owner");
    r->owner=pthread_self();*out=r;
    lie_status s=lie_cuda_memory_create_queued(&o->memory,o->memory_events,&r->view.memory,e);
#if LIE_SPARK_IQ2_FIXED2048_PREFILL
    if (s == LIE_OK) s = lie_cuda_iq2_prefill_prepare(e);
#endif
#if LIE_SPARK_Q2_FIXED2048_PREFILL
    if (s == LIE_OK) s = lie_cuda_q2_native_params_prepare(e);
#endif
    if(s==LIE_OK)s=lie_cuda_direct_reader_create(r->view.memory,o->reader_budget_bytes,&r->reader,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_weights_create_gdn(model,
        lie_cuda_direct_reader_reader(r->reader),r->view.memory,&o->weights,
        gdn_admitted,&r->view.weights,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_weights_load(r->view.weights,e);
    if(s==LIE_OK)s=lie_cuda_direct_reader_synchronize(r->reader,e);
    if(s==LIE_OK)s=lie_qwen4exp_ple_table_create(model,&o->ple,&r->view.table,e);
    if(s==LIE_OK&&lie_io_create(&o->io,&r->view.io)!=LIE_IO_OK)
        s=fail(e,LIE_BACKEND_FAILED,"Cannot create admitted Qwen4Exp I/O pool");
    if(s==LIE_OK)r->ready=1u;
    return s;
}
lie_status lie_cuda_qwen4exp_resources_borrow(lie_cuda_qwen4exp_resources *r,
    lie_cuda_qwen4exp_resources_view *v,lie_error *e) {
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    if(!v||!r->ready||r->closing)
        return fail(e,LIE_INVALID,"Qwen4Exp resources are not available for a new borrower");
    *v=r->view;return LIE_OK;
}
int lie_cuda_qwen4exp_resources_fd(const lie_cuda_qwen4exp_resources *r) {
    return r&&r->view.io?lie_io_fd(r->view.io):-1;
}
lie_status lie_cuda_qwen4exp_resources_retire_step(lie_cuda_qwen4exp_resources **out,
    lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp resource handle");
    if(!*out)return LIE_OK;
    lie_cuda_qwen4exp_resources *r=*out;
    lie_status s=owner(r,e);if(s!=LIE_OK)return s;
    r->closing=1u;
    if(r->view.io) {
        if(lie_io_stop(r->view.io)!=LIE_IO_OK||lie_io_drain(r->view.io)!=LIE_IO_OK)
            return fail(e,LIE_BACKEND_FAILED,"Cannot stop Qwen4Exp I/O pool");
        lie_io_state state={0};
        if(lie_io_snapshot(r->view.io,&state)!=LIE_IO_OK)
            return fail(e,LIE_BACKEND_FAILED,"Cannot observe Qwen4Exp I/O retirement");
        if(!state.worker_done)return LIE_OK;
        if(lie_io_close(&r->view.io)!=LIE_IO_OK)
            return fail(e,LIE_BACKEND_FAILED,"Cannot close Qwen4Exp I/O pool");
    }
    if(r->view.table) {
        s=lie_qwen4exp_ple_table_close(&r->view.table,e);if(s!=LIE_OK)return s;
    }
    if(r->view.weights) {
        s=lie_cuda_qwen4exp_weights_close(&r->view.weights,e);if(s!=LIE_OK)return s;
    }
    if(r->reader) {
        s=lie_cuda_direct_reader_close(&r->reader,e);if(s!=LIE_OK)return s;
    }
    if(r->view.memory) {
        s=lie_cuda_memory_empty(r->view.memory,e);
        if(s==LIE_OK)s=lie_cuda_memory_close(&r->view.memory,e);
        if(s!=LIE_OK)return s;
    }
    free(r);*out=NULL;return LIE_OK;
}
