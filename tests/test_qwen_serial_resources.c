/* SPDX-License-Identifier: MIT */
/* Actual resource lifetimes over inert metadata endpoints; no model or GPU. */
#define LIE_QWEN_GDN_FIXTURE_MAIN prior_serial_gdn_fixture_main
#include "test_qwen_gdn.c"
#include "cuda_qwen_serial_resources_internal.h"
#include "cuda_qwen_slots_internal.h"
static lie_qwen_mlx_config serial_config;
static uint32_t weight_pins;
static lie_cuda_qwen_weights *const weight_owner=(lie_cuda_qwen_weights *)(uintptr_t)0x6100;
static const lie_qwen_model_weights *const catalogue=(const lie_qwen_model_weights *)(uintptr_t)0x6200;
const lie_qwen_model_weights *lie_cuda_qwen_weights_catalogue(const lie_cuda_qwen_weights *w) {assert(w==weight_owner);return catalogue;}
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *w) {assert(w==catalogue);return &serial_config;}
lie_status lie_cuda_qwen_weights_pin(lie_cuda_qwen_weights *w,lie_error *e) {
    (void)e;assert(w==weight_owner);if(fault())return LIE_BACKEND_FAILED;++weight_pins;return LIE_OK;
}
lie_status lie_cuda_qwen_weights_unpin(lie_cuda_qwen_weights *w,lie_error *e) {
    (void)e;assert(w==weight_owner && weight_pins);if(fault())return LIE_BACKEND_FAILED;--weight_pins;return LIE_OK;
}
static lie_cuda_qwen_serial_resource_options serial_options(void) {
    return (lie_cuda_qwen_serial_resource_options){1,sizeof(lie_cuda_qwen_serial_resource_options),1024,6,64,0,
        UINT64_MAX,UINT64_MAX,UINT64_MAX};
}
static void serial_cleanup(lie_cuda_qwen_serial_resources **p) {
    fail_at=0;assert(lie_cuda_qwen_serial_resources_close(p,NULL)==LIE_OK && !*p);
}
static void *foreign_serial(void *p) {
    lie_cuda_qwen_serial_resource_status s;
    assert(lie_cuda_qwen_serial_resources_snapshot(p,&s,NULL)==LIE_WRONG_OWNER);return NULL;
}
int main(void) {
    serial_config=configuration();serial_config.layers=2;
    serial_config.layer_types[0]=LIE_QWEN_LINEAR;serial_config.layer_types[1]=LIE_QWEN_ATTENTION;serial_config.mtp_layers=1;
    lie_cuda_qwen_serial_resource_options o=serial_options();lie_cuda_qwen_serial_resource_layout z,tz;
    assert(lie_cuda_qwen_serial_resources_plan(&serial_config,&o,0,&z,NULL)==LIE_OK);
    assert(z.max_rows==8 && z.state.state.rows==8 && z.state.state.initial_capacity==1024 && !z.state.gdn.core.max_rows);
    assert(z.buffers.roles[LIE_QWB_DECODE].options.rows==8 && z.buffers.roles[LIE_QWB_DECODE].options.moe_prefill==1);
    assert(z.buffers.roles[LIE_QWB_DRAFT].options.rows==8 && !z.buffers.roles[LIE_QWB_DRAFT].options.moe_prefill);
    assert(z.buffers.roles[LIE_QWB_PREFILL].options.rows==64);
    assert(lie_cuda_qwen_serial_resources_plan(&serial_config,&o,1,&tz,NULL)==LIE_OK && !tz.buffers.present[0] && tz.state.state.has_mtp);
    o.depth=15;assert(lie_cuda_qwen_serial_resources_plan(&serial_config,&o,0,&z,NULL)==LIE_OK && z.max_rows==16);
    o=serial_options();assert(lie_cuda_qwen_serial_resources_plan(&serial_config,&o,0,&z,NULL)==LIE_OK);
    lie_cuda_memory *m=memory();lie_cuda_qwen_serial_resources *p=NULL,*q=NULL;
    for(unsigned kind=0;kind<3;++kind) {
        lie_cuda_qwen_serial_resource_options bad=o;
        if(kind==0)bad.device_budget_bytes=z.device_bytes-1;
        if(kind==1)bad.pinned_budget_bytes=z.pinned_bytes-1;
        if(kind==2)bad.metadata_budget_bytes=z.metadata_bytes-1;
        calls=0;assert(lie_cuda_qwen_serial_resources_create(weight_owner,m,&bad,&p,NULL)==LIE_RESOURCE_LIMIT && !p && !calls);
    }
    unsigned before=syncs;
    assert(lie_cuda_qwen_serial_resources_create(weight_owner,m,&o,&p,NULL)==LIE_OK && syncs==before && events==3 && streams==1 && weight_pins==1);
    assert(!p->state->buffers && !p->state->gdn && !p->state->gdn_held);
    assert(lie_cuda_qwen_serial_resources_twin(p,&q,NULL)==LIE_OK && syncs==before && events==3 && weight_pins==1);
    assert(q->state_view.states[0].conv.data!=p->state_view.states[0].conv.data && q->state_view.states[0].rec.data!=p->state_view.states[0].rec.data);
    p->state->states[0].cur[0]=1;p->state->states[0].history[0]=7;
    assert(!q->state->states[0].cur[0] && q->state->states[0].history[0]==serial_config.ple_eos);
    lie_cuda_qwen_serial_resource_view view,twin_view;lie_cuda_qwen_serial_resource_ticket ticket,tt;
    assert(lie_cuda_qwen_serial_resources_borrow(q,&twin_view,&tt,NULL)==LIE_OK);
    assert(twin_view.buffers[0].tensors[LIE_QWB_H].data==p->buffer_views[0].tensors[LIE_QWB_H].data);
    assert(twin_view.buffers[2].tensors[LIE_QWB_H].data==p->buffer_views[2].tensors[LIE_QWB_H].data && !twin_view.buffers[1].layout);
    assert(lie_cuda_qwen_serial_resources_borrow(p,&view,&ticket,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen_serial_resources_close(&q,NULL)==LIE_INVALID && q);
    assert(lie_cuda_qwen_serial_resources_retire(q,tt,NULL)==LIE_OK);
    assert(lie_cuda_qwen_serial_resources_retire(q,tt,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen_serial_resources_close(&p,NULL)==LIE_INVALID && p);
    assert(lie_cuda_qwen_serial_resources_borrow(p,&view,&ticket,NULL)==LIE_OK);
    lie_cuda_qwen_serial_resources *extra=NULL;
    assert(lie_cuda_qwen_serial_resources_twin(p,&extra,NULL)==LIE_INVALID && !extra);
    tt=ticket;++tt.generation;assert(lie_cuda_qwen_serial_resources_retire(p,tt,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen_serial_resources_retire(p,ticket,NULL)==LIE_OK);
    assert(lie_cuda_qwen_serial_resources_borrow(p,(lie_cuda_qwen_serial_resource_view *)p->state->states,&ticket,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen_serial_resources_snapshot(p,(lie_cuda_qwen_serial_resource_status *)q->state_view.states[0].history,NULL)==LIE_INVALID);
    device=1;lie_cuda_qwen_serial_resource_status snapshot;
    assert(lie_cuda_qwen_serial_resources_snapshot(p,&snapshot,NULL)==LIE_WRONG_OWNER);device=0;
    pthread_t thread;assert(!pthread_create(&thread,NULL,foreign_serial,p) && !pthread_join(thread,NULL));
    assert(lie_cuda_qwen_serial_resources_snapshot(p,&snapshot,NULL)==LIE_OK && snapshot.children==1 && snapshot.reserved_device_bytes==z.device_bytes+tz.device_bytes);
    serial_cleanup(&q);
    assert(lie_cuda_qwen_serial_resources_snapshot(p,&snapshot,NULL)==LIE_OK && !snapshot.children && snapshot.reserved_device_bytes==z.device_bytes);
    serial_cleanup(&p);assert(!weight_pins);clean(&m);
    /* Admit all primary bytes exactly, so a twin refuses before allocation. */
    o.device_budget_bytes=z.device_bytes;o.pinned_budget_bytes=z.pinned_bytes;o.metadata_budget_bytes=z.metadata_bytes;
    m=memory();assert(lie_cuda_qwen_serial_resources_create(weight_owner,m,&o,&p,NULL)==LIE_OK);
    assert(lie_cuda_qwen_serial_resources_twin(p,&q,NULL)==LIE_RESOURCE_LIMIT && !q);
    serial_cleanup(&p);clean(&m);o=serial_options();
    /* Every ordered lifetime failure keeps a retryable owner/reservation. */
    m=memory();calls=0;assert(lie_cuda_qwen_serial_resources_create(weight_owner,m,&o,&p,NULL)==LIE_OK);unsigned create_calls=calls;
    calls=0;assert(lie_cuda_qwen_serial_resources_twin(p,&q,NULL)==LIE_OK);unsigned twin_calls=calls;
    calls=0;serial_cleanup(&q);unsigned twin_close_calls=calls;
    calls=0;serial_cleanup(&p);unsigned close_calls=calls;clean(&m);
    for(unsigned i=1;i<=create_calls;++i) {
        m=memory();calls=0;fail_at=i;assert(lie_cuda_qwen_serial_resources_create(weight_owner,m,&o,&p,NULL)!=LIE_OK);
        serial_cleanup(&p);assert(!weight_pins);clean(&m);
    }
    for(unsigned i=1;i<=twin_calls;++i) {
        m=memory();assert(lie_cuda_qwen_serial_resources_create(weight_owner,m,&o,&p,NULL)==LIE_OK);
        calls=0;fail_at=i;assert(lie_cuda_qwen_serial_resources_twin(p,&q,NULL)!=LIE_OK);fail_at=0;
        if(q)assert(lie_cuda_qwen_serial_resources_borrow(p,&view,&ticket,NULL)==LIE_BACKEND_FAILED);
        serial_cleanup(&q);serial_cleanup(&p);assert(!weight_pins);clean(&m);
    }
    for(unsigned i=1;i<=twin_close_calls;++i) {
        m=memory();assert(lie_cuda_qwen_serial_resources_create(weight_owner,m,&o,&p,NULL)==LIE_OK);
        assert(lie_cuda_qwen_serial_resources_twin(p,&q,NULL)==LIE_OK);calls=0;fail_at=i;
        assert(lie_cuda_qwen_serial_resources_close(&q,NULL)!=LIE_OK && q);fail_at=0;
        serial_cleanup(&q);serial_cleanup(&p);assert(!weight_pins);clean(&m);
    }
    for(unsigned i=1;i<=close_calls;++i) {
        m=memory();assert(lie_cuda_qwen_serial_resources_create(weight_owner,m,&o,&p,NULL)==LIE_OK);calls=0;fail_at=i;
        assert(lie_cuda_qwen_serial_resources_close(&p,NULL)!=LIE_OK && p);fail_at=0;
        serial_cleanup(&p);assert(!weight_pins);clean(&m);
    }
    printf("Original serial resources/twin CPU lifetime controls passed (%u/%u construction and %u/%u close faults); no model or GPU evidence\n",
        create_calls,twin_calls,close_calls,twin_close_calls);return 0;
}
