/* SPDX-License-Identifier: MIT */
#include "hc-q8-norm-view-probe.h"
#include "lie/qwen_hc_q4_residual.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    const char *settings[]={NULL,"0","1","","00","false","unknown"};
    for (unsigned i=0;i<sizeof(settings)/sizeof(settings[0]);++i) {
        assert(!lie_qwen_hqv_enabled(false,settings[i]));
        assert(lie_qwen_hqv_enabled(true,settings[i])==(i!=1));
        assert(lie_qwen_hqv_register_even_enabled(false,settings[i])==(i==2));
        assert(lie_qwen_hqv_register_even_enabled(true,settings[i])==(i==0||i==2));
    }
    const char *invalid_private[]={"true","01","10"," 1","1 ","off","ON","2"};
    for(unsigned i=0;i<sizeof(invalid_private)/sizeof(invalid_private[0]);++i)
        assert(!lie_qwen_hqv_register_even_enabled(true,invalid_private[i]));
    assert(!lie_qwen_hqv_register_even_enabled(true,"1x"));
    unsigned context_checks=0;
    for(uint32_t prefix=0;prefix<262144;prefix+=2048) {
        assert(lie_qwen_hqv_register_even_context_allowed(prefix,2048,262273));
        ++context_checks;
    }
    assert(lie_qwen_hqv_register_even_context_allowed(260096,2048,262144));
    assert(!lie_qwen_hqv_register_even_context_allowed(260096,2048,262143));
    assert(!lie_qwen_hqv_register_even_context_allowed(260097,2048,262273));
    assert(!lie_qwen_hqv_register_even_context_allowed(262144,2048,264192));
    assert(!lie_qwen_hqv_register_even_context_allowed(UINT32_MAX,2048,UINT32_MAX));
    assert(!lie_qwen_hqv_register_even_context_allowed(UINT32_MAX-1024,2048,UINT32_MAX));
    assert(!lie_qwen_hqv_register_even_context_allowed(2048,2048,0));
    assert(!lie_qwen_hqv_register_even_context_allowed(8192,2048,4096));
    const uint32_t bad_rows[]={0,1,2,4,8,16,128,2047,2049,4096,UINT32_MAX};
    for(unsigned i=0;i<sizeof(bad_rows)/sizeof(bad_rows[0]);++i)
        assert(!lie_qwen_hqv_register_even_context_allowed(8192,bad_rows[i],262273));
    lie_hqv_binding b = {.rows=2048};
    for (unsigned i=0; i<LIE_HQV_COUNT; ++i)
        b.span[i]=(lie_hqv_span){(void *)((uintptr_t)0x10000000*(i+1)),0x10000000};
    assert(lie_hqv_valid(&b));
    unsigned refused=0;
    for (unsigned i=0; i<LIE_HQV_COUNT; ++i) {
        lie_hqv_binding x=b; x.span[i].data=NULL; assert(!lie_hqv_valid(&x)); ++refused;
        x=b; x.span[i].bytes=1; assert(!lie_hqv_valid(&x)); ++refused;
        x=b; x.span[i].data=(char *)x.span[i].data+1; assert(!lie_hqv_valid(&x)); ++refused;
        x=b; x.span[i].data=(void *)(UINTPTR_MAX-15); assert(!lie_hqv_valid(&x)); ++refused;
        for (unsigned j=0; j<i; ++j) {
            x=b; x.span[i].data=x.span[j].data;
            if((i==LIE_HQV_NEXT && j==LIE_HQV_INJECT) ||
               (i==LIE_HQV_MIX_HALF && j==LIE_HQV_NORM_HALF)) {
                assert(lie_hqv_valid(&x));
                x.span[i].data=(char *)x.span[j].data+16;
            }
            assert(!lie_hqv_valid(&x)); ++refused;
        }
    }
    assert(!lie_hqv_valid(NULL));
    b.rows=95; assert(!lie_hqv_valid(&b)); b.rows=2050; assert(!lie_hqv_valid(&b));
    for (unsigned n=96; n<=2049; ++n) { b.rows=n; assert(lie_hqv_valid(&b)); }
    b.rows=2048;
    const lie_qwen_hc_q4_residual state={
        .weights={(void*)((uintptr_t)0x10000000*(LIE_HQV_COUNT+1u)),2048*4*sizeof(float)},
        .panel=(void*)((uintptr_t)0x10000000*(LIE_HQV_COUNT+2u))};
    assert(lie_qwen_hc_q4_residual_view_valid(&b,&state));
    assert(!lie_qwen_hc_q4_residual_view_valid(&b,NULL));
    lie_qwen_hc_q4_residual wrong_state=state;
    --wrong_state.weights.bytes;
    assert(!lie_qwen_hc_q4_residual_view_valid(&b,&wrong_state));
    wrong_state=state;
    wrong_state.weights.data=(void*)(UINTPTR_MAX-15);
    assert(!lie_qwen_hc_q4_residual_view_valid(&b,&wrong_state));
    wrong_state=state;
    wrong_state.panel=state.weights.data;
    assert(!lie_qwen_hc_q4_residual_view_valid(&b,&wrong_state));
    for (unsigned i=0; i<LIE_HQV_COUNT; ++i) {
        wrong_state=state;
        wrong_state.weights.data=(void*)((uintptr_t)b.span[i].data+16);
        assert(!lie_qwen_hc_q4_residual_view_valid(&b,&wrong_state));
        wrong_state=state;
        wrong_state.panel=b.span[i].data;
        assert(!lie_qwen_hc_q4_residual_view_valid(&b,&wrong_state));
    }
    b.rows=2049;
    assert(!lie_qwen_hc_q4_residual_view_valid(&b,&state));
    b.rows=2048;
    lie_qwen_hc_q4_terminal_binding terminal;
    lie_hqv_binding aliased=b;
    aliased.span[LIE_HQV_NEXT]=aliased.span[LIE_HQV_INJECT];
    aliased.span[LIE_HQV_MIX_HALF]=aliased.span[LIE_HQV_NORM_HALF];
    assert(!lie_qwen_hc_q4_terminal_bind(&aliased,&state,&terminal));
    lie_qwen_hc_q4_residual packed=state;
    packed.panel32_input=packed.packed_mix_only=true;
    assert(lie_qwen_hc_q4_terminal_bind(&aliased,&packed,&terminal));
    assert(lie_qwen_hc_q4_terminal_view_valid(&terminal.view,&terminal.residual));
    assert(!lie_qwen_hc_q4_residual_view_valid(&terminal.view,&terminal.residual));
    assert(terminal.view.rows==128 && terminal.down.rows==128);
    assert(terminal.view.span[LIE_HQV_NEXT].data==terminal.view.span[LIE_HQV_INJECT].data);
    assert(terminal.view.span[LIE_HQV_MIX_HALF].data==
        (char*)terminal.view.span[LIE_HQV_NORM_HALF].data-1920u*(10240u-2560u)*2u);
    lie_qwen_q8_stage_plan prefix;
    assert(lie_qwen_q8_stage_plan_make(1920,2560,&prefix));
    assert(terminal.view.span[LIE_HQV_Q8].data==(char*)aliased.span[LIE_HQV_Q8].data+prefix.bytes);
    assert(terminal.residual.weights.bytes==128u*4u*sizeof(float));
    assert(terminal.residual.weights.data==(char*)packed.weights.data+1920u*4u*sizeof(float));
    for (unsigned i=0; i<LIE_HQV_COUNT; ++i) {
        lie_hqv_binding invalid=aliased;
        invalid.span[i].bytes=1;
        assert(!lie_qwen_hc_q4_terminal_bind(&invalid,&packed,&terminal));
    }
    packed.pending=true;
    assert(!lie_qwen_hc_q4_terminal_bind(&aliased,&packed,&terminal));
    assert(terminal.view.rows==128);
    lie_qwen_hqv_ticket t={0};
    assert(lie_qwen_hqv_publish(&t,&b));
    assert(lie_qwen_hqv_take(&t,&b,true,true));
    assert(!lie_qwen_hqv_take(&t,&b,true,true));
    for (unsigned i=0;i<LIE_HQV_COUNT;++i) {
        lie_hqv_binding wrong=b;wrong.span[i].data=(char*)wrong.span[i].data+16;
        assert(lie_qwen_hqv_publish(&t,&b));
        assert(!lie_qwen_hqv_take(&t,&wrong,true,true)&&!t.live);
        wrong=b;wrong.span[i].bytes+=16;
        assert(lie_qwen_hqv_publish(&t,&b));
        assert(!lie_qwen_hqv_take(&t,&wrong,true,true)&&!t.live);
    }
    assert(lie_qwen_hqv_publish(&t,&b));
    assert(!lie_qwen_hqv_take(&t,&b,true,false)&&!t.live);
    assert(lie_qwen_hqv_publish(&t,&b));
    assert(!lie_qwen_hqv_take(&t,&b,false,true)&&!t.live);
    lie_qwen_hqv_fail(&t);assert(t.failed);
    assert(!lie_qwen_hqv_take(&t,&b,true,true)&&!t.failed);
    assert(!lie_qwen_hqv_publish(NULL,&b));
    assert(lie_qwen_hqv_publish(&t,&b));
    assert(!lie_qwen_hqv_take(&t,NULL,true,true)&&!t.live);
    lie_qwen_hc_projection_request q={0};
    q.rows=q.max_batch=2048;q.max_half_cols=10240;
    q.hidden=2560;q.streams=4;q.rank=320;q.hc_dim=10240;
    q.down=(lie_qwen_hc_binding){LIE_GGUF_F16,320,10240};
    q.up=(lie_qwen_hc_binding){LIE_GGUF_F16,10240,320};
    q.inject=(lie_qwen_hc_binding){LIE_GGUF_F32,4,10240};
    q.matrix_rows=q.inject_output=q.has_inject=true;
    assert(lie_qwen_hqv_model_eligible(&q,true,false,false));
    assert(!lie_qwen_hqv_model_eligible(&q,false,false,false));
    assert(!lie_qwen_hqv_model_eligible(&q,true,true,false));
    assert(!lie_qwen_hqv_model_eligible(&q,true,false,true));
    q.rows=1;assert(!lie_qwen_hqv_model_eligible(&q,true,false,false));q.rows=2048;
    q.xn_half=true;assert(!lie_qwen_hqv_model_eligible(&q,true,false,false));q.xn_half=false;
    q.max_half_cols=2560;assert(!lie_qwen_hqv_model_eligible(&q,true,false,false));q.max_half_cols=10240;
    q.down.storage_type=LIE_GGUF_Q8_0;assert(!lie_qwen_hqv_model_eligible(&q,true,false,false));
    printf("HC Q8 norm view: %u malformed spans refused, %u context frontiers and all admitted row counts checked\n",refused,context_checks);
}
