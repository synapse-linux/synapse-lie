/* SPDX-License-Identifier: MIT */
#include "hc-q8-norm-view-probe.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    const char *settings[]={NULL,"0","1","","00","false","unknown"};
    for (unsigned i=0;i<sizeof(settings)/sizeof(settings[0]);++i) {
        assert(!lie_qwen_hqv_enabled(false,settings[i]));
        assert(lie_qwen_hqv_enabled(true,settings[i])==(i!=1));
        assert(!lie_qwen_hqv_register_even_enabled(false,settings[i]));
        assert(lie_qwen_hqv_register_even_enabled(true,settings[i])==(i==2));
    }
    const char *invalid_private[]={"true","01","10"," 1","1 ","off","ON","2"};
    for(unsigned i=0;i<sizeof(invalid_private)/sizeof(invalid_private[0]);++i)
        assert(!lie_qwen_hqv_register_even_enabled(true,invalid_private[i]));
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
    printf("HC Q8 norm view: %u malformed spans refused, all admitted row counts checked\n",refused);
}
