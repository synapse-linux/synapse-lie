/* SPDX-License-Identifier: MIT */
/* C17 selection/ownership recorder; no GPU or original-weight inference. */
#include "lie/hip_qwen_q2_reuse4_model.h"
#include "lie/hip_qwen_routed.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static unsigned native_calls,candidate_calls,residency_calls;
static bool resident_ok=true,submit_ok=true;
static const lie_qwen_routed_request *seen_request;
static const lie_qwen_routed_bindings *seen_binding;
static void *seen_stream;
bool lie_hip_qwen_q2_reuse4_resident(void) {
    ++residency_calls;return resident_ok;
}
static bool record(const lie_qwen_routed_request *r,const lie_qwen_routed_bindings *b,void *s) {
    seen_request=r;seen_binding=b;seen_stream=s;return submit_ok;
}
bool lie_hip_qwen_routed(const lie_qwen_routed_request *r,const lie_qwen_routed_bindings *b,void *s) {
    ++native_calls;return record(r,b,s);
}
bool lie_qualify_q2_reuse4(const lie_qwen_routed_request *r,const lie_qwen_routed_bindings *b,void *s) {
    ++candidate_calls;return record(r,b,s);
}
static void clear(void) {native_calls=candidate_calls=residency_calls=0;}
int main(void) {
    const lie_qwen_routed_request r={LIE_QWEN_ROUTED_Q2_SCALED_HALF,10,48,513,2560,640,false};
    void *p=(void*)(uintptr_t)0x1000;void *stream=(void*)(uintptr_t)0x2000;
    const lie_qwen_routed_bindings b={p,NULL,p,p,NULL,p,p,p,p,NULL,p};
    for(unsigned enabled=0;enabled<2;++enabled){
        clear();assert(lie_qwen_q2_reuse4_model_submit(&r,&b,2048,true,enabled,stream));
        assert(residency_calls==1&&native_calls==!enabled&&candidate_calls==enabled);
        assert(seen_request==&r&&seen_binding==&b&&seen_stream==stream);
        submit_ok=false;
        assert(!lie_qwen_q2_reuse4_model_submit(&r,&b,2048,true,enabled,stream));
        assert(residency_calls==2&&native_calls==2u*!enabled&&candidate_calls==2u*enabled);
        submit_ok=true;resident_ok=false;
        assert(!lie_qwen_q2_reuse4_model_submit(&r,&b,2048,true,enabled,stream));
        assert(residency_calls==3&&native_calls==2u*!enabled&&candidate_calls==2u*enabled);
        resident_ok=true;
    }
    unsigned fallback_cases=0,missing_cases=0;
    for(unsigned bad=0;bad<15;++bad){
        lie_qwen_routed_request v=r;uint32_t rows=2048;bool ordinary=true;
        switch(bad){
        case 0:rows=0;break;case 1:rows=1;break;case 2:rows=2;break;
        case 3:rows=32;break;case 4:rows=2047;break;case 5:rows=2049;break;
        case 6:rows=4096;break;case 7:ordinary=false;break;
        case 8:v.storage_type=8;break;case 9:--v.m;break;case 10:v.k=768;break;
        case 11:v.tile_rows=16;break;case 12:v.packed=true;break;case 13:v.tiles=0;break;
        default:v.operation=LIE_QWEN_ROUTED_Q2_SCALED;
        }
        for(unsigned enabled=0;enabled<2;++enabled){
            clear();assert(lie_qwen_q2_reuse4_model_submit(&v,&b,rows,ordinary,enabled,stream));
            assert(native_calls==1&&candidate_calls==0&&residency_calls==0);
            assert(seen_request==&v&&seen_binding==&b&&seen_stream==stream);++fallback_cases;
        }
    }
    for(unsigned bad=0;bad<8;++bad){
        lie_qwen_routed_bindings missing=b;
        switch(bad){
        case 0:missing.weights=NULL;break;case 1:missing.input=NULL;break;
        case 2:missing.inverse=NULL;break;case 3:missing.tiles=NULL;break;
        case 4:missing.bounds=NULL;break;case 5:missing.rows_in=NULL;break;
        case 6:missing.rows_out=NULL;break;default:missing.output_half=NULL;
        }
        clear();assert(!lie_qwen_q2_reuse4_model_submit(&r,&missing,2048,true,true,stream));
        assert(!native_calls&&!candidate_calls&&!residency_calls);++missing_cases;
    }
    clear();assert(!lie_qwen_q2_reuse4_model_submit(&r,NULL,2048,true,true,stream));
    assert(!native_calls&&!candidate_calls&&!residency_calls);
    puts("C17 owner: equal residency, exact borrowed arguments, no retry; 30 native fallback cases and 9 missing-binding refusals; CPU only");
    assert(fallback_cases==30&&missing_cases==8);
    return 0;
}
