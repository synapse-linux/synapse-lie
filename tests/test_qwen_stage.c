/* SPDX-License-Identifier: MIT */
#include "lie/qwen_stage.h"
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"Qwen stage failed at %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void) {
    const size_t rows[]={0,1,8,15,16,17,31,32,63,64,95,96,127,128,129,2048};
    const size_t cols[]={32,64,128,256,320,640,2560,6144,10240};
    for(size_t i=0;i<sizeof(rows)/sizeof(*rows);++i)
    for(size_t j=0;j<sizeof(cols)/sizeof(*cols);++j){
        const size_t n=rows[i],k=cols[j],blocks=n*(k/32);
        lie_qwen_q8_stage_plan p;
        CHECK(lie_qwen_q8_stage_plan_make(n,k,&p));
        CHECK(p.bytes==((n+127)/128*128/16)*(k/32)*576);
        CHECK(p.vector4==(n*k>=4096));
        CHECK(p.quant_blocks==(blocks+(p.vector4?32:8)-1)/(p.vector4?32:8));
        CHECK(p.swiglu_blocks==(n*(k/4)+255)/256);
    }
    lie_qwen_q8_stage_plan p,old;memset(&p,0xa5,sizeof(p));memcpy(&old,&p,sizeof(p));
    CHECK(!lie_qwen_q8_stage_plan_make(1,0,&p));
    CHECK(!lie_qwen_q8_stage_plan_make(1,31,&p));
    CHECK(!lie_qwen_q8_stage_plan_make(SIZE_MAX,32,&p));
    CHECK(!lie_qwen_q8_stage_plan_make(SIZE_MAX/32,32,&p));
    CHECK(!lie_qwen_q8_stage_plan_make((size_t)UINT32_MAX*32+1,32,&p));
    CHECK(!lie_qwen_q8_stage_plan_make(1,32,NULL));
    CHECK(!memcmp(&p,&old,sizeof(p)));
    float first=0,second=0;lie_qwen_stage_cache c={0};
    CHECK(lie_qwen_stage_match(&c,LIE_QWEN_STAGE_F16,NULL,0,0));
    CHECK(lie_qwen_stage_match(&c,LIE_QWEN_STAGE_Q8_TILED,NULL,0,0));
    for(unsigned i=0;i<4;++i)CHECK(lie_qwen_stage_next_q8_slot(&c)==i%2);
    lie_qwen_stage_publish(&c,LIE_QWEN_STAGE_F16,&first,31,2560);
    lie_qwen_stage_publish(&c,LIE_QWEN_STAGE_Q8_TILED,&first,31,2560);
    CHECK(lie_qwen_stage_match(&c,LIE_QWEN_STAGE_F16,&first,31,2560));
    CHECK(lie_qwen_stage_match(&c,LIE_QWEN_STAGE_Q8_TILED,&first,31,2560));
    CHECK(!lie_qwen_stage_match(&c,LIE_QWEN_STAGE_BF16,&first,31,2560));
    CHECK(!lie_qwen_stage_match(&c,LIE_QWEN_STAGE_F16,&second,31,2560));
    CHECK(!lie_qwen_stage_match(&c,LIE_QWEN_STAGE_F16,&first,32,2560));
    CHECK(!lie_qwen_stage_match(&c,LIE_QWEN_STAGE_F16,&first,31,2592));
    lie_qwen_stage_publish(&c,LIE_QWEN_STAGE_BF16,&second,32,2592);
    CHECK(!lie_qwen_stage_match(&c,LIE_QWEN_STAGE_F16,&second,32,2592));
    CHECK(lie_qwen_stage_match(&c,LIE_QWEN_STAGE_BF16,&second,32,2592));
    lie_qwen_stage_invalidate(&c,LIE_QWEN_STAGE_BF16);
    CHECK(c.half.source==NULL&&c.half.rows==32&&c.half.columns==2592&&c.half_bf16);
    CHECK(lie_qwen_stage_match(&c,LIE_QWEN_STAGE_Q8_TILED,&first,31,2560));
    lie_qwen_stage_invalidate(&c,LIE_QWEN_STAGE_Q8_TILED);
    CHECK(c.q8_tiled.source==NULL&&c.q8_tiled.rows==31&&c.q8_tiled.columns==2560);
    puts("Qwen staging policy and identity transitions passed");return 0;
}
