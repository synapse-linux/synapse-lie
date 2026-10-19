/* SPDX-License-Identifier: MIT */
#include "lie/qwen_gemm.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"Q8 GEMM failed at %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void) {
    const size_t batches[]={1,8,63,64,65,95,96,127,128,129,1023,1024,1025,2048};
    const size_t dims[][2]={{1,32},{63,96},{64,128},{65,160},{320,10240},
        {512,2560},{513,2560},{640,2560},{2560,6144},{2561,6144},{2560,6112}};
    size_t cases=0;
    for(size_t b=0;b<sizeof(batches)/sizeof(*batches);++b)
    for(size_t d=0;d<sizeof(dims)/sizeof(*dims);++d){
        const size_t n=batches[b],m=dims[d][0],k=dims[d][1];
        lie_qwen_q8_gemm_plan p;
        CHECK(lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,n,m,k,&p));
        if(n>=1024&&m==2560&&k==6144)CHECK(p.route==LIE_QWEN_Q8_WAVE64);
        else if(n>=96&&m<=512)CHECK(p.route==LIE_QWEN_Q8_NARROW);
        else if(n>=96)CHECK(p.route==LIE_QWEN_Q8_WIDE);
        else CHECK(p.route==LIE_QWEN_Q8_SHORT);
        const size_t bm=(n>=96&&m<=512)?64:128,bn=n>=96?128:64;
        CHECK(p.grid_x==(n+bn-1)/bn&&p.grid_y==(m+bm-1)/bm);++cases;
    }
    for(size_t n=95;n<=129;++n){
        lie_qwen_q8_gemm_plan p;
        CHECK(lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_HC_DOWN,n,320,10240,&p)==(n>=96));
        if(n>=96)CHECK(p.grid_x==(n+127)/128&&p.grid_y==5);
        CHECK(lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_SHARED_PAIR,n,640,2560,&p)==(n>=96));
        if(n>=96)CHECK(p.route==LIE_QWEN_Q8_PAIR&&p.grid_x==(n+127)/128&&p.grid_y==10);
    }
    lie_qwen_q8_gemm_plan p,old;memset(&p,0xa5,sizeof(p));memcpy(&old,&p,sizeof(p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,0,320,32,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,1,0,32,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,1,1,31,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,1,(size_t)INT_MAX+1,32,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,1,320,(size_t)INT_MAX+1,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,SIZE_MAX,1,32,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,(size_t)UINT32_MAX*128+1,1,32,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_HC_DOWN,96,321,10240,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_SHARED_PAIR,96,640,2592,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make((lie_qwen_q8_gemm_operation)99,1,320,32,&p));
    CHECK(!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,1,320,32,NULL));
    CHECK(!memcmp(&p,&old,sizeof(p)));
    printf("Q8 GEMM launch policy passed: %zu dense shapes and fixed HC/pair boundaries\n",cases);return 0;
}
