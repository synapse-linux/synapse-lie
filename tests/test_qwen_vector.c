/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vector.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"Qwen vector failed at %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void) {
    lie_qwen_q8_1_plan q;
    for(size_t k=32;k<=1056;k+=32){
      CHECK(lie_qwen_q8_1_contiguous(17,k,&q));
      CHECK(q.bytes==17*((k+511)/512*512)/32*36);
      CHECK(q.grid_x==((k+511)/512*512+255)/256&&q.grid_y==17&&q.grid_z==1&&q.threads==256);
      CHECK(q.fastdiv[0]==1&&q.fastdiv[1]==0&&q.fastdiv[2]==1);
    }
    for(uint32_t planes=1;planes<=65;++planes){
      lie_qwen_q8_1_view v={32,512,32,32,32*planes,1,planes,3};
      CHECK(lie_qwen_q8_1_plan_make(&v,&q)&&q.grid_z==3*planes&&q.bytes==512/32*36*planes*3);
      for(uint32_t n=0;n<3*planes;++n){
        uint32_t hi=(uint32_t)(((uint64_t)n*q.fastdiv[0])>>32);
        CHECK(((hi+n)>>q.fastdiv[1])==n/planes);
      }
    }
    memset(&q,0xa5,sizeof(q));lie_qwen_q8_1_plan saved=q;
    CHECK(!lie_qwen_q8_1_contiguous(0,32,&q)&&!memcmp(&q,&saved,sizeof(q)));
    CHECK(!lie_qwen_q8_1_contiguous(1,31,&q)&&!lie_qwen_q8_1_contiguous(SIZE_MAX,32,&q));
    lie_qwen_q8_1_view invalid={32,512,UINT64_MAX,0,0,2,1,1};
    CHECK(!lie_qwen_q8_1_plan_make(&invalid,&q)&&!memcmp(&q,&saved,sizeof(q)));
    invalid=(lie_qwen_q8_1_view){32,512,INT64_MAX,0,0,2,1,1};CHECK(!lie_qwen_q8_1_plan_make(&invalid,&q));
    invalid=(lie_qwen_q8_1_view){32,UINT64_MAX,32,32,32,1,1,1};CHECK(!lie_qwen_q8_1_plan_make(&invalid,&q));
    invalid=(lie_qwen_q8_1_view){32,512,32,32,32,1,UINT32_MAX,UINT32_MAX};CHECK(!lie_qwen_q8_1_plan_make(&invalid,&q));
    invalid=(lie_qwen_q8_1_view){32,UINT64_C(1)<<62,0,0,0,2,1,1};
    CHECK(!lie_qwen_q8_1_plan_make(&invalid,&q)); /* Signed flattened GPU index overflow. */
    lie_qwen_vector_plan p;
    for(size_t n=1;n<=48;++n){
      bool expected=n<=32;
      CHECK(lie_qwen_vector_plan_make(n,65,320,false,&p)==expected);
      if(expected){CHECK(p.route==(n<=8?LIE_QWEN_VECTOR_SINGLE:LIE_QWEN_VECTOR_BATCH));CHECK(p.specialization==(n<=8?n:(n+7)/8));CHECK(p.threads==(n<=8?32:32*((n+7)/8)));CHECK(p.ragged==(n>8&&n%8!=0));}
      CHECK(lie_qwen_vector_plan_make(n,65,320,true,&p)==(n<=8));
      if(n<=8)CHECK(p.gated&&p.route==LIE_QWEN_VECTOR_SINGLE);
      CHECK(lie_qwen_vector_plan_make(n,320,10240,false,&p)==(n<=32||n%8==0));
      if(n<=32||n%8==0)CHECK(p.route==(n<=8?LIE_QWEN_VECTOR_HC:n%8==0?LIE_QWEN_VECTOR_HC_GROUPED:LIE_QWEN_VECTOR_BATCH));
      CHECK(lie_qwen_vector_plan_make(n,8193,2560,false,&p));
      CHECK(p.route==(n<=8?LIE_QWEN_VECTOR_SINGLE:LIE_QWEN_VECTOR_MATRIX));
      if(n>8)CHECK(p.specialization==(n+15)/16&&p.grid_x==(8193+15)/16&&p.threads==256&&p.ragged==(n%16!=0));
      CHECK(lie_qwen_vector_plan_make(n,2560,2560,false,&p)==(n<=32));
    }
    CHECK(lie_qwen_vector_plan_make(56,320,10240,false,&p)&&p.route==LIE_QWEN_VECTOR_HC_GROUPED&&p.grid_y==7);
    memset(&p,0xa5,sizeof(p));lie_qwen_vector_plan original=p;
    CHECK(!lie_qwen_vector_plan_make(1,65,33,false,&p)&&!memcmp(&p,&original,sizeof(p)));
    CHECK(!lie_qwen_vector_plan_make(49,8192,2560,false,&p));
    CHECK(!lie_qwen_vector_plan_make(2,INT_MAX,32,false,&p));
    CHECK(!lie_qwen_vector_plan_make(1,65,SIZE_MAX,false,&p));
    CHECK(!lie_qwen_vector_plan_make(1,INT_MAX,64,false,&p)); /* Signed weight block index. */
    puts("Qwen vector policy passed");return 0;
}
