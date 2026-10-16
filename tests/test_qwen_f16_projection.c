/* SPDX-License-Identifier: MIT */
#include "lie/qwen_f16_projection.h"
#include "lie/qwen_device_rope.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"F16 projection failed at %d: %s\n",__LINE__,#x);return 1;}}while(0)
lie_qwen_device_rope lie_test_device_rope_from_c(void) {return lie_qwen_device_rope_default();}
void lie_test_device_rope_offsets(size_t out[6]) {
    out[0]=offsetof(lie_qwen_device_rope,positions);
    out[1]=offsetof(lie_qwen_device_rope,prefix_length);
    out[2]=offsetof(lie_qwen_device_rope,delta);
    out[3]=offsetof(lie_qwen_device_rope,lie_frequencies);
    out[4]=offsetof(lie_qwen_device_rope,lie_attention);
    out[5]=sizeof(lie_qwen_device_rope);
}
int lie_test_f16_projection_policy(void) {
    struct {lie_qwen_f16_projection_kind op;size_t n,m,k;lie_qwen_f16_projection_route route;uint32_t x,y,t;} cases[]={
      {LIE_QWEN_F16_DENSE_Q8,95,320,32,LIE_QWEN_F16_SHORT,2,3,256},
      {LIE_QWEN_F16_DENSE_Q8,96,320,32,LIE_QWEN_F16_NARROW,1,5,256},
      {LIE_QWEN_F16_DENSE_Q8,129,513,160,LIE_QWEN_F16_WIDE,2,3,256},
      {LIE_QWEN_F16_DENSE_Q8,1023,13312,2560,LIE_QWEN_F16_WIDE,8,52,256},
      {LIE_QWEN_F16_DENSE_Q8,1024,13312,2560,LIE_QWEN_F16_EIGHT_ROWS,8,52,256},
      {LIE_QWEN_F16_DENSE_Q8,1025,16384,2560,LIE_QWEN_F16_EIGHT_ROWS,9,64,256},
      {LIE_QWEN_F16_DENSE_Q8,1024,2560,6144,LIE_QWEN_F16_EIGHT_ROWS,8,10,256},
      {LIE_QWEN_F16_DENSE_Q8,1024,10240,320,LIE_QWEN_F16_HC_UP,8,40,256},
      {LIE_QWEN_F16_DENSE_HALF,95,320,10240,LIE_QWEN_F16_HALF,2,5,256},
      {LIE_QWEN_F16_DENSE_HALF,96,320,10240,LIE_QWEN_F16_HALF_HC_DOWN,1,5,256},
      {LIE_QWEN_F16_DENSE_HALF,129,10240,320,LIE_QWEN_F16_HALF_HC_UP,2,80,256},
      {LIE_QWEN_F16_DENSE_HALF,129,513,2560,LIE_QWEN_F16_HALF,3,9,256},
      {LIE_QWEN_F16_ATTENTION,1025,13312,2560,LIE_QWEN_F16_STACKED_QKV,9,52,256},
      {LIE_QWEN_F16_HC_MIX_Q8,96,10240,320,LIE_QWEN_F16_MIX_Q8,1,40,256},
      {LIE_QWEN_F16_HC_MIX_RAW,129,10240,320,LIE_QWEN_F16_MIX_RAW,2,40,512},
      {LIE_QWEN_F16_HC_MIX_RAW_Q8,1024,10240,320,LIE_QWEN_F16_MIX_RAW_Q8,8,40,512},
      {LIE_QWEN_F16_SSM,1025,16384,2560,LIE_QWEN_F16_CONV,9,64,256}};
    for(size_t i=0;i<sizeof(cases)/sizeof(*cases);++i){
      lie_qwen_f16_projection_plan p;CHECK(lie_qwen_f16_projection_plan_make(cases[i].op,cases[i].n,cases[i].m,cases[i].k,&p));
      CHECK(p.route==cases[i].route&&p.grid_x==cases[i].x&&p.grid_y==cases[i].y&&p.threads==cases[i].t);
      if(cases[i].op==LIE_QWEN_F16_SSM)CHECK(p.boundary_grid_x==40&&p.boundary_grid_y==(cases[i].n+31)/32);
      CHECK(p.inject_threads==((cases[i].op>=LIE_QWEN_F16_HC_MIX_Q8&&cases[i].op<=LIE_QWEN_F16_HC_MIX_RAW_Q8)?256u:0u));
      CHECK(p.inject_parts==((cases[i].op>=LIE_QWEN_F16_HC_MIX_Q8&&cases[i].op<=LIE_QWEN_F16_HC_MIX_RAW_Q8)?3u:0u));
    }
    lie_qwen_f16_projection_plan p,old;memset(&p,0xa5,sizeof(p));memcpy(&old,&p,sizeof(p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_Q8,0,320,32,&p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_HALF,1,320,31,&p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_HALF,(size_t)INT_MAX+1,1,32,&p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_ATTENTION,1023,13312,2560,&p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_ATTENTION,1024,13311,2560,&p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW,95,10240,320,&p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW_Q8,96,10240,352,&p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,1024,16384,2528,&p));
    CHECK(!lie_qwen_f16_projection_plan_make((lie_qwen_f16_projection_kind)99,1,320,32,&p));
    CHECK(!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_Q8,1,320,32,NULL));
    CHECK(!memcmp(&p,&old,sizeof(p)));
    puts("F16 dense/fused projection policy passed");return 0;
}
