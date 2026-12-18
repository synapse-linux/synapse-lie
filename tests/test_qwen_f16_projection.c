/* SPDX-License-Identifier: MIT */
#include "lie/qwen_f16_projection.h"
#include "lie/qwen_device_rope.h"
#include "lie/gguf.h"
#include "lie/qwen_ssm_component.h"
#include "lie/qwen_ssm_grid.h"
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
static int test_ssm_packed_binding(void) {
    CHECK(lie_qwen_ssm_q2_native_chunk(true, true, 0, 2048, 4096));
    CHECK(!lie_qwen_ssm_q2_native_chunk(false, true, 0, 2048, 4096));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, false, 0, 2048, 4096));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, true, 1, 2048, 4096));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, true, 2048, 2048, 4096));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, true, 0, 1, 4096));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, true, 0, 2047, 4096));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, true, 0, 2049, 4096));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, true, 0, 2048, 4095));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, true, 0, 2048, 4097));
    CHECK(!lie_qwen_ssm_q2_native_chunk(true, true, 0, 2048, 262273));
    CHECK(lie_qwen_ssm_q2_panel_scope(true, true, 0, 2048, 4096, 2048));
    CHECK(!lie_qwen_ssm_q2_panel_scope(false, true, 0, 2048, 4096, 2048));
    CHECK(!lie_qwen_ssm_q2_panel_scope(true, false, 0, 2048, 4096, 2048));
    CHECK(!lie_qwen_ssm_q2_panel_scope(true, true, 2048, 2048, 4096, 2048));
    CHECK(!lie_qwen_ssm_q2_panel_scope(true, true, 0, 2047, 4096, 2047));
    CHECK(!lie_qwen_ssm_q2_panel_scope(true, true, 0, 2048, 262273, 2048));
    CHECK(!lie_qwen_ssm_q2_panel_scope(true, true, 0, 2048, 4096, 0));
    CHECK(!lie_qwen_ssm_q2_panel_scope(true, true, 0, 2048, 4096, 2047));
    CHECK(lie_qwen_ssm_q2_panel_dispatch(true, true, 0, 2048, 4096, 2048, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(true, true, 0, 2048, 262273, 2048, false));
    CHECK(lie_qwen_ssm_q2_panel_dispatch(true, true, 0, 2048, 262273, 2048, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(false, true, 0, 2048, 262273, 2048, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(true, false, 0, 2048, 262273, 2048, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(true, true, 2048, 2048, 262273, 2048, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(true, true, 0, 1, 262273, 1, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(true, true, 0, 2047, 262273, 2047, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(true, true, 0, 2048, 262273, 2047, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(true, true, 0, 2048, 262272, 2048, true));
    CHECK(!lie_qwen_ssm_q2_panel_dispatch(true, true, 0, 2048, 262274, 2048, true));
    CHECK(lie_qwen_ssm_packed_input_select(true, 2048, 10240, 4,
        LIE_GGUF_Q8_0, 16384, 2560, LIE_GGUF_F16, 96, 2560));
    CHECK(!lie_qwen_ssm_packed_input_select(false, 2048, 10240, 4,
        LIE_GGUF_Q8_0, 16384, 2560, LIE_GGUF_F16, 96, 2560));
    CHECK(!lie_qwen_ssm_packed_input_select(true, 2047, 10240, 4,
        LIE_GGUF_Q8_0, 16384, 2560, LIE_GGUF_F16, 96, 2560));
    CHECK(!lie_qwen_ssm_packed_input_select(true, 2048, 10240, 4,
        LIE_GGUF_Q8_0, 16384, 2560, LIE_GGUF_BF16, 96, 2560));

    const lie_qwen_ssm_packed_binding valid = {
        .weights = (const void *)(uintptr_t)0x10000000,
        .alpha_weights = (const void *)(uintptr_t)0x20000000,
        .packed_input = (const void *)(uintptr_t)0x30000000,
        .coefficients = (const float *)(uintptr_t)0x40000000,
        .history = (const float *)(uintptr_t)0x50000000,
        .qkv = (float *)(uintptr_t)0x60000000,
        .convolved = (float *)(uintptr_t)0x70000000,
        .alpha_beta = (float *)(uintptr_t)0x80000000,
    };
    lie_qwen_f16_projection_plan ssm, alpha;
    CHECK(lie_qwen_ssm_packed_plan(&valid, &ssm, &alpha));
    CHECK(ssm.route == LIE_QWEN_F16_CONV_GRID4_FIXED &&
        ssm.grid_x == 16 && ssm.grid_y == 64 && ssm.threads == 256 &&
        ssm.boundary_grid_x == 40 && ssm.boundary_grid_y == 64);
    CHECK(alpha.route == LIE_QWEN_F16_HALF && alpha.grid_x == 32 &&
        alpha.grid_y == 2 && alpha.threads == 256);

    unsigned char ssm_before[sizeof ssm], alpha_before[sizeof alpha];
    memcpy(ssm_before, &ssm, sizeof ssm);
    memcpy(alpha_before, &alpha, sizeof alpha);
    lie_qwen_ssm_packed_binding invalid = valid;
    invalid.alpha_weights = valid.packed_input;
    CHECK(!lie_qwen_ssm_packed_plan(&invalid, &ssm, &alpha));
    invalid = valid;
    invalid.alpha_beta = (float *)((uintptr_t)valid.convolved + 16);
    CHECK(!lie_qwen_ssm_packed_plan(&invalid, &ssm, &alpha));
    invalid = valid;
    invalid.alpha_beta = (float *)(UINTPTR_MAX - 15u);
    CHECK(!lie_qwen_ssm_packed_plan(&invalid, &ssm, &alpha));
    invalid = valid;
    invalid.alpha_weights = (const void *)((uintptr_t)valid.alpha_weights + 2);
    CHECK(!lie_qwen_ssm_packed_plan(&invalid, &ssm, &alpha));
    CHECK(!lie_qwen_ssm_packed_plan(NULL, &ssm, &alpha));
    CHECK(!lie_qwen_ssm_packed_plan(&valid, NULL, &alpha));
    CHECK(!lie_qwen_ssm_packed_plan(&valid, &ssm, &ssm));
    CHECK(!memcmp(ssm_before, &ssm, sizeof ssm));
    CHECK(!memcmp(alpha_before, &alpha, sizeof alpha));

    size_t offset = 0;
    for (size_t tile = 0; tile < 16; ++tile)
        for (size_t stage = 0; stage < 40; ++stage)
            for (size_t row = 0; row < 128; ++row)
                for (size_t col = 0; col < 64; ++col) {
                    CHECK(lie_ssm_packed_input_offset(tile * 128 + row,
                        stage * 64 + col, 2560) == offset);
                    CHECK(lie_ssm_packed_panel_offset(tile * 40 + stage,
                        row, col) == offset++);
                }
    CHECK(offset == 2048u * 2560u);
    return 0;
}
int lie_test_f16_projection_policy(void) {
    CHECK(test_ssm_packed_binding() == 0);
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
    /* Output ownership changes, while the 32-token convolution boundary and
     * selected parent geometry remain independently observable. */
    const size_t ssm_rows[]={1024,1025,1055,1056,2047,2048,2049};
    for(size_t i=0;i<sizeof(ssm_rows)/sizeof(*ssm_rows);++i){
      lie_qwen_f16_projection_plan original,control,candidate;
      CHECK(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,ssm_rows[i],16384,2560,&original));
      CHECK(lie_qwen_f16_ssm_variant_plan_make(false,ssm_rows[i],16384,2560,&control));
      CHECK(lie_qwen_f16_ssm_variant_plan_make(true,ssm_rows[i],16384,2560,&candidate));
      CHECK(original.route==control.route&&original.grid_x==control.grid_x&&
            original.grid_y==control.grid_y&&original.threads==control.threads);
      CHECK(candidate.route==LIE_QWEN_F16_CONV_TILE128&&candidate.grid_y==128);
      CHECK(candidate.grid_x==control.grid_x&&candidate.threads==control.threads);
      CHECK(candidate.boundary_grid_x==control.boundary_grid_x&&
            candidate.boundary_grid_y==control.boundary_grid_y);
      CHECK(candidate.inject_parts==0&&candidate.inject_threads==0);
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
    /* Retiling and scratch lifetime are distinct routes over the same
     * original product order and the unchanged 32-token boundary contract. */
    for(size_t n=1024;n<=2049;++n){
      lie_qwen_f16_projection_plan base,a,b,aspect,sliding;
      CHECK(lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_ORIGINAL,n,16384,2560,&base));
      CHECK(lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_RETILE,n,16384,2560,&a));
      CHECK(lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_COMPACT,n,16384,2560,&b));
      CHECK(lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_ASPECT,n,16384,2560,&aspect));
      CHECK(lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_SLIDING,n,16384,2560,&sliding));
      CHECK(sliding.route==LIE_QWEN_F16_CONV_SLIDING);
      sliding.route=base.route;
      CHECK(!memcmp(&sliding,&base,sizeof(base)));
      CHECK(aspect.route==LIE_QWEN_F16_CONV_ASPECT&&aspect.grid_x==(n+255)/256&&
        aspect.grid_y==128&&aspect.threads==256&&aspect.boundary_grid_x==40&&
        aspect.boundary_grid_y==base.boundary_grid_y);
      if(n%256==0)CHECK(aspect.grid_x*aspect.grid_y==base.grid_x*base.grid_y);
      CHECK(base.route==LIE_QWEN_F16_CONV&&base.grid_x==(n+127)/128);
      CHECK(a.route==LIE_QWEN_F16_CONV_TILE64&&b.route==LIE_QWEN_F16_CONV_TILE64_COMPACT);
      CHECK(a.grid_x==(n+63)/64&&b.grid_x==a.grid_x&&a.grid_y==64&&b.grid_y==64);
      CHECK(a.boundary_grid_x==40&&b.boundary_grid_x==40&&a.boundary_grid_y==(n+31)/32&&
        b.boundary_grid_y==a.boundary_grid_y&&a.threads==256&&b.threads==256);
    }
    lie_qwen_f16_projection_plan intact;
    memset(&intact,0xa5,sizeof(intact));p=intact;
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make((lie_qwen_ssm_schedule)5,2048,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make((lie_qwen_ssm_schedule)-1,2048,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_RETILE,1023,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_RETILE,2048,16383,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_RETILE,2048,16384,2528,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_COMPACT,(size_t)INT_MAX+1,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_COMPACT,2048,16384,2560,NULL));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_ASPECT,1023,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_ASPECT,2048,16383,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_ASPECT,2048,16384,2528,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_ASPECT,(size_t)INT_MAX+1,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_SLIDING,1023,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_SLIDING,2048,16383,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_SLIDING,2048,16384,2528,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_SLIDING,(size_t)INT_MAX+1,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_schedule_plan_make(LIE_QWEN_SSM_SLIDING,2048,16384,2560,NULL));
    CHECK(!memcmp(&p,&intact,sizeof(p)));
    CHECK(!lie_qwen_f16_ssm_variant_plan_make(true,1023,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_variant_plan_make(true,2048,16383,2560,&p));
    CHECK(!lie_qwen_f16_ssm_variant_plan_make(true,2048,16384,2528,&p));
    CHECK(!lie_qwen_f16_ssm_variant_plan_make(true,(size_t)INT_MAX+1,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_variant_plan_make(false,2048,16384,2560,NULL));
    CHECK(!memcmp(&p,&old,sizeof(p)));
    /* Plain K6144 output is a separate operation from fused K2560 SSM.
     * Opt-out and nonmatching valid shapes retain the full original plan. */
    for(size_t n=1023;n<=2049;++n){
      lie_qwen_f16_projection_plan base,control,candidate;
      CHECK(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_Q8,n,2560,6144,&base));
      CHECK(lie_qwen_f16_output_variant_plan_make(false,n,2560,6144,&control));
      CHECK(!memcmp(&base,&control,sizeof(base)));
      CHECK(lie_qwen_f16_output_variant_plan_make(true,n,2560,6144,&candidate));
      if(n<1024)CHECK(!memcmp(&base,&candidate,sizeof(base)));
      else{
        CHECK(candidate.route==LIE_QWEN_F16_OUTPUT_TILE128&&candidate.grid_y==20&&
          candidate.grid_x==(n+127)/128&&candidate.threads==256);
        CHECK(candidate.inject_parts==0&&candidate.inject_threads==0&&
          candidate.boundary_grid_x==0&&candidate.boundary_grid_y==0);
      }
    }
    const size_t fallback[][3]={{1,2560,6144},{95,2560,6144},{96,2560,6144},
      {2048,16384,2560},{2048,13312,2560},{2048,10240,320},
      {2048,2559,6144},{2048,2560,6176},{2048,320,10240}};
    for(size_t i=0;i<sizeof(fallback)/sizeof(*fallback);++i){
      lie_qwen_f16_projection_plan base,candidate;
      CHECK(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_Q8,
        fallback[i][0],fallback[i][1],fallback[i][2],&base));
      CHECK(lie_qwen_f16_output_variant_plan_make(true,
        fallback[i][0],fallback[i][1],fallback[i][2],&candidate));
      CHECK(!memcmp(&base,&candidate,sizeof(base)));
    }
    memset(&intact,0xa5,sizeof(intact));p=intact;
    CHECK(!lie_qwen_f16_output_variant_plan_make(true,0,2560,6144,&p));
    CHECK(!lie_qwen_f16_output_variant_plan_make(true,2048,0,6144,&p));
    CHECK(!lie_qwen_f16_output_variant_plan_make(true,2048,2560,6143,&p));
    CHECK(!lie_qwen_f16_output_variant_plan_make(true,(size_t)INT_MAX+1,2560,6144,&p));
    CHECK(!lie_qwen_f16_output_variant_plan_make(false,2048,2560,6144,NULL));
    CHECK(!memcmp(&p,&intact,sizeof(p)));
    for(size_t n=1024;n<=8192;++n){
      lie_qwen_f16_projection_plan base,candidate;
      CHECK(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,16384,2560,&base));
      CHECK(lie_qwen_f16_ssm_feature_reuse_plan_make(n,16384,2560,&candidate));
      CHECK(candidate.route==LIE_QWEN_F16_CONV_FEATURE_REUSE&&candidate.threads==512&&candidate.grid_y==32);
      candidate.route=base.route;candidate.threads=base.threads;candidate.grid_y=base.grid_y;
      CHECK(!memcmp(&candidate,&base,sizeof base));
    }
    p=intact;
    CHECK(!lie_qwen_f16_ssm_feature_reuse_plan_make(1023,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_feature_reuse_plan_make(8193,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_feature_reuse_plan_make(2048,16383,2560,&p));
    CHECK(!lie_qwen_f16_ssm_feature_reuse_plan_make(2048,16384,2528,&p));
    CHECK(!lie_qwen_f16_ssm_feature_reuse_plan_make(2048,16384,2560,NULL));
    CHECK(!memcmp(&p,&intact,sizeof p));
    for(size_t n=1024;n<=8192;++n){
      lie_qwen_f16_projection_plan base,candidate;
      CHECK(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,16384,2560,&base));
      CHECK(lie_qwen_f16_ssm_input_late_plan_make(n,16384,2560,&candidate));
      CHECK(candidate.route==LIE_QWEN_F16_CONV_INPUT_LATE);
      candidate.route=base.route;CHECK(!memcmp(&candidate,&base,sizeof base));
    }
    p=intact;
    CHECK(!lie_qwen_f16_ssm_input_late_plan_make(1023,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_input_late_plan_make(8193,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_input_late_plan_make(2048,16383,2560,&p));
    CHECK(!lie_qwen_f16_ssm_input_late_plan_make(2048,16384,2528,&p));
    CHECK(!lie_qwen_f16_ssm_input_late_plan_make(2048,16384,2560,NULL));
    CHECK(!memcmp(&p,&intact,sizeof p));
    for(size_t n=1024;n<=8192;++n){
      lie_qwen_f16_projection_plan base,candidate;
      CHECK(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,16384,2560,&base));
      CHECK(lie_qwen_f16_ssm_wave16_plan_make(n,16384,2560,&candidate));
      CHECK(candidate.route==LIE_QWEN_F16_CONV_WAVE16&&candidate.threads==512);
      CHECK(candidate.grid_x==base.grid_x&&candidate.grid_y==base.grid_y&&
        candidate.boundary_grid_x==base.boundary_grid_x&&
        candidate.boundary_grid_y==base.boundary_grid_y);
    }
    p=intact;
    CHECK(!lie_qwen_f16_ssm_wave16_plan_make(1023,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_wave16_plan_make(8193,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_wave16_plan_make(2048,16383,2560,&p));
    CHECK(!lie_qwen_f16_ssm_wave16_plan_make(2048,16384,2528,&p));
    CHECK(!lie_qwen_f16_ssm_wave16_plan_make(2048,16384,2560,NULL));
    CHECK(!memcmp(&p,&intact,sizeof(p)));
    for(size_t n=1024;n<=8192;++n){
      lie_qwen_f16_projection_plan base,candidate;
      CHECK(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,16384,2560,&base));
      CHECK(lie_qwen_f16_ssm_group4_plan_make(n,16384,2560,&candidate));
      CHECK(candidate.route==LIE_QWEN_F16_CONV_GROUP4);
      candidate.route=base.route;CHECK(!memcmp(&candidate,&base,sizeof(base)));
      if(n%128==0 || n%128==1){
        unsigned char seen[64*64]={0};
        for(unsigned by=0;by<candidate.grid_y;++by)
          for(unsigned bx=0;bx<candidate.grid_x;++bx){
            unsigned within=(by%4)*candidate.grid_x+bx;
            unsigned row=(by/4)*4+within%4,token=within/4;
            CHECK(row<64 && token<candidate.grid_x);
            CHECK(!seen[row*candidate.grid_x+token]++);
          }
        for(unsigned tile=0;tile<candidate.grid_y*candidate.grid_x;++tile)
          CHECK(seen[tile]==1);
      }
    }
    p=intact;
    CHECK(!lie_qwen_f16_ssm_group4_plan_make(1023,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_group4_plan_make(8193,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_group4_plan_make(2048,16383,2560,&p));
    CHECK(!lie_qwen_f16_ssm_group4_plan_make(2048,16384,2528,&p));
    CHECK(!lie_qwen_f16_ssm_group4_plan_make(SIZE_MAX,16384,2560,&p));
    CHECK(!lie_qwen_f16_ssm_group4_plan_make(2048,16384,2560,NULL));
    CHECK(!memcmp(&p,&intact,sizeof(p)));
    puts("F16 dense/fused projection policy passed");return 0;
}
