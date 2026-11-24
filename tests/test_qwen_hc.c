/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc.h"
#include "lie/qwen_hc_state.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"HC contract failed at %d: %s\n",__LINE__,#x);return 1; } } while(0)
static int down_chain_contract(void) {
 lie_qwen_hc_down_chain_bindings b={
  (void*)(uintptr_t)0x10000000,(void*)(uintptr_t)0x20000000,
  (void*)(uintptr_t)0x30000000,(void*)(uintptr_t)0x40000000,
  320u*10240u*2u,8192u*10240u*2u,8192u*320u*4u,8192u*320u*2u,
  2048,320,10240,4};
 const lie_qwen_hc_down_chain_bindings good=b;
 lie_qwen_hc_down_chain_plan p,old;memset(&p,0xa5,sizeof p);old=p;
 CHECK(!lie_qwen_hc_down_chain_plan_make(NULL,&p));
 CHECK(!lie_qwen_hc_down_chain_plan_make(&b,NULL));
 CHECK(!lie_qwen_hc_down_fixed_surface_plan_make(NULL,&p));
 CHECK(!lie_qwen_hc_down_fixed_surface_plan_make(&b,NULL));
 CHECK(!memcmp(&p,&old,sizeof p));
 for(unsigned n=96;n<=8192;++n){b.rows=n;
  CHECK(lie_qwen_hc_down_chain_plan_make(&b,&p));
  CHECK(p.grid_x==5&&p.grid_y==(n+31)/32&&p.threads==256&&p.scale==0.25f);
  p=old;
  CHECK(lie_qwen_hc_down_fixed_surface_plan_make(&b,&p)==(n==2048));
  if(n==2048)CHECK(p.grid_x==5&&p.grid_y==64&&p.threads==256&&p.scale==0.25f);
  else CHECK(!memcmp(&p,&old,sizeof p));
 }
 b=good;
#define REFUSE(field,value) do {b=good;b.field=(value);p=old;CHECK(!lie_qwen_hc_down_chain_plan_make(&b,&p));CHECK(!memcmp(&p,&old,sizeof p));CHECK(!lie_qwen_hc_down_fixed_surface_plan_make(&b,&p));CHECK(!memcmp(&p,&old,sizeof p));}while(0)
 REFUSE(rows,0);REFUSE(rows,95);REFUSE(rows,8193);REFUSE(rows,UINT32_MAX);
 REFUSE(m,319);REFUSE(m,321);REFUSE(k,10208);REFUSE(streams,3);
 REFUSE(weights,NULL);REFUSE(input,NULL);REFUSE(activated,NULL);REFUSE(half,NULL);
 REFUSE(weight_bytes,320u*10240u*2u-1);REFUSE(input_bytes,2048u*10240u*2u-1);
 REFUSE(activated_bytes,2048u*320u*4u-1);REFUSE(half_bytes,2048u*320u*2u-1);
 REFUSE(weights,(void*)(uintptr_t)0x10000002);REFUSE(input,(void*)(uintptr_t)0x20000002);
 REFUSE(activated,(void*)(uintptr_t)0x30000001);REFUSE(half,(void*)(uintptr_t)0x40000001);
 REFUSE(input,good.weights);REFUSE(activated,(void*)good.input);REFUSE(half,good.activated);
 REFUSE(input,(void*)(UINTPTR_MAX-15));REFUSE(half_bytes,SIZE_MAX);
#undef REFUSE
 lie_qwen_hc_projection_request route={.rows=2048,.max_batch=2048,
   .max_half_cols=10240,.hidden=2560,.streams=4,.rank=320,.hc_dim=10240,
   .down={1,320,10240},.up={1,10240,320},.matrix_rows=true};
 CHECK(lie_qwen_hc_down_chain_eligible(&route,true));
 route.max_half_cols=10239;CHECK(!lie_qwen_hc_down_chain_eligible(&route,true));
 route.max_half_cols=10240;
 CHECK(!lie_qwen_hc_down_chain_eligible(&route,false));
 CHECK(!lie_qwen_hc_down_chain_eligible(NULL,true));
 route.rows=1;CHECK(!lie_qwen_hc_down_chain_eligible(&route,true));
 route.rows=2047;CHECK(!lie_qwen_hc_down_chain_eligible(&route,true));
 route.rows=2048;route.down.storage_type=8;CHECK(!lie_qwen_hc_down_chain_eligible(&route,true));
 route.down.storage_type=1;route.xn_half=true;CHECK(!lie_qwen_hc_down_chain_eligible(&route,true));
 route.xn_half=false;route.hc_dim=10208;CHECK(!lie_qwen_hc_down_chain_eligible(&route,true));
 return 0;
}
int main(void) {
    CHECK(down_chain_contract()==0);
    lie_qwen_hc_plan p;
    lie_qwen_hc_shape s={1,2560,4,10,8,257,320,false};
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32,&s,&p)&&p.grid_y==4&&p.threads==256);
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F16,&s,&p)&&p.route==LIE_QWEN_HC_COMBINE_F16_VEC4&&p.grid_y==1);
    s.rows=16;
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32,&s,&p)&&p.route==LIE_QWEN_HC_COMBINE_F32_VEC4);
    s.decode=true;
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32,&s,&p)&&p.route==LIE_QWEN_HC_COMBINE_F32&&p.grid_y==4);
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F16,&s,&p)&&p.route==LIE_QWEN_HC_COMBINE_F16_VEC4);
    s.hidden=2561;
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_VEC4,&s,&p)&&p.route==LIE_QWEN_HC_MIX_SCALAR&&p.grid_y==11);
    s.hidden=2564;
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_F16,&s,&p)&&p.route==LIE_QWEN_HC_MIX_F16_FALLBACK&&p.grid_x==16&&p.grid_y==3);
    s.hidden=2560;
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_F16,&s,&p)&&p.route==LIE_QWEN_HC_MIX_F16&&p.grid_x==3&&p.grid_y==16);
    s.rows=96;
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_DEFERRED,&s,&p)&&p.grid_x==1&&p.grid_y==40&&p.threads==512&&p.inject_grid_x==96&&p.inject_grid_y==3&&p.inject_threads==256);
    s.rows=129;
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_DEFERRED,&s,&p)&&p.grid_x==2);
    s.rows=95;CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_DEFERRED,&s,&p));
    s.rows=1;s.hidden=3072;s.used=0;s.gate_stride=0;s.inject_parts=0;
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_MOE_F16,&s,&p)&&p.threads==256);
    s.used=33;CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_MOE_F16,&s,&p));
    s.rows=16;s.hidden=2560;s.gate_stride=257;s.inject_parts=10;
    CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MOE_F32,&s,&p));
    s.used=32;
    for(int op=LIE_QWEN_HC_MOE_F32;op<=LIE_QWEN_HC_DEFERRED_HALF;++op)
        CHECK(lie_qwen_hc_plan_make((lie_qwen_hc_operation)op,&s,&p));
    s.used=0;CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_DEFERRED_F32,&s,&p));
    s.used=32;s.rows=INT_MAX;CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_DEFERRED_HALF,&s,&p));
    s=(lie_qwen_hc_shape){8192,2560,4,10,8,257,320,false};
    CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_RECONSTRUCT,&s,&p)&&p.elements==83886080&&p.grid_x==81920);
    s.rows=0;memset(&p,0xa5,sizeof(p));lie_qwen_hc_plan original=p;
    CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_SCALAR,&s,&p)&&!memcmp(&p,&original,sizeof(p)));
    s.rows=INT_MAX;s.hidden=INT_MAX;s.streams=INT_MAX;
    CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32,&s,&p)&&!memcmp(&p,&original,sizeof(p)));
    s=(lie_qwen_hc_shape){1,128,9,0,0,0,0,false};
    CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_SCALAR,&s,&p));
    CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_F16_FALLBACK,&s,&p));
    /* Diagnostic has an explicit prefill envelope; refusal cannot publish a plan. */
    const uint32_t wave_rows[]={16,17,31,32,95,96,1024,2048,8192};
    for(size_t i=0;i<sizeof(wave_rows)/sizeof(*wave_rows);++i) {
        s=(lie_qwen_hc_shape){wave_rows[i],2560,4,3,0,0,0,false};
        CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE,&s,&p));
        CHECK(p.route==LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE&&p.threads==256&&
              p.grid_x==wave_rows[i]&&p.grid_y==1&&p.elements==(size_t)wave_rows[i]*10240);
    }
    for(unsigned bad=0;bad<7;++bad) {
        s=(lie_qwen_hc_shape){2048,2560,4,3,0,0,0,false};
        if(bad==0)s.rows=0;
        if(bad==1)s.rows=15;
        if(bad==2)s.rows=8193;
        if(bad==3)s.hidden=1280;
        if(bad==4)s.streams=3;
        if(bad==5)s.inject_parts=0;
        if(bad==6)s.decode=true;
        memset(&p,0xa5,sizeof(p));original=p;
        CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE,&s,&p));
        CHECK(!memcmp(&p,&original,sizeof(p)));
    }
    for(unsigned n=16;n<=2049;n=n==16?17:n==17?2048:2049) {
        s=(lie_qwen_hc_shape){n,2560,4,3,0,0,0,false};
        CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_NEXT_INJECT,&s,&p));
        CHECK(p.inject_parts==3&&p.grid_x==n&&p.threads==256);
        if(n==2049)break;
    }
    for(unsigned bad=0;bad<8;++bad) {
        s=(lie_qwen_hc_shape){2048,2560,4,3,0,0,0,false};
        if(bad==0)s.rows=0;
        if(bad==1)s.rows=15;
        if(bad==2)s.rows=8193;
        if(bad==3)s.hidden=1280;
        if(bad==4)s.streams=3;
        if(bad==5)s.inject_parts=0;
        if(bad==6)s.inject_parts=10;
        if(bad==7)s.decode=true;
        memset(&p,0xa5,sizeof(p));original=p;
        CHECK(!lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_NEXT_INJECT,&s,&p));
        CHECK(!memcmp(&p,&original,sizeof(p)));
    }
    /* Automatic prefill selection never expands to decode, tails or large batches. */
    const uint32_t auto_rows[]={16,1024,2047,2048,2049,4096,8192,8193};
    for(size_t i=0;i<sizeof(auto_rows)/sizeof(*auto_rows);++i)
        for(unsigned decode=0;decode<2;++decode) {
            s=(lie_qwen_hc_shape){auto_rows[i],2560,4,10,0,0,0,decode!=0};
            CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32_HALF_AUTO,&s,&p));
            CHECK(p.route==(!decode&&auto_rows[i]==2048
                ?LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE:LIE_QWEN_HC_COMBINE_F32_HALF));
            CHECK(p.grid_x==auto_rows[i]&&p.threads==256&&p.grid_y==1);
            CHECK(lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32_HALF,&s,&p));
            CHECK(p.route==LIE_QWEN_HC_COMBINE_F32_HALF);
        }
    float a[8]={0};lie_qwen_hc_state h=LIE_QWEN_HC_STATE_INITIALIZER;
    CHECK(h.inject_parts==1&&!h.xn_half&&!h.moe_pending);
    for(int steering=0;steering<=1;++steering)
        for(int has_norm=0;has_norm<=1;++has_norm) {
            const float *next=has_norm?a:NULL;
            lie_qwen_hc_next_norm_route route=
                lie_qwen_hc_next_norm_route_make(next,steering!=0);
            CHECK(route.combine_gamma==(steering?NULL:next));
            CHECK(route.invalidate_stages==(steering!=0));
            CHECK(route.normed==(!steering&&has_norm));
        }
    const uint32_t rows[]={1,1025,2048,4096,8192,8193};
    for(size_t i=0;i<sizeof(rows)/sizeof(*rows);++i) {
        bool eligible=i>=2&&i<=4;
        CHECK(lie_qwen_hc_norm_publish(&h.deferred,a,a+1,a+2,rows[i])==eligible);
        CHECK(lie_qwen_hc_norm_matches(&h.deferred,a,a+1,rows[i])==eligible);
        CHECK(!lie_qwen_hc_norm_matches(&h.deferred,a+1,a+1,rows[i]));
        CHECK(!lie_qwen_hc_norm_matches(&h.deferred,a,a+2,rows[i]));
        CHECK(!lie_qwen_hc_norm_matches(&h.deferred,a,a+1,rows[i]+1));
    }
    CHECK(lie_qwen_hc_norm_publish(&h.deferred,a,a+1,a+2,2048));
    lie_qwen_hc_norm_state snapshot=h.deferred;
    lie_qwen_hc_norm_clear(&h.deferred);
    CHECK(lie_qwen_hc_norm_matches(&snapshot,a,a+1,2048)&&!lie_qwen_hc_norm_matches(&h.deferred,a,a+1,2048));
    CHECK(!lie_qwen_hc_norm_publish(&snapshot,NULL,a+1,a+2,2048)&&!snapshot.residual&&!snapshot.gamma&&!snapshot.scales&&!snapshot.rows);
    CHECK(lie_qwen_hc_combine_begin(&h,false,true,true,2048,2048,2560,4,10240)&&!h.xn_half);
    CHECK(!lie_qwen_hc_combine_begin(&h,false,true,true,2048,2047,2560,4,10240));
    CHECK(!lie_qwen_hc_combine_begin(&h,false,true,true,2048,2048,2560,4,10239));
    CHECK(!lie_qwen_hc_combine_begin(&h,false,true,true,1025,2048,2560,4,10240));
    CHECK(!lie_qwen_hc_combine_begin(&h,true,true,true,2048,2048,2560,4,10240)&&h.xn_half);
    CHECK(!lie_qwen_hc_combine_begin(&h,true,false,true,2048,2048,2560,4,10240)&&!h.xn_half);
    CHECK(!lie_qwen_hc_combine_begin(&h,true,true,false,2048,2048,2560,4,10240)&&!h.xn_half);
    bool half=true;
    CHECK(!lie_qwen_hc_take_moe(&h,&half)&&half);
    lie_qwen_hc_publish_moe(&h,true,true);
    CHECK(lie_qwen_hc_take_moe(&h,&half)&&half&&!h.moe_pending&&!h.moe_q2_half_pending);
    lie_qwen_hc_publish_moe(&h,true,false);
    CHECK(lie_qwen_hc_take_moe(&h,&half)&&!half);
    lie_qwen_hc_publish_moe(&h,false,true);
    CHECK(!h.moe_pending&&!h.moe_q2_half_pending);
    h.moe_f32_pending=true;h.shared_half_ready=true;
    CHECK(lie_qwen_hc_take_f32(&h)&&!lie_qwen_hc_take_f32(&h)&&h.shared_half_ready);
    CHECK(lie_qwen_hc_take_shared_half(&h)&&!lie_qwen_hc_take_shared_half(&h));
    lie_qwen_hc_inject_ticket ticket={0};
    for(unsigned mismatch=0;mismatch<7;++mismatch) {
        CHECK(lie_qwen_hc_inject_publish(&ticket,a,a+1,a+2,a+3,a,2048));
        CHECK(lie_qwen_hc_inject_take(&ticket,mismatch==1?a+1:a,
            mismatch==2?a:a+1,mismatch==3?a:a+2,mismatch==4?a:a+3,
            mismatch==5?a+1:a,2048,mismatch!=6)==(mismatch==0));
        CHECK(ticket.rows==0&&!ticket.residual&&!ticket.partials);
        CHECK(!lie_qwen_hc_inject_take(&ticket,a,a+1,a+2,a+3,a,2048,true));
    }
    for(unsigned invalid=0;invalid<7;++invalid) {
        CHECK(lie_qwen_hc_inject_publish(&ticket,a,a+1,a+2,a+3,a,2048));
        CHECK(!lie_qwen_hc_inject_publish(&ticket,invalid==0?NULL:a,
            invalid==1?NULL:a+1,invalid==2?NULL:a+2,invalid==3?NULL:a+3,
            invalid==4?NULL:a,invalid==5?2047:invalid==6?2049:2048));
        CHECK(!ticket.rows&&!ticket.residual);
    }
    CHECK(!lie_qwen_hc_inject_publish(NULL,a,a+1,a+2,a+3,a,2048));
    CHECK(!lie_qwen_hc_inject_take(NULL,a,a+1,a+2,a+3,a,2048,true));
    CHECK(lie_qwen_hc_inject_publish(&ticket,a,a+1,a+2,a+3,a,2048));
    CHECK(!lie_qwen_hc_inject_take(&ticket,a,a+1,a+2,a+3,a,2049,true));
    CHECK(!ticket.rows);
    lie_qwen_hc_deferred_inject_ticket dt={0};
    const lie_qwen_hc_norm_state good={a,a+1,a+2,2048};
    for(unsigned mismatch=0;mismatch<10;++mismatch) {
        CHECK(lie_qwen_hc_deferred_inject_publish(&dt,&good,a+3,a+4));
        lie_qwen_hc_norm_state changed=good;
        if(mismatch==1)changed.residual=a+1;
        if(mismatch==2)changed.gamma=a;
        if(mismatch==3)changed.scales=a;
        if(mismatch==4)changed.rows=2047;
        if(mismatch==5)changed.rows=4096;
        CHECK(lie_qwen_hc_deferred_inject_take(&dt,mismatch==6?NULL:&changed,
            mismatch==7?a:a+3,mismatch==8?a:a+4,mismatch!=9)==(mismatch==0));
        CHECK(!dt.norm.rows&&!dt.norm.residual&&!dt.norm.scales&&!dt.weights&&!dt.partials);
        CHECK(!lie_qwen_hc_deferred_inject_take(&dt,&good,a+3,a+4,true));
    }
    for(unsigned invalid=0;invalid<8;++invalid) {
        CHECK(lie_qwen_hc_deferred_inject_publish(&dt,&good,a+3,a+4));
        lie_qwen_hc_norm_state bad=good;
        if(invalid==0)bad.residual=NULL;
        if(invalid==1)bad.gamma=NULL;
        if(invalid==2)bad.scales=NULL;
        if(invalid==3)bad.rows=2049;
        if(invalid==4)bad.rows=0;
        CHECK(!lie_qwen_hc_deferred_inject_publish(&dt,invalid==5?NULL:&bad,
            invalid==6?NULL:a+3,invalid==7?NULL:a+4));
        CHECK(!dt.norm.rows&&!dt.weights&&!dt.partials);
    }
    CHECK(!lie_qwen_hc_deferred_inject_publish(NULL,&good,a+3,a+4));
    CHECK(!lie_qwen_hc_deferred_inject_take(NULL,&good,a+3,a+4,true));
    puts("Qwen HC launch and state contract passed");return 0;
}
