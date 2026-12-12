/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vector.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"Qwen vector failed at %d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void) {
    lie_qwen_dense_request req={LIE_GGUF_Q8_0,6144,2560,0,false,0};
    lie_qwen_vector_plan plan,unchanged;
    for(uint32_t n=0;n<=49;n++){
        req.rows=n;
        memset(&plan,0xa5,sizeof(plan));unchanged=plan;
        CHECK(lie_qwen_vector_target_output_plan_make(&req,&plan)==(n>=9&&n<=16));
        if(n<9||n>16){CHECK(!memcmp(&plan,&unchanged,sizeof(plan)));continue;}
        CHECK(plan.route==LIE_QWEN_VECTOR_MATRIX&&plan.specialization==1&&
              plan.threads==256&&plan.grid_x==160&&plan.grid_y==1&&
              plan.input_stride==192&&plan.ragged==(n<16)&&!plan.gated);
        CHECK(lie_qwen_vector_plan_make(n,2560,6144,false,&plan)&&plan.route==LIE_QWEN_VECTOR_BATCH);
        CHECK(lie_qwen_vector_cache_plan_make(n,2560,6144,false,&plan)&&plan.route==LIE_QWEN_VECTOR_BATCH);
    }
    req.rows=16;plan=unchanged;
    CHECK(!lie_qwen_vector_target_output_plan_make(NULL,&plan));
    CHECK(!lie_qwen_vector_target_output_plan_make(&req,NULL));
    req.prefill=true;CHECK(!lie_qwen_vector_target_output_plan_make(&req,&plan));
    req.prefill=false;req.k=640;CHECK(!lie_qwen_vector_target_output_plan_make(&req,&plan));
    req.k=6144;req.m=2559;CHECK(!lie_qwen_vector_target_output_plan_make(&req,&plan));
    req.m=2560;req.storage_type=LIE_GGUF_F16;
    CHECK(!lie_qwen_vector_target_output_plan_make(&req,&plan)&&!memcmp(&plan,&unchanged,sizeof(plan)));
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
    /* Pinned cache-profile witnesses. Cross the32/48 boundary, group grid,
     * ragged output rows and unsupported shape; legacy admission stays intact. */
    const size_t shapes[][2]={{1024,2560},{1025,2560},{2560,2560},{10240,2560},{10240,320}};
    for(size_t s=0;s<sizeof(shapes)/sizeof(shapes[0]);++s){
      const size_t m=shapes[s][0],k=shapes[s][1];
      for(size_t n=64;n<=8192;n*=2){
        CHECK(lie_qwen_vector_cache_plan_make(n,m,k,false,&p));
        CHECK(p.route==LIE_QWEN_VECTOR_MATRIX_GROUPED&&p.grid_y==n/32&&
          p.grid_x==(m+15)/16&&p.specialization==2&&p.threads==256&&!p.ragged&&!p.gated);
        CHECK(!lie_qwen_vector_plan_make(n,m,k,false,&p));
        CHECK(!lie_qwen_vector_cache_plan_make(n,m,k,true,&p));
      }
      for(size_t n=9;n<=32;++n){
        CHECK(lie_qwen_vector_cache_plan_make(n,m,k,false,&p));
        CHECK(p.route==LIE_QWEN_VECTOR_MATRIX&&p.grid_y==1&&p.specialization==(n+15)/16&&p.ragged==(n%16!=0));
      }
      memset(&p,0xa5,sizeof(p));original=p;
      CHECK(!lie_qwen_vector_cache_plan_make(65,m,k,false,&p)&&!memcmp(&p,&original,sizeof(p)));
    }
    CHECK(!lie_qwen_vector_cache_plan_make(64,1023,2560,false,&p));
    CHECK(!lie_qwen_vector_cache_plan_make(64,10239,320,false,&p));
    CHECK(!lie_qwen_vector_cache_plan_make(33,1024,2560,false,&p));
    CHECK(!lie_qwen_vector_cache_plan_make(64,INT_MAX,2560,false,&p));
    CHECK(!lie_qwen_vector_cache_plan_make(SIZE_MAX,1024,2560,false,&p));
    /* Selected native leaves retain the legacy profile and exact geometry. */
    for(size_t n=1;n<=8;++n)for(unsigned gate=0;gate<2;++gate){
      CHECK(lie_qwen_vector_native_plan_make(n,4,10240,gate!=0,&p));
      CHECK(p.route==(n>1?LIE_QWEN_VECTOR_SCATTER:gate?LIE_QWEN_VECTOR_SINGLE:LIE_QWEN_VECTOR_AHEAD));
      CHECK(p.threads==32&&p.grid_x==4&&p.grid_y==1&&p.gated==(gate!=0));
      CHECK(lie_qwen_vector_plan_make(n,4,10240,gate!=0,&p)&&p.route==LIE_QWEN_VECTOR_SINGLE);
      CHECK(lie_qwen_vector_cache_plan_make(n,4,10240,gate!=0,&p)&&p.route==LIE_QWEN_VECTOR_SINGLE);
      CHECK(lie_qwen_vector_native_plan_make(n,320,10240,false,&p)&&p.route==LIE_QWEN_VECTOR_HC);
    }
    CHECK(lie_qwen_vector_native_plan_make(1,64,5120,false,&p)&&p.route==LIE_QWEN_VECTOR_AHEAD);
    CHECK(lie_qwen_vector_native_plan_make(1,65,5120,false,&p)&&p.route==LIE_QWEN_VECTOR_SINGLE);
    CHECK(lie_qwen_vector_native_plan_make(1,4,10208,false,&p)&&p.route==LIE_QWEN_VECTOR_SINGLE);
    memset(&p,0xa5,sizeof(p));original=p;
    CHECK(!lie_qwen_vector_native_plan_make(9,4,10240,true,&p)&&!memcmp(&p,&original,sizeof(p)));
    CHECK(!lie_qwen_vector_native_plan_make(1,INT_MAX,10240,false,&p)&&!memcmp(&p,&original,sizeof(p)));
    /* Diagnostic row-wave policy must not leak into prefill or MTP. */
    for(uint32_t m=13312;m<=16384;m+=3072)for(uint32_t waves=4;waves<=8;waves*=2){
      lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m,1,false,0};
      CHECK(lie_qwen_vector_row_waves_plan_make(&r,waves,&p));
      CHECK(p.route==LIE_QWEN_VECTOR_ROW_WAVES&&p.specialization==waves&&
        p.grid_x==m/waves&&p.threads==32*waves&&p.grid_y==1&&!p.gated&&!p.ragged);
      CHECK(lie_qwen_vector_native_plan_make(1,m,2560,false,&p)&&
        p.route==LIE_QWEN_VECTOR_SINGLE&&p.threads==32&&p.grid_x==m);
      memset(&p,0xa5,sizeof(p));original=p;
      r.prefill=true;
      CHECK(!lie_qwen_vector_row_waves_plan_make(&r,waves,&p)&&!memcmp(&p,&original,sizeof(p)));
      r.prefill=false;r.rows=2;CHECK(!lie_qwen_vector_row_waves_plan_make(&r,waves,&p));
      r.rows=1;r.storage_type=LIE_GGUF_F16;CHECK(!lie_qwen_vector_row_waves_plan_make(&r,waves,&p));
      r.storage_type=LIE_GGUF_Q8_0;r.k=2592;CHECK(!lie_qwen_vector_row_waves_plan_make(&r,waves,&p));
      r.k=2560;
      for(uint32_t tail=1;tail<=3;++tail){r.m=m-tail;CHECK(!lie_qwen_vector_row_waves_plan_make(&r,waves,&p));
        lie_qwen_vector_plan fallback;CHECK(lie_qwen_vector_native_plan_make(1,r.m,r.k,false,&fallback)&&fallback.route==LIE_QWEN_VECTOR_SINGLE);}
      r.m=m;
      for(uint32_t bad=0;bad<17;++bad)if(bad!=4&&bad!=8)CHECK(!lie_qwen_vector_row_waves_plan_make(&r,bad,&p));
      r.m=248320;CHECK(!lie_qwen_vector_row_waves_plan_make(&r,waves,&p));
      CHECK(!lie_qwen_vector_row_waves_plan_make(NULL,waves,&p)&&!memcmp(&p,&original,sizeof(p)));
      CHECK(!lie_qwen_vector_row_waves_plan_make(&r,waves,NULL));
    }
    /* K cooperation keeps one output row per CTA; no independent-row grouping. */
    for(uint32_t m=13312;m<=16384;m+=3072){
      lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m,1,false,0};
      CHECK(lie_qwen_vector_k_cooperative_plan_make(&r,&p));
      CHECK(lie_qwen_vector_k_cooperative_eligible(&r,true));
      CHECK(!lie_qwen_vector_k_cooperative_eligible(&r,false));
      CHECK(p.route==LIE_QWEN_VECTOR_K_COOPERATIVE&&p.grid_x==m&&
        p.grid_y==1&&p.threads==64&&p.specialization==2&&p.input_stride==80&&!p.gated&&!p.ragged);
      memset(&p,0xa5,sizeof p);original=p;
      r.prefill=true;CHECK(!lie_qwen_vector_k_cooperative_plan_make(&r,&p));
      CHECK(!lie_qwen_vector_k_cooperative_eligible(&r,true));
      r.prefill=false;r.rows=2;CHECK(!lie_qwen_vector_k_cooperative_plan_make(&r,&p));
      CHECK(!lie_qwen_vector_k_cooperative_eligible(&r,true));
      r.rows=1;r.k=2592;CHECK(!lie_qwen_vector_k_cooperative_plan_make(&r,&p));
      r.k=2560;r.storage_type=LIE_GGUF_F16;CHECK(!lie_qwen_vector_k_cooperative_plan_make(&r,&p));
      r.storage_type=LIE_GGUF_Q8_0;r.m=m-1;CHECK(!lie_qwen_vector_k_cooperative_plan_make(&r,&p));
      CHECK(!lie_qwen_vector_k_cooperative_plan_make(NULL,&p));
      CHECK(!lie_qwen_vector_k_cooperative_eligible(NULL,true));
      CHECK(!lie_qwen_vector_k_cooperative_plan_make(&r,NULL));
      CHECK(!memcmp(&p,&original,sizeof p));
    }
    CHECK(LIE_QWEN_VECTOR_DEFAULT_LOOKAHEAD == 10u);
    /* Lookahead must change load scheduling only inside singleton AR. */
    for(uint32_t m=13312;m<=16384;m+=3072)for(uint32_t steps=2;steps<=10;steps+=8){
      lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m,1,false,0};
      CHECK(lie_qwen_vector_lookahead_plan_make(&r,steps,&p));
      CHECK(p.route==LIE_QWEN_VECTOR_LOOKAHEAD&&p.specialization==steps&&
        p.grid_x==m&&p.threads==32&&p.grid_y==1&&!p.gated&&!p.ragged);
      memset(&p,0xa5,sizeof(p));original=p;
      r.prefill=true;CHECK(!lie_qwen_vector_lookahead_plan_make(&r,steps,&p));
      r.prefill=false;r.rows=2;CHECK(!lie_qwen_vector_lookahead_plan_make(&r,steps,&p));
      r.rows=1;r.storage_type=LIE_GGUF_F16;CHECK(!lie_qwen_vector_lookahead_plan_make(&r,steps,&p));
      r.storage_type=LIE_GGUF_Q8_0;r.k=2592;CHECK(!lie_qwen_vector_lookahead_plan_make(&r,steps,&p));
      r.k=2560;
      for(uint32_t tail=1;tail<=3;++tail){r.m=m-tail;CHECK(!lie_qwen_vector_lookahead_plan_make(&r,steps,&p));
        lie_qwen_vector_plan fallback;CHECK(lie_qwen_vector_native_plan_make(1,r.m,r.k,false,&fallback)&&fallback.route==LIE_QWEN_VECTOR_SINGLE);}
      r.m=m;
      for(uint32_t bad=0;bad<21;++bad)if(bad!=2&&bad!=10)CHECK(!lie_qwen_vector_lookahead_plan_make(&r,bad,&p));
      r.m=248320;CHECK(!lie_qwen_vector_lookahead_plan_make(&r,steps,&p));
      CHECK(!lie_qwen_vector_lookahead_plan_make(NULL,steps,&p)&&!memcmp(&p,&original,sizeof(p)));
      CHECK(!lie_qwen_vector_lookahead_plan_make(&r,steps,NULL));
    }
    /* Cooperative input and global control share exactly the8-wave envelope. */
    for(uint32_t m=13312;m<=16384;m+=3072)for(unsigned shared=0;shared<2;++shared){
      lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m,1,false,0};
      CHECK(lie_qwen_vector_shared_input_plan_make(&r,shared,&p));
      CHECK(p.route==(shared?LIE_QWEN_VECTOR_SHARED_INPUT:LIE_QWEN_VECTOR_ROW_WAVES)&&
            p.specialization==8&&p.grid_x==m/8&&p.threads==256&&p.grid_y==1&&
            p.input_stride==80&&!p.gated&&!p.ragged);
      memset(&p,0xa5,sizeof(p));original=p;
      r.prefill=true;CHECK(!lie_qwen_vector_shared_input_plan_make(&r,shared,&p));
      r.prefill=false;r.rows=2;CHECK(!lie_qwen_vector_shared_input_plan_make(&r,shared,&p));
      r.rows=1;r.storage_type=LIE_GGUF_F16;CHECK(!lie_qwen_vector_shared_input_plan_make(&r,shared,&p));
      r.storage_type=LIE_GGUF_Q8_0;r.k=2592;CHECK(!lie_qwen_vector_shared_input_plan_make(&r,shared,&p));
      r.k=2560;r.m=m-1;CHECK(!lie_qwen_vector_shared_input_plan_make(&r,shared,&p));
      r.m=248320;CHECK(!lie_qwen_vector_shared_input_plan_make(&r,shared,&p));
      CHECK(!lie_qwen_vector_shared_input_plan_make(NULL,shared,&p));
      CHECK(!lie_qwen_vector_shared_input_plan_make(&r,shared,NULL));
      CHECK(!memcmp(&p,&original,sizeof(p)));
    }
    /* Independent output rows share registers, never a multi-input regime. */
    for(uint32_t m=13312;m<=16384;m+=3072)for(uint32_t rows=2;rows<=4;rows*=2){
      lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m,1,false,0};
      CHECK(lie_qwen_vector_register_rows_plan_make(&r,rows,&p));
      CHECK(p.route==LIE_QWEN_VECTOR_REGISTER_ROWS&&p.specialization==rows&&
        p.grid_x==m/rows&&p.threads==32&&p.grid_y==1&&p.input_stride==80&&
        !p.gated&&!p.ragged);
      memset(&p,0xa5,sizeof(p));original=p;
      r.prefill=true;CHECK(!lie_qwen_vector_register_rows_plan_make(&r,rows,&p));
      r.prefill=false;r.rows=2;CHECK(!lie_qwen_vector_register_rows_plan_make(&r,rows,&p));
      r.rows=1;r.storage_type=LIE_GGUF_F16;CHECK(!lie_qwen_vector_register_rows_plan_make(&r,rows,&p));
      r.storage_type=LIE_GGUF_Q8_0;r.k=2592;CHECK(!lie_qwen_vector_register_rows_plan_make(&r,rows,&p));
      r.k=2560;
      for(uint32_t tail=1;tail<=4;++tail){r.m=m-tail;CHECK(!lie_qwen_vector_register_rows_plan_make(&r,rows,&p));}
      r.m=m;
      for(uint32_t bad=0;bad<=16;++bad)if(bad!=2&&bad!=4)CHECK(!lie_qwen_vector_register_rows_plan_make(&r,bad,&p));
      r.m=248320;CHECK(!lie_qwen_vector_register_rows_plan_make(&r,rows,&p));
      CHECK(!lie_qwen_vector_register_rows_plan_make(NULL,rows,&p));
      CHECK(!lie_qwen_vector_register_rows_plan_make(&r,rows,NULL));
      CHECK(!memcmp(&p,&original,sizeof(p)));
      CHECK(lie_qwen_vector_native_plan_make(1,m,2560,false,&p)&&p.route==LIE_QWEN_VECTOR_SINGLE&&p.grid_x==m);
    }
    puts("Qwen vector policy passed");return 0;
}
