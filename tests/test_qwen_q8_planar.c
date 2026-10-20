/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_planar.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"Planar Q8 contract failed:%d: %s\n",__LINE__,#x);return 1;}}while(0)
int main(void) {
    lie_qwen_q8_planar_plan p;
    CHECK(lie_qwen_q8_planar_plan_make(248320,2560,SIZE_MAX,&p));
    CHECK(p.blocks==19865600&&p.mirror_bytes==675430400&&p.source_bytes==p.mirror_bytes);
    CHECK(p.codes_bytes==635699200&&p.scales_bytes==39731200&&
      p.scales_offset==p.codes_bytes&&p.input_stride==80&&p.vector_grid==248320);
    CHECK(lie_qwen_q8_planar_plan_valid(&p));
    lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,248320,1,false,0};
    CHECK(lie_qwen_q8_planar_vocabulary_eligible(&r,&p));
    r.prefill=true;CHECK(!lie_qwen_q8_planar_vocabulary_eligible(&r,&p));r.prefill=false;
    r.rows=2;CHECK(!lie_qwen_q8_planar_vocabulary_eligible(&r,&p));r.rows=1;
    r.storage_type=LIE_GGUF_F16;CHECK(!lie_qwen_q8_planar_vocabulary_eligible(&r,&p));r.storage_type=LIE_GGUF_Q8_0;
    r.m=16384;CHECK(!lie_qwen_q8_planar_vocabulary_eligible(&r,&p));r.m=248320;
    CHECK(!lie_qwen_q8_planar_vocabulary_eligible(NULL,&p)&&!lie_qwen_q8_planar_vocabulary_eligible(&r,NULL));
    const lie_qwen_q8_planar_plan saved=p;
    /* Every independently supplied extent/offset is checked before enqueue. */
#define BAD(field) do {p=saved;++p.field;CHECK(!lie_qwen_q8_planar_plan_valid(&p));CHECK(!lie_qwen_q8_planar_vocabulary_eligible(&r,&p));}while(0)
    BAD(abi_version);BAD(m);BAD(k);BAD(blocks);BAD(pack_grid);BAD(vector_grid);
    BAD(input_stride);BAD(source_bytes);BAD(codes_bytes);BAD(scales_offset);BAD(scales_bytes);BAD(mirror_bytes);
#undef BAD
    p=saved;CHECK(!lie_qwen_q8_planar_plan_make(248320,2560,675430399,&p));
    CHECK(!memcmp(&p,&saved,sizeof(p)));
    CHECK(lie_qwen_q8_planar_plan_make(248320,2560,675430400,&p));
    for(size_t m=1;m<=257;++m)for(size_t blocks=1;blocks<=9;++blocks) {
        CHECK(lie_qwen_q8_planar_plan_make(m,blocks*32,SIZE_MAX,&p));
        CHECK(p.blocks==m*blocks&&p.pack_grid==(m*blocks+255)/256&&
          p.mirror_bytes==m*blocks*34&&lie_qwen_q8_planar_plan_valid(&p));
        CHECK(!lie_qwen_q8_planar_vocabulary_eligible(&r,&p));
    }
    memset(&p,0xa5,sizeof(p));const lie_qwen_q8_planar_plan poison=p;
    const size_t invalid[][2]={{0,32},{1,0},{1,31},{1,33},{SIZE_MAX,32},
      {1,SIZE_MAX},{INT_MAX,32},{2,(size_t)INT_MAX},{(size_t)INT_MAX/8+1,32}};
    for(unsigned i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i) {
        CHECK(!lie_qwen_q8_planar_plan_make(invalid[i][0],invalid[i][1],SIZE_MAX,&p));
        CHECK(!memcmp(&p,&poison,sizeof(p)));
    }
    CHECK(!lie_qwen_q8_planar_plan_make(1,32,SIZE_MAX,NULL));
    CHECK(!lie_qwen_q8_planar_plan_valid(NULL));return 0;
}
