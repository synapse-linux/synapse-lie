/* SPDX-License-Identifier: MIT */
/* Workspace/indexing contract only. No model weights, GPU or CPU forward. */
#include "../src/models/glm53/qwen_mmq_internal.h"
#include <stdio.h>
#include <string.h>

static unsigned checks;
#define CHECK(x) do {++checks;if(!(x)) { \
    fprintf(stderr,"GLM matrix layout check failed at line %d: %s\n",__LINE__,#x); \
    return 1;}} while(0)
static int refusal(uint32_t type,uint32_t k,uint32_t m,uint32_t t,uint32_t e,
    uint32_t u,uint32_t unique,uint32_t tile,lie_status expected) {
    lie_glm53_mmq_plan p,original;memset(&p,0xa5,sizeof(p));original=p;
    CHECK(lie_glm53_mmq_plan_make(type,k,m,t,e,u,unique,tile,&p,NULL)==expected);
    CHECK(memcmp(&p,&original,sizeof(p))==0);return 0;
}
int main(void) {
    const uint32_t types[]={8,10,12,16},tokens[]={1,8,9,32,33,2048};
    for(unsigned i=0;i<4;++i)for(unsigned j=0;j<6;++j) {
        lie_glm53_mmq_plan dense,shared,unique;
        CHECK(lie_glm53_mmq_plan_make(types[i],4096,2048,tokens[j],1,1,0,0,&dense,NULL)==LIE_OK);
        CHECK(dense.input_rows==tokens[j] && dense.assignments==tokens[j]);
        CHECK(dense.input_bytes==(size_t)tokens[j]*4096*4);
        CHECK(dense.output_bytes==(size_t)tokens[j]*2048*4);
        CHECK(dense.ids_src_offset==0 && dense.id_blocks==0);
        CHECK(lie_glm53_mmq_plan_make(types[i],4096,2048,tokens[j],288,8,0,0,&shared,NULL)==LIE_OK);
        CHECK(lie_glm53_mmq_plan_make(types[i],4096,2048,tokens[j],288,8,1,0,&unique,NULL)==LIE_OK);
        CHECK(shared.assignments==tokens[j]*8 && unique.assignments==shared.assignments);
        CHECK(shared.input_rows==tokens[j] && unique.input_rows==tokens[j]*8);
        CHECK(unique.input_bytes==shared.input_bytes*8);
        CHECK(unique.output_bytes==shared.output_bytes && unique.scratch_bytes==shared.scratch_bytes);
        CHECK(shared.ids_src_offset>=shared.packed_bytes && shared.ids_src_offset%256==0);
        CHECK(shared.ids_dst_offset>=shared.ids_src_offset+shared.assignments*4u);
        CHECK(shared.bounds_offset>=shared.ids_dst_offset+shared.assignments*4u);
        CHECK(shared.ranks_offset>=shared.bounds_offset+289*4u);
        CHECK(shared.counts_offset>=shared.ranks_offset+shared.assignments*4u);
        CHECK(shared.scratch_bytes>=shared.counts_offset+(size_t)shared.id_blocks*289*4);
        CHECK(shared.scratch_bytes%256==0 && shared.scratch_bytes<=UINT64_C(2147483648));
    }
    lie_glm53_mmq_plan gate,down,ragged;
    CHECK(lie_glm53_mmq_plan_make(16,4096,2048,2048,288,8,0,0,&gate,NULL)==LIE_OK);
    CHECK(gate.weight_bytes==UINT64_C(622854144)); /* 16 IQ2 blocks *66 *2048 *288. */
    CHECK(gate.output_bytes==UINT64_C(134217728));
    CHECK(lie_glm53_mmq_plan_make(10,2048,4096,2048,288,8,1,0,&down,NULL)==LIE_OK);
    CHECK(down.weight_bytes==UINT64_C(792723456)); /* 8 Q2 blocks *84 *4096 *288. */
    CHECK(down.input_bytes==gate.output_bytes && down.output_bytes==UINT64_C(268435456));
    CHECK(lie_glm53_mmq_plan_make(8,256,9,33,3,2,0,16,&ragged,NULL)==LIE_OK);
    CHECK(ragged.assignments==66 && ragged.tile_columns==16 && ragged.id_blocks==1);
    CHECK(refusal(13,4096,2048,32,288,8,0,0,LIE_UNSUPPORTED)==0);
    CHECK(refusal(8,128,2048,32,288,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,0,288,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,2049,288,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,289,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,288,9,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,3,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,1,1,1,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,288,8,2,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,288,8,0,24,LIE_INVALID)==0);
    CHECK(refusal(8,16384,154880,2048,288,8,0,0,LIE_RESOURCE_LIMIT)==0);
    CHECK(refusal(16,4096,154880,2048,288,8,0,0,LIE_RESOURCE_LIMIT)==0);
    CHECK(lie_glm53_mmq_plan_make(8,256,9,1,1,1,0,0,NULL,NULL)==LIE_INVALID);
    printf("{\"checks\":%u,\"gpu_access\":false,\"model_forward\":false,"
           "\"scope\":\"C17 matrix workspace and indexing contract\"}\n",checks);
    return 0;
}
