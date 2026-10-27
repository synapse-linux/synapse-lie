/* SPDX-License-Identifier: MIT */
#include "lie/qwen_attention.h"
#include <stdio.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Attention fixed policy failed at %d: %s\n",__LINE__,#x); return 1; } } while (0)
int main(void) {
    const lie_qwen_fused_qkv_request valid={
        {LIE_GGUF_Q8_0,2560,13312,2048,true,2560},
        8192,24,2,256,64,false};
    CHECK(lie_qwen_attention_fixed_surface_select(&valid,true));
    CHECK(!lie_qwen_attention_fixed_surface_select(NULL,true));
    CHECK(!lie_qwen_attention_fixed_surface_select(&valid,false));
    unsigned cases=3;
    const uint32_t rows[]={0,1,8,32,1024,1025,2047,2048,2049,4096,6144,8192,UINT32_MAX};
    const uint32_t types[]={LIE_GGUF_Q8_0,LIE_GGUF_F32,LIE_GGUF_F16,LIE_GGUF_BF16,LIE_GGUF_Q2_K};
    const uint32_t batches[]={1024,2047,2048,8192,UINT32_MAX};
    for(size_t a=0;a<sizeof(rows)/sizeof(*rows);++a)
      for(size_t b=0;b<sizeof(types)/sizeof(*types);++b)
        for(size_t c=0;c<sizeof(batches)/sizeof(*batches);++c)
          for(unsigned flags=0;flags<8;++flags) {
            lie_qwen_fused_qkv_request r=valid;
            r.matrix.rows=rows[a];r.matrix.storage_type=types[b];r.max_batch=batches[c];
            r.matrix.prefill=(flags&1)!=0;r.projections_ready=(flags&2)!=0;
            const bool ordinary=(flags&4)!=0;
            const bool expected=rows[a]==2048&&types[b]==LIE_GGUF_Q8_0&&
                batches[c]>=2048&&r.matrix.prefill&&!r.projections_ready&&ordinary;
            unsigned char before[sizeof(r)];memcpy(before,&r,sizeof(r));
            CHECK(lie_qwen_attention_fixed_surface_select(&r,ordinary)==expected);
            CHECK(memcmp(before,&r,sizeof(r))==0);++cases;
          }
    for(unsigned defect=0;defect<8;++defect) {
        lie_qwen_fused_qkv_request r=valid;
        switch(defect) {
        case 0:r.matrix.k=2559;break;
        case 1:r.matrix.m=13311;break;
        case 2:r.matrix.max_half_cols=2559;break;
        case 3:r.heads=23;break;
        case 4:r.kv_heads=1;break;
        case 5:r.head_dim=128;break;
        case 6:r.rotary_dim=63;break;
        default:r.projections_ready=true;break;
        }
        CHECK(!lie_qwen_attention_fixed_surface_select(&r,true));++cases;
    }
    printf("Attention fixed policy: %u scope/shape/format/read-only cases; CPU ONLY, NOT-INFERENCE\n",cases);
    return 0;
}
