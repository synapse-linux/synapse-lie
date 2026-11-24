/* SPDX-License-Identifier: MIT */
/* CPU borrowed-span admission only; no mapped device memory or model forward. */
#include "lie/qwen_f32_projection.h"
#include <stdio.h>
#include <string.h>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"F32 projection contract failed at %d: %s\n",__LINE__,#x);return 1;}}while(0)

static lie_qwen_f32_projection_binding binding(uint32_t m) {
    const lie_qwen_f32_projection_binding b={
        (const float*)(uintptr_t)0x10000000u,(const float*)(uintptr_t)0x20000000u,
        (float*)(uintptr_t)0x30000000u,(size_t)m*2560*4,2048u*2560u*4,
        (size_t)2048*m*4,0,2048,m,2560};
    return b;
}

static bool refused(const lie_qwen_f32_projection_binding *b) {
    lie_qwen_f32_projection_plan p,prior;
    memset(&p,0xa5,sizeof(p));memcpy(&prior,&p,sizeof(p));
    return !lie_qwen_f32_projection_plan_make(b,&p)&&!memcmp(&p,&prior,sizeof(p));
}

int main(void) {
    const uint32_t shapes[]={96,513};
    for(size_t i=0;i<2;++i) {
        lie_qwen_f32_projection_binding b=binding(shapes[i]),q;
        lie_qwen_f32_projection_plan p;
        CHECK(lie_qwen_f32_projection_plan_make(&b,&p));
        CHECK(p.variant==LIE_QWEN_F32_STACK_TILE32_K32&&p.threads==256);
        CHECK(p.grid_x==(i?17u:3u)&&p.grid_y==64&&p.shared_bytes==8448);
        CHECK(p.tile_m==32&&p.tile_n==32&&p.tile_k==32);
        CHECK(refused(NULL));CHECK(!lie_qwen_f32_projection_plan_make(&b,NULL));
        q=b;q.weights=NULL;CHECK(refused(&q));q=b;q.input=NULL;CHECK(refused(&q));
        q=b;q.output=NULL;CHECK(refused(&q));
        q=b;--q.weight_bytes;CHECK(refused(&q));q=b;--q.input_bytes;CHECK(refused(&q));
        q=b;--q.output_bytes;CHECK(refused(&q));
        q=b;q.weights=(const float*)((uintptr_t)b.weights+4);CHECK(refused(&q));
        q=b;q.input=(const float*)((uintptr_t)b.input+4);CHECK(refused(&q));
        q=b;q.output=(float*)((uintptr_t)b.output+1);CHECK(refused(&q));
        q=b;q.weights=(const float*)(UINTPTR_MAX&~(uintptr_t)15);CHECK(refused(&q));
        q=b;q.input=(const float*)(UINTPTR_MAX&~(uintptr_t)15);CHECK(refused(&q));
        q=b;q.output=(float*)(UINTPTR_MAX&~(uintptr_t)3);CHECK(refused(&q));
        q=b;q.output=(float*)b.weights;CHECK(refused(&q));
        q=b;q.output=(float*)((uintptr_t)b.weights+b.weight_bytes-4);CHECK(refused(&q));
        q=b;q.output=(float*)((uintptr_t)b.weights-4);CHECK(refused(&q));
        q=b;q.output=(float*)b.input;CHECK(refused(&q));
        q=b;q.output=(float*)((uintptr_t)b.input+b.input_bytes-4);CHECK(refused(&q));
        q=b;q.output=(float*)((uintptr_t)b.input-4);CHECK(refused(&q));
        /* The first byte beyond a read span is not an overlapping element. */
        q=b;q.output=(float*)((uintptr_t)b.weights+b.weight_bytes);
        CHECK(lie_qwen_f32_projection_plan_make(&q,&p));
        const uint32_t rows[]={0,1,8,9,32,2047,2049,UINT32_MAX};
        for(size_t j=0;j<sizeof(rows)/sizeof(*rows);++j){q=b;q.rows=rows[j];CHECK(refused(&q));}
        const uint32_t storage[]={1,8,30,UINT32_MAX};
        for(size_t j=0;j<sizeof(storage)/sizeof(*storage);++j){q=b;q.storage=storage[j];CHECK(refused(&q));}
        const uint32_t widths[]={0,95,97,512,514,UINT32_MAX};
        for(size_t j=0;j<sizeof(widths)/sizeof(*widths);++j){q=b;q.m=widths[j];CHECK(refused(&q));}
        q=b;--q.k;CHECK(refused(&q));q=b;++q.k;CHECK(refused(&q));
    }
    puts("F32 projection borrowed-span host contract passed; GPU numerics unverified");
    return 0;
}
