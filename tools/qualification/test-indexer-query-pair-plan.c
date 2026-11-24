/* SPDX-License-Identifier: MIT */
#include "indexer-query-pair.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static unsigned good,bad;
static lie_indexer_pair_binding binding(uint32_t n,uint32_t blocks) {
    const uint32_t words=(blocks+31)/32;
    return (lie_indexer_pair_binding){(void*)UINT64_C(0x100000000),
        (void*)UINT64_C(0x200000000),(void*)UINT64_C(0x300000000),
        (void*)UINT64_C(0x400000000),(void*)UINT64_C(0x500000000),
        (size_t)n*2048,(size_t)blocks*256,(size_t)n*words*4,
        (size_t)n*blocks*4,n,0,4,blocks<512?1:512,words,blocks};
}
static void reject(lie_indexer_pair_binding b) {
    lie_qwen_indexer_plan p,saved;
    memset(&p,0xa5,sizeof p);saved=p;
    assert(!lie_indexer_pair_plan_make(&b,&p));
    assert(!memcmp(&p,&saved,sizeof p));
    assert(!lie_qwen_indexer_float_carry_plan_make(&b,&p));
    assert(!memcmp(&p,&saved,sizeof p));++bad;
}
int main(void) {
    const uint32_t blocks[]={1,511,512,65536,65600};
    for(uint32_t n=2;n<=1024;++n) for(uint32_t ratio=1;ratio<=16;++ratio)
      for(unsigned k=0;k<sizeof blocks/sizeof blocks[0];++k) {
        lie_indexer_pair_binding b=binding(n,blocks[k]);b.ratio=ratio;
        lie_qwen_indexer_plan p,paired;
        assert(lie_indexer_pair_plan_make(&b,&p));
        assert(p.score.x==(n+1)/2&&p.score.y==(blocks[k]+255)/256&&p.score.threads==256);
        assert(p.mark.x==n&&p.mark.threads==256);paired=p;
        assert(lie_qwen_indexer_float_carry_plan_make(&b,&p));
        assert(p.score.x==(n+3)/4);
        assert(p.score.y==paired.score.y&&p.score.z==paired.score.z&&
               p.score.threads==paired.score.threads);
        assert(p.mark.x==paired.mark.x&&p.mark.y==paired.mark.y&&
               p.mark.z==paired.mark.z&&p.mark.threads==paired.mark.threads);
        assert(p.noop==paired.noop);++good;
    }
    const lie_indexer_pair_binding original=binding(512,65600);
    lie_indexer_pair_binding b=original;
    b.query=NULL;reject(b);b=original;b.keys=NULL;reject(b);
    b=original;b.mask=NULL;reject(b);b=original;b.scores=NULL;reject(b);
    b=original;b.position=NULL;reject(b);
    for(unsigned i=0;i<4;++i) {
        b=original;
        if(i==0)--b.query_bytes;
        if(i==1)--b.key_bytes;
        if(i==2)--b.mask_bytes;
        if(i==3)--b.score_bytes;
        reject(b);
    }
    b=original;b.rows=0;reject(b);b.rows=1;reject(b);b.rows=1025;reject(b);
    b=original;b.ratio=0;reject(b);b.ratio=17;reject(b);
    b=original;b.budget=0;reject(b);b.budget=65601;reject(b);
    b=original;b.max_blocks=0;reject(b);b.max_blocks=65601;reject(b);
    b=original;b.mask_words=2049;reject(b);
    b=original;b.first_token=UINT32_MAX;reject(b);
    b=original;b.keys=b.query;reject(b);b=original;b.scores=(void*)b.mask;reject(b);
    b=original;b.position=b.mask;reject(b);
    b=original;b.query=(void*)UINT64_C(0x100000001);reject(b);
    b=original;b.keys=(void*)UINT64_C(0x200000001);reject(b);
    b=original;b.scores=(void*)(UINTPTR_MAX-3);reject(b);
    b=original;b.mask_words=UINT32_MAX;b.mask_bytes=SIZE_MAX;reject(b);
    lie_qwen_indexer_plan p;
    assert(!lie_indexer_pair_plan_make(NULL,&p));assert(!lie_indexer_pair_plan_make(&original,NULL));
    assert(!lie_qwen_indexer_float_carry_plan_make(NULL,&p));
    assert(!lie_qwen_indexer_float_carry_plan_make(&original,NULL));
    printf("Indexer query-pair plan: %u valid, %u rejected; no GPU execution\n",good,bad);
    return good==81840&&bad==27?0:1;
}
