/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer_reuse.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static lie_qwen_indexer_pair_binding binding(uint32_t rows) {
    lie_qwen_indexer_pair_binding b={
        (const float *)(uintptr_t)0x100000000ULL,
        (const void *)(uintptr_t)0x200000000ULL,
        (uint32_t *)(uintptr_t)0x300000000ULL,
        (float *)(uintptr_t)0x400000000ULL,
        (const uint32_t *)(uintptr_t)0x500000000ULL,
        (size_t)rows*512*4,65600u*128u*2u,
        (size_t)rows*2050*4,(size_t)rows*65600*4,
        rows,0,4,512,2050,65600};
    return b;
}

static void reject(const lie_qwen_indexer_pair_binding *b) {
    for (unsigned enabled=0;enabled<2;++enabled) {
        lie_qwen_indexer_plan plan,saved;
        memset(&plan,0xa5,sizeof plan);saved=plan;
        assert(lie_qwen_indexer_reuse_plan_make(b,enabled!=0,&plan)==LIE_QWEN_INDEXER_REUSE_REFUSED);
        assert(memcmp(&plan,&saved,sizeof plan)==0);
    }
}

int main(void) {
    unsigned accepted=0;
    for (uint32_t rows=2;rows<=1024;++rows)
    for (uint32_t first=0;first<=2048;first+=256)
    for (unsigned enabled=0;enabled<2;++enabled) {
        lie_qwen_indexer_pair_binding b=binding(rows);b.first_token=first;
        const bool wide=enabled && rows==512 && first<=1536 && first%512==0;
        lie_qwen_indexer_plan plan,control;
        assert(lie_qwen_indexer_float_carry_plan_make(&b,&control));
        const lie_qwen_indexer_reuse result=lie_qwen_indexer_reuse_plan_make(&b,enabled!=0,&plan);
        assert(result==(wide?LIE_QWEN_INDEXER_REUSE_EIGHT:LIE_QWEN_INDEXER_REUSE_FOUR));
        assert(plan.score.x==(rows+(wide?7u:3u))/(wide?8u:4u));
        assert(plan.score.y==control.score.y&&plan.score.z==control.score.z&&
            plan.score.threads==control.score.threads);
        assert(plan.mark.x==control.mark.x&&plan.mark.y==control.mark.y&&
            plan.mark.z==control.mark.z&&plan.mark.threads==control.mark.threads&&
            plan.noop==control.noop);accepted++;
    }
    lie_qwen_indexer_pair_binding b=binding(512);
    lie_qwen_indexer_plan plan;
    reject(NULL);
    assert(lie_qwen_indexer_reuse_plan_make(&b,true,NULL)==LIE_QWEN_INDEXER_REUSE_REFUSED);
    for (unsigned field=0;field<5;++field) {
        lie_qwen_indexer_pair_binding q=b;
        if(field==0)q.query=NULL;
        if(field==1)q.keys=NULL;
        if(field==2)q.mask=NULL;
        if(field==3)q.scores=NULL;
        if(field==4)q.position=NULL;
        reject(&q);
    }
    for (unsigned field=0;field<4;++field) {
        lie_qwen_indexer_pair_binding q=b;
        if(field==0)--q.query_bytes;
        if(field==1)--q.key_bytes;
        if(field==2)--q.mask_bytes;
        if(field==3)--q.score_bytes;
        reject(&q);
    }
    for (uint32_t rows=0;rows<=1025;++rows)if(rows<2||rows>1024) {
        lie_qwen_indexer_pair_binding q=b;q.rows=rows;reject(&q);
    }
    lie_qwen_indexer_pair_binding q=b;q.scores=(float *)q.mask;reject(&q);
    q=b;q.query=(const float *)(UINTPTR_MAX-3u);reject(&q);
    q=b;q.first_token=UINT32_MAX;reject(&q);
    q=b;q.budget=0;reject(&q);
    q=b;q.ratio=17;reject(&q);
    q=b;q.mask_words=2049;reject(&q);
    q=b;q.budget=511;
    assert(lie_qwen_indexer_reuse_plan_make(&q,true,&plan)==LIE_QWEN_INDEXER_REUSE_FOUR);
    q=b;q.ratio=8;
    assert(lie_qwen_indexer_reuse_plan_make(&q,true,&plan)==LIE_QWEN_INDEXER_REUSE_FOUR);
    assert(accepted==18414);
    printf("Indexer reuse C17: %u valid plans; borrowed spans checked without device reads\n",accepted);
    return 0;
}
