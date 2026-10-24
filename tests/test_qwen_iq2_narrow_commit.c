/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    lie_qwen_iq2_commit_request r = {
        {LIE_QWEN_ROUTED_IQ2_PAIR,16,64,512,640,2560,false},
        2048,512,10,true,true,true};
    assert(lie_qwen_iq2_narrow_commit_select(&r));
    assert(!lie_qwen_iq2_commit_select(&r));
    assert(!lie_qwen_iq2_narrow_commit_select(NULL));
    lie_qwen_iq2_commit_request q=r;
    q.routed.tile_rows=128;
    assert(!lie_qwen_iq2_narrow_commit_select(&q));
    assert(lie_qwen_iq2_commit_select(&q));
    const uint32_t rows[]={0,1,2,4,8,16,128,2047,2049,4096};
    for(unsigned i=0;i<sizeof(rows)/sizeof(rows[0]);++i) {
        q=r;q.tokens=rows[i];assert(!lie_qwen_iq2_narrow_commit_select(&q));
    }
    q=r;q.ordinary_prefill=false;assert(!lie_qwen_iq2_narrow_commit_select(&q));
    q=r;q.qualified_target=false;assert(!lie_qwen_iq2_narrow_commit_select(&q));
    q=r;q.enabled=false;assert(!lie_qwen_iq2_narrow_commit_select(&q));
    q=r;q.experts=511;assert(!lie_qwen_iq2_narrow_commit_select(&q));
    q=r;q.used=9;assert(!lie_qwen_iq2_narrow_commit_select(&q));
    q=r;q.routed.m--;assert(!lie_qwen_iq2_narrow_commit_select(&q));
    q=r;q.routed.k=2304;assert(!lie_qwen_iq2_narrow_commit_select(&q));
    q=r;q.routed.packed=true;assert(!lie_qwen_iq2_narrow_commit_select(&q));
    int32_t storage=0;
    lie_qwen_routed_bindings b={&storage,&storage,&storage,NULL,NULL,
        &storage,&storage,&storage,&storage,&storage,NULL};
    const uint32_t tiles[]={1,3,512,1024};
    for(unsigned i=0;i<sizeof(tiles)/sizeof(tiles[0]);++i) {
        lie_qwen_routed_plan actual,expected;
        r.routed.tiles=tiles[i];
        assert(lie_qwen_routed_plan_make(&r.routed,&expected));
        assert(expected.fixed_iq2_bounds);
        assert(lie_qwen_iq2_narrow_commit_plan(&r.routed,&b,&actual));
        assert(actual.grid.x==expected.grid.x && actual.grid.y==expected.grid.y &&
               actual.grid.z==expected.grid.z && actual.grid.threads==expected.grid.threads);
        assert(actual.tile_rows==expected.tile_rows &&
               actual.fixed_iq2_bounds==expected.fixed_iq2_bounds &&
               actual.last_error_query==expected.last_error_query);
        assert(actual.grid.x==10&&actual.grid.threads==256);
    }
    lie_qwen_routed_plan p,before;
    memset(&before,0xa7,sizeof(before));p=before;
    assert(!lie_qwen_iq2_narrow_commit_plan(NULL,&b,&p));
    assert(!lie_qwen_iq2_narrow_commit_plan(&r.routed,NULL,&p));
    assert(!lie_qwen_iq2_narrow_commit_plan(&r.routed,&b,NULL));
    q=r;q.routed.tile_rows=128;
    assert(!lie_qwen_iq2_narrow_commit_plan(&q.routed,&b,&p));
    q=r;q.routed.operation=LIE_QWEN_ROUTED_F16_PAIR;
    assert(!lie_qwen_iq2_narrow_commit_plan(&q.routed,&b,&p));
    q=r;q.routed.tiles=0;
    assert(!lie_qwen_iq2_narrow_commit_plan(&q.routed,&b,&p));
    lie_qwen_routed_bindings missing=b;
    missing.up=NULL;assert(!lie_qwen_iq2_narrow_commit_plan(&r.routed,&missing,&p));
    missing=b;missing.input=NULL;assert(!lie_qwen_iq2_narrow_commit_plan(&r.routed,&missing,&p));
    missing=b;missing.output=NULL;assert(!lie_qwen_iq2_narrow_commit_plan(&r.routed,&missing,&p));
    assert(memcmp(&before,&p,sizeof(p))==0);
    puts("Separate IQ2 BN64 shared selection/refusal passed; no GPU work");
    return 0;
}
