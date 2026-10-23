/* SPDX-License-Identifier: MIT */
#include "iq2-narrow-commit-probe.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    int32_t storage=0;
    lie_qwen_routed_request r={LIE_QWEN_ROUTED_IQ2_PAIR,16,64,512,640,2560,false};
    lie_qwen_routed_bindings b={&storage,&storage,&storage,NULL,NULL,
        &storage,&storage,&storage,&storage,&storage,NULL};
    lie_qwen_routed_plan p,before;
    assert(lie_iq2_narrow_commit_plan(&r,&b,&p));
    assert(p.fixed_iq2_bounds && p.grid.x==10 && p.grid.threads==256);
    memset(&before,0xa7,sizeof(before));p=before;
    assert(!lie_iq2_narrow_commit_plan(NULL,&b,&p));
    assert(!lie_iq2_narrow_commit_plan(&r,NULL,&p));
    assert(!lie_iq2_narrow_commit_plan(&r,&b,NULL));
    lie_qwen_routed_request q=r;
    q.tile_rows=128; assert(!lie_iq2_narrow_commit_plan(&q,&b,&p));
    q=r;q.m--;assert(!lie_iq2_narrow_commit_plan(&q,&b,&p));
    q=r;q.k=2304;assert(!lie_iq2_narrow_commit_plan(&q,&b,&p));
    q=r;q.storage_type=10;assert(!lie_iq2_narrow_commit_plan(&q,&b,&p));
    q=r;q.tiles=0;assert(!lie_iq2_narrow_commit_plan(&q,&b,&p));
    q=r;q.packed=true;assert(!lie_iq2_narrow_commit_plan(&q,&b,&p));
    q=r;q.operation=LIE_QWEN_ROUTED_F16_PAIR;
    assert(!lie_iq2_narrow_commit_plan(&q,&b,&p));
    lie_qwen_routed_bindings missing=b;
    missing.up=NULL;assert(!lie_iq2_narrow_commit_plan(&r,&missing,&p));
    missing=b;missing.weights=NULL;assert(!lie_iq2_narrow_commit_plan(&r,&missing,&p));
    missing=b;missing.input=NULL;assert(!lie_iq2_narrow_commit_plan(&r,&missing,&p));
    missing=b;missing.output=NULL;assert(!lie_iq2_narrow_commit_plan(&r,&missing,&p));
    assert(memcmp(&before,&p,sizeof(p))==0);
    puts("IQ2 narrow private capability/refusal passed; no GPU work");
    return 0;
}
