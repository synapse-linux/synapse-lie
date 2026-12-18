/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
#include "../tools/qualification/iq2-feature-wide-probe.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const uint32_t widths[] = {64, 128};
    unsigned refusals = 0;
    for (unsigned width = 0; width < 2; ++width) {
        const uint32_t rows = widths[width];
        const lie_qwen_iq2_commit_request base = {
            {LIE_QWEN_ROUTED_IQ2_PAIR, 16, rows, 512, 640, 2560, false},
            2048, 512, 10, true, true, true};
        assert(lie_qwen_iq2_feature_wide_select(&base, rows));
        assert(!lie_qwen_iq2_feature_wide_select(&base, widths[1-width]));
        assert(lie_qwen_iq2_commit_select(&base) == (rows == 128));
        assert(lie_qwen_iq2_narrow_commit_select(&base) == (rows == 64));
        assert(!lie_qwen_iq2_feature_wide_select(NULL, rows));
        const uint32_t invalid[] = {0, 1, 32, 256, UINT32_MAX};
        for (unsigned i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i) {
            assert(!lie_qwen_iq2_feature_wide_select(&base, invalid[i]));
            ++refusals;
        }
        for (unsigned fault = 0; fault < 18; ++fault) {
            lie_qwen_iq2_commit_request r = base;
            switch (fault) {
            case 0: r.enabled = false; break;
            case 1: r.qualified_target = false; break;
            case 2: r.ordinary_prefill = false; break;
            case 3: r.tokens = 1; break;
            case 4: r.tokens = 8; break;
            case 5: r.tokens = 2047; break;
            case 6: r.tokens = 2049; break;
            case 7: r.experts = 511; break;
            case 8: r.used = 9; break;
            case 9: r.routed.tile_rows = widths[1-width]; break;
            case 10: r.routed.tile_rows = 32; break;
            case 11: r.routed.packed = true; break;
            case 12: r.routed.m = 639; break;
            case 13: r.routed.k = 2304; break;
            case 14: r.routed.storage_type = 10; break;
            case 15: r.routed.operation = LIE_QWEN_ROUTED_F16_PAIR; break;
            case 16: r.routed.tiles = 0; break;
            case 17: r.routed.operation = LIE_QWEN_ROUTED_Q2; break;
            }
            assert(!lie_qwen_iq2_feature_wide_select(&r, rows));
            ++refusals;
        }
    }
    assert(refusals == 46);
    assert(!lie_qwen_iq2_feature_wide_scope_allowed(NULL, false));
    const uint32_t frontiers[] = {2047,2048,4096,6144,8192,8193,16384,
                                  65536,262144,262145,UINT32_MAX};
    for (unsigned i = 0; i < sizeof(frontiers)/sizeof(*frontiers); ++i) {
        const uint32_t n = frontiers[i];
        if (n < 2048) continue;
        lie_qwen_iq2_prefill_scope s = {n-2048,2048,UINT32_MAX,true,false};
        assert(lie_qwen_iq2_feature_wide_scope_allowed(&s,false) == (n<=8192));
        assert(lie_qwen_iq2_feature_wide_scope_allowed(&s,true) == (n<=262144));
        s.ordinary_prefill=false;
        assert(!lie_qwen_iq2_feature_wide_scope_allowed(&s,true));
    }
    const lie_qwen_iq2_prefill_scope invalid_scopes[] = {
        {0,2047,8192,true,false},{0,1,8192,true,false},{0,0,8192,true,false},
        {0,2048,0,true,false},{0,2048,2047,true,false},{UINT32_MAX-1024,2048,UINT32_MAX,true,false},
        {8193,2048,8192,true,false},{0,2048,8192,false,false}};
    for (unsigned i=0;i<sizeof(invalid_scopes)/sizeof(*invalid_scopes);++i) {
        assert(!lie_qwen_iq2_feature_wide_scope_allowed(invalid_scopes+i,false));
        assert(!lie_qwen_iq2_feature_wide_scope_allowed(invalid_scopes+i,true));
    }
    /* The owned C17 plan must preserve the retained private geometry/bindings. */
    int32_t value=0;
    const lie_qwen_routed_bindings b={&value,&value,&value,NULL,NULL,
        &value,&value,&value,&value,&value,NULL};
    for (unsigned width=0;width<2;++width) {
        for (uint32_t count=1;count<=1024;count*=2) {
            const lie_qwen_routed_request r={LIE_QWEN_ROUTED_IQ2_PAIR,16,
                widths[width],count,640,2560,false};
            lie_qwen_routed_plan old,new_plan;
            assert(lie_iq2_feature_wide_plan(&r,&b,&old));
            assert(lie_qwen_iq2_feature_wide_plan(&r,&b,&new_plan));
            assert(old.grid.x==new_plan.grid.x && old.grid.y==new_plan.grid.y &&
                   old.grid.z==new_plan.grid.z && old.grid.threads==new_plan.grid.threads);
            assert(old.tile_rows==new_plan.tile_rows &&
                   old.fixed_iq2_bounds==new_plan.fixed_iq2_bounds &&
                   old.last_error_query==new_plan.last_error_query);
        }
    }
    lie_qwen_routed_plan before,out;memset(&before,0xa7,sizeof(before));
    const lie_qwen_routed_request good={LIE_QWEN_ROUTED_IQ2_PAIR,16,128,1,640,2560,false};
    for (unsigned fault=0;fault<12;++fault) {
        lie_qwen_routed_request r=good;lie_qwen_routed_bindings missing=b;
        out=before;
        switch(fault) {
        case 0:r.tile_rows=32;break;case 1:r.storage_type=10;break;
        case 2:r.m=639;break;case 3:r.k=2304;break;
        case 4:r.tiles=0;break;case 5:r.packed=true;break;
        case 6:missing.weights=NULL;break;case 7:missing.up=NULL;break;
        case 8:missing.input=NULL;break;case 9:missing.output=NULL;break;
        case 10:missing.rows_in=NULL;break;case 11:missing.bounds=NULL;break;
        }
        assert(!lie_qwen_iq2_feature_wide_plan(&r,&missing,&out));
        assert(memcmp(&out,&before,sizeof(out))==0);
    }
    assert(!lie_qwen_iq2_feature_wide_plan(NULL,&b,&out));
    assert(!lie_qwen_iq2_feature_wide_plan(&good,NULL,&out));
    assert(!lie_qwen_iq2_feature_wide_plan(&good,&b,NULL));
    puts("IQ2 feature-wide shared phase/width admission passed; no GPU work");
    return 0;
}
