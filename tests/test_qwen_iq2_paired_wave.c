/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
#include "../tools/qualification/iq2-paired-wave-probe.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    lie_qwen_iq2_commit_request r={
        {LIE_QWEN_ROUTED_IQ2_PAIR,16,64,512,640,2560,false},
        2048,512,10,true,true,true};
    assert(lie_qwen_iq2_paired_wave_select(&r));
    assert(!lie_qwen_iq2_commit_select(&r));
    assert(!lie_qwen_iq2_paired_wave_select(NULL));
    for(unsigned fault=0;fault<18;++fault) {
        lie_qwen_iq2_commit_request q=r;
        switch(fault) {
        case 0:q.enabled=false;break;
        case 1:q.ordinary_prefill=false;break;
        case 2:q.qualified_target=false;break;
        case 3:q.tokens=1;break;case 4:q.tokens=2;break;
        case 5:q.tokens=8;break;case 6:q.tokens=2047;break;
        case 7:q.tokens=2049;break;case 8:q.experts=511;break;
        case 9:q.used=9;break;case 10:q.routed.tile_rows=128;break;
        case 11:q.routed.tile_rows=32;break;case 12:q.routed.packed=true;break;
        case 13:q.routed.m--;break;case 14:q.routed.k=2304;break;
        case 15:q.routed.storage_type=10;break;
        case 16:q.routed.operation=LIE_QWEN_ROUTED_F16_PAIR;break;
        case 17:q.routed.tiles=0;break;
        }
        assert(!lie_qwen_iq2_paired_wave_select(&q));
    }
    lie_qwen_iq2_commit_request wide=r;wide.routed.tile_rows=128;
    assert(lie_qwen_iq2_commit_select(&wide));
    assert(!lie_qwen_iq2_paired_wave_select(&wide));
    assert(!lie_qwen_iq2_commit_enabled(false,NULL));
    assert(!lie_qwen_iq2_commit_enabled(false,"0"));
    assert(lie_qwen_iq2_commit_enabled(false,"1"));
    int32_t storage=0;
    lie_qwen_routed_bindings b={&storage,&storage,&storage,NULL,NULL,
        &storage,&storage,&storage,&storage,&storage,NULL};
    for(uint32_t count=1;count<=1024;count*=2) {
        lie_qwen_routed_plan p,original;
        r.routed.tiles=count;
        assert(lie_qwen_routed_plan_make(&r.routed,&original));
        assert(lie_iq2_paired_wave_plan(&r.routed,&b,&p));
        assert(p.grid.x==original.grid.x && p.grid.y==original.grid.y &&
               p.grid.z==original.grid.z && p.tile_rows==original.tile_rows &&
               p.fixed_iq2_bounds==original.fixed_iq2_bounds &&
               p.last_error_query==original.last_error_query);
        assert(original.grid.threads==256 && p.grid.threads==128);
    }
    lie_qwen_routed_plan before,p;memset(&before,0xa7,sizeof(before));
    for(unsigned fault=0;fault<7;++fault) {
        lie_qwen_routed_bindings missing=b;p=before;
        switch(fault) {
        case 0:missing.weights=NULL;break;case 1:missing.up=NULL;break;
        case 2:missing.input=NULL;break;case 3:missing.output=NULL;break;
        case 4:missing.tiles=NULL;break;case 5:missing.rows_in=NULL;break;
        case 6:missing.rows_out=NULL;break;
        }
        assert(!lie_iq2_paired_wave_plan(&r.routed,&missing,&p));
        assert(memcmp(&p,&before,sizeof(p))==0);
    }
    puts("Private IQ2 paired-wave C17 model admission/refusal passed; no GPU work");
    return 0;
}
