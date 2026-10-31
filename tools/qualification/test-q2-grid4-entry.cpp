// SPDX-License-Identifier: MIT
#include "q2-grid4-probe.h"
#include "q2-grid4-entry.inc"
#include <cassert>
#include <cstdint>
int main() {
    lie_qwen_routed_request request{LIE_QWEN_ROUTED_Q2_SCALED_HALF,10,48,513,2560,640,false};
    const auto ptr=[](std::uintptr_t n){return reinterpret_cast<void *>(n*256);};
    lie_qwen_routed_bindings bindings{ptr(1),nullptr,ptr(2),
        static_cast<float *>(ptr(3)),nullptr,static_cast<int32_t *>(ptr(4)),
        static_cast<int32_t *>(ptr(5)),static_cast<int32_t *>(ptr(6)),
        static_cast<int32_t *>(ptr(7)),nullptr,ptr(8)};
    unsigned calls=0;bool succeeds=true;
    auto enqueue=[&](const auto &r,const auto &b,const auto &p,void *stream) {
        ++calls;assert(&r==&request && &b==&bindings && stream==ptr(9));
        assert(p.grid.x==20 && p.grid.y==513 && p.grid.z==1 && p.grid.threads==256);
        assert(r.k==640 && b.inverse==bindings.inverse);return succeeds;
    };
    assert(lie_q2_grid4_entry(&request,&bindings,ptr(9),enqueue) && calls==1);
    succeeds=false;assert(!lie_q2_grid4_entry(&request,&bindings,ptr(9),enqueue) && calls==2);
    auto bad=request;bad.m=2559;assert(!lie_q2_grid4_entry(&bad,&bindings,ptr(9),enqueue));
    bad=request;bad.k=768;assert(!lie_q2_grid4_entry(&bad,&bindings,ptr(9),enqueue));
    bad=request;bad.tile_rows=16;assert(!lie_q2_grid4_entry(&bad,&bindings,ptr(9),enqueue));
    bad=request;bad.tile_rows=64;assert(!lie_q2_grid4_entry(&bad,&bindings,ptr(9),enqueue));
    bad=request;bad.tiles=0;assert(!lie_q2_grid4_entry(&bad,&bindings,ptr(9),enqueue));
    bad=request;bad.packed=true;assert(!lie_q2_grid4_entry(&bad,&bindings,ptr(9),enqueue));
    bad=request;bad.storage_type=16;assert(!lie_q2_grid4_entry(&bad,&bindings,ptr(9),enqueue));
    bad=request;bad.operation=LIE_QWEN_ROUTED_Q2;assert(!lie_q2_grid4_entry(&bad,&bindings,ptr(9),enqueue));
    assert(!lie_q2_grid4_entry(nullptr,&bindings,ptr(9),enqueue));
    assert(!lie_q2_grid4_entry(&request,nullptr,ptr(9),enqueue));
    auto missing=bindings;missing.weights=nullptr;assert(!lie_q2_grid4_entry(&request,&missing,ptr(9),enqueue));
    missing=bindings;missing.input=nullptr;assert(!lie_q2_grid4_entry(&request,&missing,ptr(9),enqueue));
    missing=bindings;missing.tiles=nullptr;assert(!lie_q2_grid4_entry(&request,&missing,ptr(9),enqueue));
    missing=bindings;missing.bounds=nullptr;assert(!lie_q2_grid4_entry(&request,&missing,ptr(9),enqueue));
    missing=bindings;missing.rows_in=nullptr;assert(!lie_q2_grid4_entry(&request,&missing,ptr(9),enqueue));
    missing=bindings;missing.rows_out=nullptr;assert(!lie_q2_grid4_entry(&request,&missing,ptr(9),enqueue));
    missing=bindings;missing.inverse=nullptr;assert(!lie_q2_grid4_entry(&request,&missing,ptr(9),enqueue));
    missing=bindings;missing.output_half=nullptr;assert(!lie_q2_grid4_entry(&request,&missing,ptr(9),enqueue));
    assert(calls==2); // No enqueue or fallback after any refused input.
}
