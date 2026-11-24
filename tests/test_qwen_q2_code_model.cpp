// SPDX-License-Identifier: MIT
// CPU ownership/selection recorder. No GPU or original-weight inference.
#include "../kernels/hip/qwen_flash/q2_code_model_entry.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>

static unsigned native_calls, candidate_calls, residency_calls;
static bool resident_ok=true, submit_ok=true;
static const lie_qwen_routed_request *seen_request;
static const lie_qwen_routed_bindings *seen_binding;
static void *seen_stream;
extern "C" bool lie_hip_qwen_q2_code_global32_resident() {
    ++residency_calls; return resident_ok;
}
static bool record(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b,void *s) {
    seen_request=r;seen_binding=b;seen_stream=s;return submit_ok;
}
extern "C" bool lie_hip_qwen_routed(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b,void *s) {
    ++native_calls;return record(r,b,s);
}
extern "C" bool lie_hip_qwen_routed_q2_code_global32(
    const lie_qwen_routed_request *r,const lie_qwen_routed_bindings *b,void *s) {
    ++candidate_calls;return record(r,b,s);
}
int main() {
    lie_qwen_routed_request r{LIE_QWEN_ROUTED_Q2_SCALED_HALF,10,48,513,2560,640,false};
    lie_qwen_routed_bindings b{};
    auto *stream=reinterpret_cast<void *>(uintptr_t{0x1000});
    for(bool enabled : {false,true}) {
        native_calls=candidate_calls=residency_calls=0;
        assert(LieQ2CodeModelEnqueue(&r,&b,2048,true,enabled,stream));
        assert(residency_calls==1 && native_calls==!enabled && candidate_calls==enabled);
        assert(seen_request==&r && seen_binding==&b && seen_stream==stream);
        submit_ok=false;
        assert(!LieQ2CodeModelEnqueue(&r,&b,2048,true,enabled,stream));
        assert(residency_calls==2 && native_calls==2u*!enabled && candidate_calls==2u*enabled);
        submit_ok=true;resident_ok=false;
        assert(!LieQ2CodeModelEnqueue(&r,&b,2048,true,enabled,stream));
        assert(residency_calls==3 && native_calls==2u*!enabled && candidate_calls==2u*enabled);
        resident_ok=true;
    }
    unsigned refusals=0;
    for(unsigned bad=0;bad<11;++bad) {
        auto v=r;uint32_t rows=2048;bool ordinary=true;
        switch(bad) {
        case 0:rows=1;break;case 1:rows=32;break;case 2:rows=2047;break;
        case 3:ordinary=false;break;case 4:v.storage_type=8;break;
        case 5:v.m--;break;case 6:v.k=768;break;case 7:v.tile_rows=16;break;
        case 8:v.packed=true;break;case 9:v.tiles=0;break;
        default:v.operation=LIE_QWEN_ROUTED_Q2_SCALED;
        }
        assert(!lie_qwen_routed_code_global32_eligible(&v,rows,ordinary));
        native_calls=candidate_calls=residency_calls=0;
        assert(LieQ2CodeModelEnqueue(&v,&b,rows,ordinary,true,stream));
        assert(native_calls==1 && candidate_calls==0 && residency_calls==0);
        ++refusals;
    }
    assert(!lie_qwen_routed_code_global32_eligible(nullptr,2048,true));
    std::cout << refusals+1 << " admission refusals; equal residency; borrowed arguments; no retry; CPU only\n";
}
