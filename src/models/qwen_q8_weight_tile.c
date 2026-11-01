/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_weight_tile.h"
#include <stdint.h>

bool lie_qwen_q8_weight_tile_plan_make(size_t blocks,size_t budget,
    lie_qwen_q8_weight_tile_plan *out) {
    if (!out || !blocks || blocks>UINT32_MAX || blocks>SIZE_MAX/34 ||
        blocks>SIZE_MAX-7) return false;
    const size_t tiles=(blocks+7)/8;
    if (tiles>SIZE_MAX/272 || tiles*272>budget) return false;
    const lie_qwen_q8_weight_tile_plan p={1,(uint32_t)blocks,(uint32_t)tiles,
        (uint32_t)(((uint64_t)blocks+255)/256),blocks*34,tiles*272};
    *out=p;
    return true;
}
bool lie_qwen_q8_weight_tile_plan_valid(const lie_qwen_q8_weight_tile_plan *p) {
    lie_qwen_q8_weight_tile_plan expected;
    return p && lie_qwen_q8_weight_tile_plan_make(p->blocks,SIZE_MAX,&expected) &&
        p->abi_version==expected.abi_version && p->tiles==expected.tiles &&
        p->pack_grid==expected.pack_grid && p->source_bytes==expected.source_bytes &&
        p->mirror_bytes==expected.mirror_bytes;
}
static bool span(const void *p,size_t bytes,unsigned alignment) {
    return p && bytes && (uintptr_t)p%alignment==0 &&
        bytes<=UINTPTR_MAX-(uintptr_t)p;
}
static bool disjoint(const void *a,size_t an,const void *b,size_t bn) {
    return (uintptr_t)a+an<=(uintptr_t)b || (uintptr_t)b+bn<=(uintptr_t)a;
}
bool lie_qwen_q8_weight_tile_pack_bind(const lie_qwen_q8_weight_tile_pack_binding *b,
    const lie_qwen_q8_weight_tile_plan *p) {
    return b && lie_qwen_q8_weight_tile_plan_valid(p) &&
        b->source_bytes>=p->source_bytes && b->mirror_bytes>=p->mirror_bytes &&
        span(b->source,b->source_bytes,2) && span(b->mirror,b->mirror_bytes,16) &&
        disjoint(b->source,b->source_bytes,b->mirror,b->mirror_bytes);
}
bool lie_qwen_q8_weight_tile_bind(const lie_qwen_q8_weight_tile_binding *b,
    const lie_qwen_dense_request *r,bool ordinary,
    const lie_qwen_q8_weight_tile_plan *p,lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan v;
    if (!b || !out || !lie_qwen_vector_k_cooperative_eligible(r,ordinary) ||
        !lie_qwen_vector_k_cooperative_plan_make(r,&v) ||
        !lie_qwen_q8_weight_tile_plan_valid(p) || p->blocks!=(size_t)r->m*80 ||
        b->mirror_bytes<p->mirror_bytes || b->input_bytes<80*36 ||
        b->output_bytes<(size_t)r->m*4 || !span(b->mirror,b->mirror_bytes,16) ||
        !span(b->input,b->input_bytes,4) || !span(b->output,b->output_bytes,4) ||
        !disjoint(b->mirror,b->mirror_bytes,b->input,b->input_bytes) ||
        !disjoint(b->mirror,b->mirror_bytes,b->output,b->output_bytes) ||
        !disjoint(b->input,b->input_bytes,b->output,b->output_bytes)) return false;
    *out=v;
    return true;
}
