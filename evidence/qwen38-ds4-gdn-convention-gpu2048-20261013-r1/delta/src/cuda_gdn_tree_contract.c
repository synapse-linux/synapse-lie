/* SPDX-License-Identifier: MIT */
#include "lie/cuda_gdn_tree.h"
#include "cuda_gdn_factory_internal.h"
#include <limits.h>
#include <stdio.h>

static lie_status bad(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}
static int mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (b && a > UINT64_MAX / b) return 0;
    *out = a * b; return 1;
}
static int loan(lie_cuda_span p, uint64_t bytes, unsigned alignment) {
    if (!bytes) return !p.data && !p.bytes;
    uintptr_t at = (uintptr_t)p.data;
    return at && !(at % alignment) && bytes <= p.bytes && bytes <= SIZE_MAX && bytes <= UINTPTR_MAX - at;
}
static int overlap(lie_cuda_span a, uint64_t n, lie_cuda_span b, uint64_t m) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return n && m && x < y + m && y < x + n;
}
static int exact(lie_cuda_span a, lie_cuda_span b) { return a.data == b.data; }
static int heads(uint32_t hk, uint32_t hv, uint32_t dv, uint32_t keys, uint32_t nodes,
                 uint64_t *state, uint64_t *key, uint64_t *value, uint64_t *gate) {
    uint64_t n;
    if (!hk || !hv || hv % hk || !dv || dv > INT32_MAX - 32u || hv > INT32_MAX ||
        hk > INT32_MAX || keys > LIE_GDN_TREE_F32 || nodes > INT32_MAX / hv) return 0;
    if (!mul(hv, dv, &n) || !mul(n, 128u * 4u, state) ||
        !mul((uint64_t)nodes * hk, 128u * (keys ? 4u : 2u), key) ||
        !mul((uint64_t)nodes * hv, (uint64_t)dv * 2u, value) ||
        !mul((uint64_t)nodes * hv, 4u, gate)) return 0;
    return 1;
}
static int launch_ok(lie_cuda_gdn_tree_launch p, uint32_t x, uint32_t y, uint32_t z, uint32_t shared) {
    return p.abi_version == LIE_CUDA_GDN_TREE_ABI && p.struct_bytes == sizeof(p) && p.device >= 0 &&
           p.grid_x && p.grid_y && p.grid_z && x <= p.grid_x && y <= p.grid_y &&
           z <= p.grid_z && shared <= p.shared_bytes;
}
static int strided(uint32_t streams, uint32_t width, uint32_t stride, uint64_t *bytes) {
    if (stride > INT32_MAX || width > INT32_MAX) return 0;
    if (!width) { *bytes = 0; return !stride; }
    uint64_t last = (uint64_t)(streams - 1u) * stride;
    /* Upstream forms stream*stride in signed int before pointer addition. */
    if (last > INT32_MAX) return 0;
    return mul(last + width, 4u, bytes);
}
lie_status lie_cuda_gdn_tree_layout(const lie_cuda_gdn_tree_args *a, lie_cuda_gdn_tree_sizes *out, lie_error *e) {
    lie_cuda_gdn_tree_sizes s = {0}; uint64_t ps, pk, pv, pg;
    if (!a || !out || a->abi_version != LIE_CUDA_GDN_TREE_ABI || a->struct_bytes != sizeof(*a) || a->convention > LIE_GDN_GGUF_TILED ||
        !a->streams || a->streams > 65535u || !a->max_rows || a->max_rows > INT32_MAX || a->slots > 32u ||
        a->table_mode > 1u || a->save_final > 1u || (!a->table_mode && (a->streams != 1u || a->max_rows < a->nodes)) ||
        (a->slots && (a->max_rows > 1024u || a->save_final || a->nodes > INT32_MAX / 3u)) ||
        a->nodes > (uint64_t)a->streams * a->max_rows ||
        !heads(a->hk, a->hv, a->dv, a->key_type, a->nodes, &s.state_bytes,
               &s.bytes[LIE_GDN_TREE_Q], &s.bytes[LIE_GDN_TREE_V], &s.bytes[LIE_GDN_TREE_G]))
        return bad(e, "Invalid original GDN tree geometry or ABI");
    s.bytes[LIE_GDN_TREE_K] = s.bytes[LIE_GDN_TREE_Q];
    s.bytes[LIE_GDN_TREE_BETA] = s.bytes[LIE_GDN_TREE_G];
    s.bytes[LIE_GDN_TREE_Y] = s.bytes[LIE_GDN_TREE_V];
    s.bytes[LIE_GDN_TREE_PLAN] = (uint64_t)a->nodes * 12u;
    if (a->table_mode) {
        s.bytes[LIE_GDN_TREE_TABLE] = (uint64_t)a->streams * 8u;
        s.bytes[LIE_GDN_TREE_STARTS] = ((uint64_t)a->streams + 1u) * 4u;
        if (a->save_final) s.bytes[LIE_GDN_TREE_FINAL_TABLE] = s.bytes[LIE_GDN_TREE_TABLE];
    } else {
        s.bytes[LIE_GDN_TREE_STATE] = s.state_bytes;
        if (a->save_final) s.bytes[LIE_GDN_TREE_FINAL_STATE] = s.state_bytes;
    }
    if (a->pending_nodes) {
        if (!a->pending_width ||
            !heads(a->hk, a->hv, a->dv, a->key_type, a->pending_nodes, &ps, &pk, &pv, &pg) ||
            !strided(a->streams, a->pending_width, a->pending_row_stride, &s.bytes[LIE_GDN_TREE_PENDING_ROWS]) ||
            !strided(a->streams, 1u, a->pending_count_stride, &s.bytes[LIE_GDN_TREE_PENDING_COUNTS]))
            return bad(e, "Invalid original GDN pending geometry");
        s.bytes[LIE_GDN_TREE_PENDING_K] = pk; s.bytes[LIE_GDN_TREE_PENDING_V] = pv;
        s.bytes[LIE_GDN_TREE_PENDING_G] = s.bytes[LIE_GDN_TREE_PENDING_BETA] = pg;
    } else if (a->pending_width || a->pending_row_stride || a->pending_count_stride)
        return bad(e, "Absent original GDN pending metadata must be zero");
    if (!a->slots) { s.value_rows = 8; s.warps = 4; }
    else if (a->slots <= 2) { s.slot_capacity = 2; s.value_rows = 4; s.warps = 4; }
    else {
        s.value_rows = 2;
        if (a->slots <= 4) { s.slot_capacity = 4; s.warps = 4; }
        else if (a->slots <= 8) { s.slot_capacity = 8; s.warps = 4; }
        else if (a->slots <= 16) { s.slot_capacity = 16; s.warps = 2; }
        else { s.slot_capacity = 32; s.warps = 1; }
    }
    s.threads = 32u * s.warps;
    s.grid_x = (a->dv + s.value_rows * s.warps - 1u) / (s.value_rows * s.warps);
    s.grid_y = a->hv; s.grid_z = a->streams;
    s.shared_bytes = 16u * s.warps * s.slot_capacity * s.value_rows * 32u + (a->slots ? 12u * a->max_rows : 0u);
    *out = s; return LIE_OK;
}
static unsigned tree_alignment(unsigned i, unsigned keys) {
    if (i == LIE_GDN_TREE_Q || i == LIE_GDN_TREE_K || i == LIE_GDN_TREE_PENDING_K) return keys ? 16u : 8u;
    if (i == LIE_GDN_TREE_STATE || i == LIE_GDN_TREE_FINAL_STATE) return 16u;
    if (i == LIE_GDN_TREE_TABLE || i == LIE_GDN_TREE_FINAL_TABLE) return 8u;
    if (i == LIE_GDN_TREE_V || i == LIE_GDN_TREE_Y || i == LIE_GDN_TREE_PENDING_V) return 2u;
    return 4u;
}
static lie_cuda_span tree_state(const lie_cuda_gdn_tree_args *a, unsigned i) {
    return a->table_mode ? ((const lie_cuda_span *)a->state_loans.data)[i] : a->buffers[LIE_GDN_TREE_STATE];
}
static lie_cuda_span tree_final(const lie_cuda_gdn_tree_args *a, unsigned i) {
    return a->table_mode ? ((const lie_cuda_span *)a->final_loans.data)[i] : a->buffers[LIE_GDN_TREE_FINAL_STATE];
}
static int state_mutable(const lie_cuda_gdn_tree_args *a, unsigned i) {
    return a->pending_nodes || (a->save_final && exact(tree_state(a, i), tree_final(a, i)));
}
static int state_buffer(unsigned i) { return i == LIE_GDN_TREE_STATE || i == LIE_GDN_TREE_FINAL_STATE; }
lie_status lie_cuda_gdn_tree_validate_mode(const lie_cuda_gdn_tree_args *a, lie_cuda_gdn_tree_sizes *out,unsigned before_y,lie_error *e) {
    lie_cuda_gdn_tree_sizes s;
    if (!out) return bad(e, "Missing original GDN tree layout output");
    lie_status status = lie_cuda_gdn_tree_layout(a, &s, e); if (status != LIE_OK) return status;
    if(before_y && (a->buffers[LIE_GDN_TREE_Y].data || a->buffers[LIE_GDN_TREE_Y].bytes))
        return bad(e,"Pre-factory GDN tree requires an absent Y loan");
    if (!a->stream || !launch_ok(a->launch, s.grid_x, s.grid_y, s.grid_z, s.shared_bytes))
        return bad(e, "Invalid original GDN prepared tree launch");
    uint64_t metadata = a->table_mode ? (uint64_t)a->streams * sizeof(lie_cuda_span) : 0;
    if (!loan(a->state_loans, metadata, _Alignof(lie_cuda_span)) ||
        !loan(a->final_loans, a->save_final ? metadata : 0, _Alignof(lie_cuda_span)))
        return bad(e, "Invalid original GDN host state loans");
    for (unsigned i = 0; i < a->streams; ++i) {
        if (!loan(tree_state(a, i), s.state_bytes, 16u))
            return bad(e, "Invalid original GDN pointed state");
        if (a->save_final && !loan(tree_final(a, i), s.state_bytes, 16u))
            return bad(e, "Invalid original GDN final state");
    }
    for (unsigned i = 0; i < LIE_GDN_TREE_BUFFER_COUNT; ++i) {
        if(before_y && i==LIE_GDN_TREE_Y)continue;
        if (!loan(a->buffers[i], s.bytes[i], tree_alignment(i, a->key_type)))
            return bad(e, "Invalid original GDN tree operand loan");
        if (state_buffer(i)) continue;
        if (i == LIE_GDN_TREE_Y && (overlap(a->buffers[i], s.bytes[i], a->state_loans, metadata) ||
            overlap(a->buffers[i], s.bytes[i], a->final_loans, a->save_final ? metadata : 0)))
            return bad(e, "Original GDN output overlaps host metadata");
        for (unsigned j = 0; j < i; ++j)
            if (!(before_y && j==LIE_GDN_TREE_Y) && !state_buffer(j) && (i == LIE_GDN_TREE_Y || j == LIE_GDN_TREE_Y) &&
                overlap(a->buffers[i], s.bytes[i], a->buffers[j], s.bytes[j]))
                return bad(e, "Original GDN tree output overlaps an input");
    }
    for (unsigned i = 0; i < a->streams; ++i) {
        lie_cuda_span state = tree_state(a, i);
        if (!loan(state, s.state_bytes, 16u)) return bad(e, "Invalid original GDN pointed state");
        int mutable = state_mutable(a, i);
        if (mutable && (overlap(state, s.state_bytes, a->state_loans, metadata) ||
                       overlap(state, s.state_bytes, a->final_loans, a->save_final ? metadata : 0)))
            return bad(e, "Original GDN mutable state overlaps host metadata");
        for (unsigned j = 0; j < LIE_GDN_TREE_BUFFER_COUNT; ++j)
            if (!(before_y && j==LIE_GDN_TREE_Y) && !state_buffer(j) && (mutable || j == LIE_GDN_TREE_Y) &&
                overlap(state, s.state_bytes, a->buffers[j], s.bytes[j]))
                return bad(e, "Original GDN state overlaps another mutable operand");
        for (unsigned j = 0; j < i; ++j)
            if ((mutable || state_mutable(a, j)) && overlap(state, s.state_bytes, tree_state(a, j), s.state_bytes))
                return bad(e, "Original GDN mutable states overlap");
        if (!a->save_final) continue;
        lie_cuda_span final = tree_final(a, i);
        if (!loan(final, s.state_bytes, 16u)) return bad(e, "Invalid original GDN final state");
        if (overlap(final, s.state_bytes, a->state_loans, metadata) ||
            overlap(final, s.state_bytes, a->final_loans, metadata))
            return bad(e, "Original GDN final state overlaps host metadata");
        for (unsigned j = 0; j < LIE_GDN_TREE_BUFFER_COUNT; ++j)
            if (!(before_y && j==LIE_GDN_TREE_Y) && !state_buffer(j) && overlap(final, s.state_bytes, a->buffers[j], s.bytes[j]))
                return bad(e, "Original GDN final state overlaps another operand");
        for (unsigned j = 0; j < a->streams; ++j)
            if (overlap(final, s.state_bytes, tree_state(a, j), s.state_bytes) &&
                !(i == j && exact(final, tree_state(a, j))))
                return bad(e, "Original GDN final state partially or cross-stream aliases input");
        for (unsigned j = 0; j < i; ++j)
            if (overlap(final, s.state_bytes, tree_final(a, j), s.state_bytes))
                return bad(e, "Original GDN final states overlap");
    }
    *out = s; return LIE_OK;
}
lie_status lie_cuda_gdn_tree_validate(const lie_cuda_gdn_tree_args *a,lie_cuda_gdn_tree_sizes *out,lie_error *e) {
    return lie_cuda_gdn_tree_validate_mode(a,out,0,e);
}
lie_status lie_cuda_gdn_replay_layout(const lie_cuda_gdn_replay_args *a, lie_cuda_gdn_replay_sizes *out, lie_error *e) {
    lie_cuda_gdn_replay_sizes s = {0};
    if (!a || !out || a->abi_version != LIE_CUDA_GDN_TREE_ABI || a->struct_bytes != sizeof(*a) || a->convention > LIE_GDN_GGUF_TILED ||
        !a->layers || !a->streams || (uint64_t)a->layers * a->streams > 65535u || a->in_place > 1u ||
        !strided(a->streams, a->width, a->row_stride, &s.bytes[LIE_GDN_REPLAY_ROWS]) ||
        !strided(a->streams, 1u, a->count_stride, &s.bytes[LIE_GDN_REPLAY_COUNTS]) ||
        !heads(a->hk, a->hv, a->dv, a->key_type, a->saved_nodes, &s.state_bytes, &s.k_bytes, &s.v_bytes, &s.gate_bytes))
        return bad(e, "Invalid original GDN replay geometry or ABI");
    s.bytes[LIE_GDN_REPLAY_TABLE] = ((uint64_t)4u * a->layers + (uint64_t)a->layers * a->streams) * 8u;
    if (!a->in_place && !mul((uint64_t)a->layers * a->streams, s.state_bytes, &s.bytes[LIE_GDN_REPLAY_OUT]))
        return bad(e, "Original GDN replay output geometry overflow");
    s.threads = 128u; s.grid_x = (a->dv + 31u) / 32u; s.grid_y = a->hv; s.grid_z = a->layers * a->streams;
    *out = s; return LIE_OK;
}
lie_status lie_cuda_gdn_replay_validate(const lie_cuda_gdn_replay_args *a, lie_cuda_gdn_replay_sizes *out, lie_error *e) {
    lie_cuda_gdn_replay_sizes s;
    if (!out) return bad(e, "Missing original GDN replay layout output");
    lie_status status = lie_cuda_gdn_replay_layout(a, &s, e); if (status != LIE_OK) return status;
    uint64_t lm = (uint64_t)a->layers * sizeof(lie_cuda_gdn_replay_layer);
    uint64_t sm = (uint64_t)a->streams * a->layers * sizeof(lie_cuda_span);
    if (!a->stream || !launch_ok(a->launch, s.grid_x, s.grid_y, s.grid_z, 0) ||
        !loan(a->layer_loans, lm, _Alignof(lie_cuda_gdn_replay_layer)) || !loan(a->state_loans, sm, _Alignof(lie_cuda_span)))
        return bad(e, "Invalid original GDN replay launch or host metadata");
    for (unsigned i = 0; i < LIE_GDN_REPLAY_BUFFER_COUNT; ++i) {
        unsigned alignment = i == LIE_GDN_REPLAY_TABLE ? 8u : i == LIE_GDN_REPLAY_OUT ? 16u : 4u;
        if (!loan(a->buffers[i], s.bytes[i], alignment)) return bad(e, "Invalid original GDN replay operand loan");
        if (i == LIE_GDN_REPLAY_OUT) {
            if (overlap(a->buffers[i], s.bytes[i], a->layer_loans, lm) || overlap(a->buffers[i], s.bytes[i], a->state_loans, sm))
                return bad(e, "Original GDN replay output overlaps host metadata");
            for (unsigned j = 0; j < i; ++j)
                if (overlap(a->buffers[i], s.bytes[i], a->buffers[j], s.bytes[j]))
                    return bad(e, "Original GDN replay output overlaps input");
        }
    }
    const lie_cuda_gdn_replay_layer *layers = a->layer_loans.data;
    const lie_cuda_span *states = a->state_loans.data;
    for (unsigned i = 0; i < a->layers; ++i) {
        lie_cuda_span inputs[] = {layers[i].k, layers[i].v, layers[i].g, layers[i].beta};
        uint64_t bytes[] = {s.k_bytes, s.v_bytes, s.gate_bytes, s.gate_bytes};
        unsigned alignment[] = {a->key_type ? 16u : 8u, 2u, 4u, 4u};
        for (unsigned j = 0; j < 4; ++j) {
            if (!loan(inputs[j], bytes[j], alignment[j])) return bad(e, "Invalid original GDN replay layer loan");
            if (overlap(inputs[j], bytes[j], a->buffers[LIE_GDN_REPLAY_OUT], s.bytes[LIE_GDN_REPLAY_OUT]))
                return bad(e, "Original GDN replay output overlaps saved inputs");
        }
    }
    for (unsigned i = 0; i < a->layers * a->streams; ++i) {
        if (!loan(states[i], s.state_bytes, 16u)) return bad(e, "Invalid original GDN replay state loan");
        for (unsigned j = 0; j < LIE_GDN_REPLAY_BUFFER_COUNT; ++j)
            if ((a->in_place || j == LIE_GDN_REPLAY_OUT) && overlap(states[i], s.state_bytes, a->buffers[j], s.bytes[j]))
                return bad(e, "Original GDN replay mutable operands overlap");
        if (!a->in_place) continue;
        if (overlap(states[i], s.state_bytes, a->layer_loans, lm) || overlap(states[i], s.state_bytes, a->state_loans, sm))
            return bad(e, "Original GDN replay state overlaps host metadata");
        for (unsigned j = 0; j < i; ++j)
            if (overlap(states[i], s.state_bytes, states[j], s.state_bytes))
                return bad(e, "Original GDN replay mutable states overlap");
        for (unsigned j = 0; j < a->layers; ++j)
            if (overlap(states[i], s.state_bytes, layers[j].k, s.k_bytes) ||
                overlap(states[i], s.state_bytes, layers[j].v, s.v_bytes) ||
                overlap(states[i], s.state_bytes, layers[j].g, s.gate_bytes) ||
                overlap(states[i], s.state_bytes, layers[j].beta, s.gate_bytes))
                return bad(e, "Original GDN replay state overlaps saved inputs");
    }
    *out = s; return LIE_OK;
}
static int disjoint_guard(lie_cuda_span guard, lie_cuda_span p, uint64_t bytes) {
    return !overlap(guard, 4u, p, bytes);
}
lie_status lie_cuda_gdn_tree_guard_validate_mode(const lie_cuda_gdn_tree_args *a, lie_cuda_span guard,unsigned before_y,lie_error *e) {
    lie_cuda_gdn_tree_sizes s; lie_status status = lie_cuda_gdn_tree_validate_mode(a, &s,before_y,e);
    if (status != LIE_OK) return status;
    if (guard.bytes != 4u || !loan(guard, 4u, 4u) ||
        !disjoint_guard(guard, a->state_loans, a->table_mode ? (uint64_t)a->streams * sizeof(lie_cuda_span) : 0) ||
        !disjoint_guard(guard, a->final_loans, a->table_mode && a->save_final ? (uint64_t)a->streams * sizeof(lie_cuda_span) : 0))
        return bad(e, "Invalid original GDN tree immutable guard");
    for (unsigned i = 0; i < LIE_GDN_TREE_BUFFER_COUNT; ++i)
        if (!(before_y && i==LIE_GDN_TREE_Y) && !disjoint_guard(guard, a->buffers[i], s.bytes[i])) return bad(e, "Original GDN tree guard overlaps operands");
    for (unsigned i = 0; i < a->streams; ++i)
        if (!disjoint_guard(guard, tree_state(a, i), s.state_bytes) ||
            (a->save_final && !disjoint_guard(guard, tree_final(a, i), s.state_bytes)))
            return bad(e, "Original GDN tree guard overlaps pointed states");
    return LIE_OK;
}
lie_status lie_cuda_gdn_tree_guard_validate(const lie_cuda_gdn_tree_args *a,lie_cuda_span guard,lie_error *e) {
    return lie_cuda_gdn_tree_guard_validate_mode(a,guard,0,e);
}
lie_status lie_cuda_gdn_replay_guard_validate(const lie_cuda_gdn_replay_args *a, lie_cuda_span guard, lie_error *e) {
    lie_cuda_gdn_replay_sizes s; lie_status status = lie_cuda_gdn_replay_validate(a, &s, e);
    if (status != LIE_OK) return status;
    if (guard.bytes != 4u || !loan(guard, 4u, 4u) ||
        !disjoint_guard(guard, a->layer_loans, (uint64_t)a->layers * sizeof(lie_cuda_gdn_replay_layer)) ||
        !disjoint_guard(guard, a->state_loans, (uint64_t)a->layers * a->streams * sizeof(lie_cuda_span)))
        return bad(e, "Invalid original GDN replay immutable guard");
    for (unsigned i = 0; i < LIE_GDN_REPLAY_BUFFER_COUNT; ++i)
        if (!disjoint_guard(guard, a->buffers[i], s.bytes[i])) return bad(e, "Original GDN replay guard overlaps operands");
    const lie_cuda_span *states = a->state_loans.data;
    const lie_cuda_gdn_replay_layer *layers = a->layer_loans.data;
    for (unsigned i = 0; i < a->layers * a->streams; ++i)
        if (!disjoint_guard(guard, states[i], s.state_bytes)) return bad(e, "Original GDN replay guard overlaps state");
    for (unsigned i = 0; i < a->layers; ++i)
        if (!disjoint_guard(guard, layers[i].k, s.k_bytes) || !disjoint_guard(guard, layers[i].v, s.v_bytes) ||
            !disjoint_guard(guard, layers[i].g, s.gate_bytes) || !disjoint_guard(guard, layers[i].beta, s.gate_bytes))
            return bad(e, "Original GDN replay guard overlaps saved inputs");
    return LIE_OK;
}
