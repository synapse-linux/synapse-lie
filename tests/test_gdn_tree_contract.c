/* SPDX-License-Identifier: MIT */
/* CPU metadata/loan fixtures only. No GPU operands or model math are read. */
#include "lie/cuda_gdn_tree.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { void *items[128]; unsigned count; } arena;
static unsigned refusals;
static lie_cuda_span take(arena *owner, uint64_t bytes) {
    if (!bytes) return (lie_cuda_span){0};
    assert(owner->count < 128 && bytes < SIZE_MAX - 80);
    void *p = aligned_alloc(16, ((size_t)bytes + 79u) & ~(size_t)15u);
    assert(p);
    owner->items[owner->count++] = p;
    memset(p, 0, (size_t)bytes);
    return (lie_cuda_span){p, bytes};
}
static void release(arena *owner) {
    while (owner->count) free(owner->items[--owner->count]);
}
static lie_cuda_gdn_tree_launch prepared(void) {
    return (lie_cuda_gdn_tree_launch){LIE_CUDA_GDN_TREE_ABI, sizeof(lie_cuda_gdn_tree_launch),
                                    0, INT32_MAX, 65535, 65535, 49152};
}
static lie_cuda_gdn_tree_args tree(arena *owner, unsigned slots, unsigned table,
                                   unsigned pending, unsigned final, unsigned keys) {
    lie_cuda_gdn_tree_args a = {0};
    a.abi_version = LIE_CUDA_GDN_TREE_ABI; a.struct_bytes = sizeof(a);
    a.nodes = 7; a.streams = table ? 3 : 1; a.max_rows = table ? 5 : 7;
    a.slots = slots; a.hk = 2; a.hv = 4; a.dv = 35; a.key_type = keys;
    a.table_mode = table; a.save_final = final;
    if (pending) {
        a.pending_nodes = 9; a.pending_width = 4; a.pending_row_stride = 7; a.pending_count_stride = 3;
    }
    a.launch = prepared(); a.stream = owner; /* Opaque CPU fixture, never submitted. */
    lie_cuda_gdn_tree_sizes s;
    assert(lie_cuda_gdn_tree_layout(&a, &s, NULL) == LIE_OK);
    for (unsigned i = 0; i < LIE_GDN_TREE_BUFFER_COUNT; ++i) a.buffers[i] = take(owner, s.bytes[i]);
    if (table) {
        a.state_loans = take(owner, a.streams * sizeof(lie_cuda_span));
        lie_cuda_span *states = a.state_loans.data;
        for (unsigned i = 0; i < a.streams; ++i) states[i] = take(owner, s.state_bytes);
        if (final) {
            a.final_loans = take(owner, a.streams * sizeof(lie_cuda_span));
            lie_cuda_span *finals = a.final_loans.data;
            for (unsigned i = 0; i < a.streams; ++i) finals[i] = take(owner, s.state_bytes);
        }
    }
    assert(lie_cuda_gdn_tree_validate(&a, &s, NULL) == LIE_OK);
    return a;
}
static lie_cuda_gdn_replay_args replay(arena *owner, unsigned in_place, unsigned keys, unsigned empty) {
    lie_cuda_gdn_replay_args a = {0};
    a.abi_version = LIE_CUDA_GDN_TREE_ABI; a.struct_bytes = sizeof(a);
    a.layers = 3; a.streams = 2; a.hk = 2; a.hv = 4; a.dv = 35; a.key_type = keys;
    a.saved_nodes = empty ? 0 : 9; a.width = empty ? 0 : 4;
    a.row_stride = empty ? 0 : 7; a.count_stride = 3; a.in_place = in_place;
    a.launch = prepared(); a.stream = owner;
    lie_cuda_gdn_replay_sizes s;
    assert(lie_cuda_gdn_replay_layout(&a, &s, NULL) == LIE_OK);
    for (unsigned i = 0; i < LIE_GDN_REPLAY_BUFFER_COUNT; ++i) a.buffers[i] = take(owner, s.bytes[i]);
    a.layer_loans = take(owner, a.layers * sizeof(lie_cuda_gdn_replay_layer));
    a.state_loans = take(owner, a.layers * a.streams * sizeof(lie_cuda_span));
    lie_cuda_gdn_replay_layer *layers = a.layer_loans.data;
    lie_cuda_span *states = a.state_loans.data;
    for (unsigned i = 0; i < a.layers; ++i) {
        layers[i].k = take(owner, s.k_bytes); layers[i].v = take(owner, s.v_bytes);
        layers[i].g = take(owner, s.gate_bytes); layers[i].beta = take(owner, s.gate_bytes);
    }
    for (unsigned i = 0; i < a.layers * a.streams; ++i) states[i] = take(owner, s.state_bytes);
    assert(lie_cuda_gdn_replay_validate(&a, &s, NULL) == LIE_OK);
    return a;
}
static void refuse_tree(const lie_cuda_gdn_tree_args *a) {
    lie_cuda_gdn_tree_sizes s, before; lie_error e = {0};
    memset(&s, 0xa5, sizeof(s)); memcpy(&before, &s, sizeof(s));
    assert(lie_cuda_gdn_tree_validate(a, &s, &e) == LIE_INVALID);
    assert(!memcmp(&s, &before, sizeof(s)) && e.message[0]); ++refusals;
}
static void refuse_replay(const lie_cuda_gdn_replay_args *a) {
    lie_cuda_gdn_replay_sizes s, before; lie_error e = {0};
    memset(&s, 0xa5, sizeof(s)); memcpy(&before, &s, sizeof(s));
    assert(lie_cuda_gdn_replay_validate(a, &s, &e) == LIE_INVALID);
    assert(!memcmp(&s, &before, sizeof(s)) && e.message[0]); ++refusals;
}
static void geometries(void) {
    const unsigned rs[] = {8, 4, 2, 2, 2, 2}, ws[] = {4, 4, 4, 4, 2, 1}, ss[] = {0, 2, 4, 8, 16, 32};
    const unsigned dvs[] = {1, 7, 8, 31, 32, 33, 35, 128, 513};
    for (unsigned slot = 0; slot <= 32; ++slot) for (unsigned d = 0; d < 9; ++d) {
        unsigned bucket = slot == 0 ? 0 : slot <= 2 ? 1 : slot <= 4 ? 2 : slot <= 8 ? 3 : slot <= 16 ? 4 : 5;
        lie_cuda_gdn_tree_args a = {0}; lie_cuda_gdn_tree_sizes s;
        a.abi_version = LIE_CUDA_GDN_TREE_ABI; a.struct_bytes = sizeof(a);
        a.nodes = 2048; a.streams = 3; a.max_rows = 1024; a.table_mode = 1;
        a.hk = 2; a.hv = 4; a.dv = dvs[d]; a.slots = slot;
        assert(lie_cuda_gdn_tree_layout(&a, &s, NULL) == LIE_OK);
        assert(s.value_rows == rs[bucket] && s.warps == ws[bucket] && s.slot_capacity == ss[bucket]);
        assert(s.grid_x == (a.dv + rs[bucket] * ws[bucket] - 1) / (rs[bucket] * ws[bucket]));
        assert(s.grid_y == 4 && s.grid_z == 3 && s.threads == 32 * ws[bucket]);
        assert(s.shared_bytes == 16 * ws[bucket] * ss[bucket] * rs[bucket] * 32 + (slot ? 12288 : 0));
        assert(s.state_bytes == (uint64_t)4 * a.dv * 128 * 4);
        assert(s.bytes[LIE_GDN_TREE_PLAN] == 2048u * 12u);
    }
    arena owner = {0};
    lie_cuda_gdn_tree_args a = tree(&owner, 0, 1, 1, 1, 1);
    lie_cuda_gdn_tree_sizes s;
    assert(lie_cuda_gdn_tree_validate(&a, &s, NULL) == LIE_OK);
    assert(s.bytes[LIE_GDN_TREE_Q] == 7u * 2u * 128u * 4u);
    assert(s.bytes[LIE_GDN_TREE_PENDING_ROWS] == (2u * 7u + 4u) * 4u);
    assert(s.bytes[LIE_GDN_TREE_PENDING_COUNTS] == (2u * 3u + 1u) * 4u);
    a.nodes = 0;
    a.max_rows = 1;
    for (unsigned i = LIE_GDN_TREE_Q; i <= LIE_GDN_TREE_BETA; ++i) a.buffers[i] = (lie_cuda_span){0};
    a.buffers[LIE_GDN_TREE_PLAN] = a.buffers[LIE_GDN_TREE_Y] = (lie_cuda_span){0};
    assert(lie_cuda_gdn_tree_validate(&a, &s, NULL) == LIE_OK); /* Empty current window still folds pending. */
    release(&owner);
}
static void tree_refusals(void) {
    arena owner = {0}; lie_cuda_gdn_tree_args a = tree(&owner, 0, 1, 1, 1, 0), x;
    refuse_tree(NULL);
#define T(F, V) do { x = a; x.F = (V); refuse_tree(&x); } while (0)
    T(abi_version, 0); T(struct_bytes, sizeof(a) - 1); T(nodes, INT32_MAX);
    T(streams, 0); T(streams, 65536); T(max_rows, 0); T(slots, 33); T(slots, 1);
    T(hk, 0); T(hk, 3); T(hv, 0); T(dv, 0); T(dv, INT32_MAX); T(key_type, 2);
    T(table_mode, 2); T(save_final, 2); T(stream, NULL);
    T(pending_width, 0); T(pending_row_stride, UINT32_MAX); T(pending_row_stride, INT32_MAX);
    T(pending_count_stride, INT32_MAX); T(pending_nodes, INT32_MAX);
    T(launch.abi_version, 0); T(launch.struct_bytes, 0); T(launch.device, -1);
    T(launch.grid_x, 1); T(launch.grid_y, 3); T(launch.grid_z, 2);
    T(state_loans.bytes, a.state_loans.bytes - 1); T(final_loans.bytes, a.final_loans.bytes - 1);
#undef T
    lie_cuda_gdn_tree_sizes s; assert(lie_cuda_gdn_tree_layout(&a, &s, NULL) == LIE_OK);
    for (unsigned i = 0; i < LIE_GDN_TREE_BUFFER_COUNT; ++i) {
        x = a;
        if (s.bytes[i]) {
            x.buffers[i].bytes = s.bytes[i] - 1; refuse_tree(&x);
            x = a; x.buffers[i].data = (char *)a.buffers[i].data + 1; refuse_tree(&x);
            x = a; x.buffers[i].data = NULL; refuse_tree(&x);
        } else {
            x.buffers[i] = take(&owner, 16); refuse_tree(&x);
        }
    }
    x = a; x.buffers[LIE_GDN_TREE_Q].data = (void *)(UINTPTR_MAX - 7u); refuse_tree(&x);
    x = a; x.state_loans.data = (void *)(UINTPTR_MAX - 7u); refuse_tree(&x);
    lie_cuda_span *states = a.state_loans.data, *finals = a.final_loans.data;
    lie_cuda_span old = states[0]; states[0].data = (void *)(UINTPTR_MAX - 15u); refuse_tree(&a); states[0] = old;
    old = finals[2]; finals[2].bytes--; refuse_tree(&a); finals[2] = old;
    x = a; x.buffers[LIE_GDN_TREE_Y] = a.buffers[LIE_GDN_TREE_Q]; refuse_tree(&x);
    x = a; x.buffers[LIE_GDN_TREE_Y] = states[0]; refuse_tree(&x);
    old = states[1]; states[1] = states[0]; refuse_tree(&a); states[1] = old;
    old = finals[0]; finals[0] = states[1]; refuse_tree(&a); finals[0] = old;
    old = finals[0]; finals[0] = states[0]; finals[0].data = (char *)finals[0].data + 16; refuse_tree(&a); finals[0] = old;
    old = finals[1]; finals[1] = finals[0]; refuse_tree(&a); finals[1] = old;
    old = states[0]; states[0].data = a.state_loans.data; refuse_tree(&a); states[0] = old;
    for (unsigned i = 0; i < a.streams; ++i) finals[i] = states[i];
    assert(lie_cuda_gdn_tree_validate(&a, &s, NULL) == LIE_OK); /* Exact own final alias. */
    x = a; x.pending_row_stride = 0; x.pending_count_stride = 0;
    assert(lie_cuda_gdn_tree_validate(&x, &s, NULL) == LIE_OK); /* Immutable broadcast rows/counts. */
    assert(lie_cuda_gdn_tree_layout(&a, &s, NULL) == LIE_OK);
    lie_cuda_span guard = take(&owner, 4);
    assert(lie_cuda_gdn_tree_guard_validate(&a, guard, NULL) == LIE_OK);
    for (unsigned i = 0; i < LIE_GDN_TREE_BUFFER_COUNT; ++i) if (s.bytes[i]) {
        lie_cuda_span alias = {a.buffers[i].data, 4};
        assert(lie_cuda_gdn_tree_guard_validate(&a, alias, NULL) == LIE_INVALID); ++refusals;
    }
    assert(lie_cuda_gdn_tree_guard_validate(&a, (lie_cuda_span){states[2].data, 4}, NULL) == LIE_INVALID);
    assert(lie_cuda_gdn_tree_guard_validate(&a, (lie_cuda_span){a.state_loans.data, 4}, NULL) == LIE_INVALID);
    assert(lie_cuda_gdn_tree_guard_validate(&a, (lie_cuda_span){guard.data, 3}, NULL) == LIE_INVALID);
    release(&owner);
    a = tree(&owner, 32, 1, 0, 0, 1); x = a; x.max_rows = 1025; refuse_tree(&x);
    x = a; x.launch.shared_bytes = 1; refuse_tree(&x);
    x = a; x.pending_width = 1; refuse_tree(&x);
    states = a.state_loans.data; states[1] = states[0];
    assert(lie_cuda_gdn_tree_validate(&a, &s, NULL) == LIE_OK); /* Immutable initial states may share. */
    release(&owner);
    a = tree(&owner, 0, 0, 1, 1, 1);
    a.buffers[LIE_GDN_TREE_FINAL_STATE] = a.buffers[LIE_GDN_TREE_STATE];
    assert(lie_cuda_gdn_tree_validate(&a, &s, NULL) == LIE_OK);
    x = a; x.streams = 2; refuse_tree(&x);
    release(&owner);
}
static void replay_refusals(void) {
    arena owner = {0}; lie_cuda_gdn_replay_args a = replay(&owner, 0, 1, 0), x;
    lie_cuda_gdn_replay_sizes s;
    refuse_replay(NULL);
#define R(F, V) do { x = a; x.F = (V); refuse_replay(&x); } while (0)
    R(abi_version, 0); R(struct_bytes, sizeof(a) - 1); R(layers, 0); R(streams, 0);
    R(layers, 65536); R(streams, 65536); R(hk, 3); R(hv, 0); R(dv, 0); R(key_type, 2);
    R(in_place, 2); R(saved_nodes, INT32_MAX); R(row_stride, UINT32_MAX); R(row_stride, INT32_MAX + 1u);
    R(streams, 3); R(count_stride, UINT32_MAX); R(stream, NULL); R(launch.grid_z, 5);
    R(layer_loans.bytes, a.layer_loans.bytes - 1); R(state_loans.bytes, a.state_loans.bytes - 1);
#undef R
    assert(lie_cuda_gdn_replay_layout(&a, &s, NULL) == LIE_OK);
    assert(s.grid_x == 2 && s.grid_y == 4 && s.grid_z == 6 && s.threads == 128);
    assert(s.bytes[LIE_GDN_REPLAY_TABLE] == (12u + 6u) * 8u);
    for (unsigned i = 0; i < LIE_GDN_REPLAY_BUFFER_COUNT; ++i) {
        x = a; x.buffers[i].bytes--; refuse_replay(&x);
        x = a; x.buffers[i].data = (char *)a.buffers[i].data + 1; refuse_replay(&x);
    }
    lie_cuda_gdn_replay_layer *layers = a.layer_loans.data;
    lie_cuda_span *states = a.state_loans.data;
    lie_cuda_span old = layers[2].beta; layers[2].beta.bytes--; refuse_replay(&a); layers[2].beta = old;
    old = states[5]; states[5].data = (void *)(UINTPTR_MAX - 15u); refuse_replay(&a); states[5] = old;
    x = a; x.buffers[LIE_GDN_REPLAY_OUT].data = layers[0].k.data; refuse_replay(&x);
    x = a; x.buffers[LIE_GDN_REPLAY_OUT].data = states[0].data; refuse_replay(&x);
    lie_cuda_span guard = take(&owner, 4);
    assert(lie_cuda_gdn_replay_guard_validate(&a, guard, NULL) == LIE_OK);
    assert(lie_cuda_gdn_replay_guard_validate(&a, (lie_cuda_span){layers[2].g.data, 4}, NULL) == LIE_INVALID);
    assert(lie_cuda_gdn_replay_guard_validate(&a, (lie_cuda_span){states[5].data, 4}, NULL) == LIE_INVALID);
    assert(lie_cuda_gdn_replay_guard_validate(&a, (lie_cuda_span){a.layer_loans.data, 4}, NULL) == LIE_INVALID);
    states[1] = states[0];
    assert(lie_cuda_gdn_replay_validate(&a, &s, NULL) == LIE_OK); /* Out-of-place readonly sharing. */
    x = a; x.row_stride = 0; x.count_stride = 0;
    assert(lie_cuda_gdn_replay_validate(&x, &s, NULL) == LIE_OK);
    release(&owner);
    a = replay(&owner, 1, 0, 0); states = a.state_loans.data; layers = a.layer_loans.data;
    old = states[1]; states[1] = states[0]; refuse_replay(&a); states[1] = old;
    old = states[0]; states[0].data = layers[1].v.data; refuse_replay(&a); states[0] = old;
    old = states[0]; states[0].data = a.state_loans.data; refuse_replay(&a); states[0] = old;
    x = a; x.buffers[LIE_GDN_REPLAY_OUT] = take(&owner, 16); refuse_replay(&x);
    release(&owner);
    for (unsigned in_place = 0; in_place < 2; ++in_place) for (unsigned keys = 0; keys < 2; ++keys) {
        a = replay(&owner, in_place, keys, 1);
        assert(lie_cuda_gdn_replay_validate(&a, &s, NULL) == LIE_OK); /* Empty path still copies/stores state. */
        x = a; x.row_stride = 1; refuse_replay(&x);
        release(&owner);
    }
}
int main(void) {
    geometries(); tree_refusals(); replay_refusals();
    printf("GDN tree/replay CPU contracts: 297 dispatch geometries, %u refusals; no GPU inference\n", refusals);
    return 0;
}
