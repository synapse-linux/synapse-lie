/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_routed.h"
#include "deepseek41_routed_internal.h"
#include "deepseek41_q2k_reference.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static lie_deepseek41_device_span span(uintptr_t address, size_t bytes) {
    return (lie_deepseek41_device_span){(void *)address, bytes};
}

static void geometry(void) {
    lie_deepseek41_routed_plan p;
    assert(lie_deepseek41_routed_plan_make(13u, &p));
    assert(p.quantize.x == 20u && p.quantize.y == 13u && p.quantize.threads == 256u);
    assert(p.gate_up.x * 128u == 2304u && p.gate_up.z == 6u);
    assert(p.down.x * p.down.threads / 32u == 5120u && p.down.z == 1u);
    assert(p.slot_bytes == 13u * 6u * sizeof(lie_deepseek41_routed_slot));
    assert(p.input_q8_bytes == 13u * 20u * 292u && p.middle_bytes == 13u * 6u * 2304u * sizeof(float));
    const lie_deepseek41_routed_buffers valid = {
        .normalized = span(0x1000000u, p.normalized_bytes), .weights = span(0x1100000u, p.weight_bytes),
        .slots = span(0x1200000u, p.slot_bytes), .input_q8 = span(0x1300000u, p.input_q8_bytes),
        .middle = span(0x1400000u, p.middle_bytes), .output = span(0x1500000u, p.output_bytes)
    };
    assert(lie_deepseek41_routed_bind(13u, &valid, &p));
    lie_deepseek41_routed_buffers invalid = valid;
    invalid.slots.bytes -= sizeof(lie_deepseek41_routed_slot);
    assert(!lie_deepseek41_routed_bind(13u, &invalid, &p) && p.quantize.y == 13u);
    invalid = valid;
    invalid.output.data = invalid.middle.data;
    assert(!lie_deepseek41_routed_bind(13u, &invalid, &p));
    assert(!lie_deepseek41_routed_plan_make(0u, &p));
    assert(!lie_deepseek41_routed_plan_make(65536u, &p));
}

static lie_deepseek41_routed_buffers window_spans(lie_deepseek41_routed_plan p) {
    return (lie_deepseek41_routed_buffers){
        .normalized = span(0x1000000u, p.normalized_bytes), .weights = span(0x1100000u, p.weight_bytes),
        .slots = span(0x1200000u, p.slot_bytes), .input_q8 = span(0x1300000u, p.input_q8_bytes),
        .middle = span(0x1400000u, p.middle_bytes), .output = span(0x1500000u, p.output_bytes),
        .lane_carry = span(0x1600000u, p.carry_bytes)
    };
}

static void windows_geometry(void) {
    const uint32_t rows = 7u, per_row = LIE_DEEPSEEK41_EXPERTS_PER_TOKEN, routes = rows * per_row;
    lie_deepseek41_routed_plan storage, p;
    for (uint32_t capacity = 1u; capacity <= routes; ++capacity) {
        assert(lie_deepseek41_routed_window_storage(rows, capacity, &storage));
        assert(storage.carry_bytes == 5120u * 32u * sizeof(float) && !storage.down.x);
        const lie_deepseek41_routed_buffers b = window_spans(storage);
        for (uint32_t first = 0; first < routes; ++first) {
            for (uint32_t count = 1; count <= capacity && count <= routes - first; ++count) {
                assert(lie_deepseek41_routed_window_bind(rows, first, count, &b, &p));
                assert(p.first_row == first / per_row);
                const uint32_t touched = (first + count - 1u) / per_row - p.first_row + 1u;
                assert(p.quantize.y == touched && p.gate_up.y == touched && p.down.y + p.down_tail.y == touched);
                assert(p.slot_bytes == count * sizeof(lie_deepseek41_routed_slot));
                assert(p.middle_bytes == count * LIE_DEEPSEEK41_EXPERT_WIDTH * sizeof(float));
                bool read = false, write = false;
                uint32_t covered = 0;
                for (uint32_t row = 0; row < touched; ++row) {
                    const lie_deepseek41_routed_slice s = lie_deepseek41_routed_row_slice(row, first % per_row, count);
                    assert(s.first == covered && s.end > covered && s.end <= count);
                    covered = s.end;
                    assert(!s.resume || row == 0);
                    assert(!s.save || row == touched - 1u);
                    read |= s.resume;
                    write |= s.save;
                }
                assert(covered == count && (p.carry_bytes != 0u) == (read || write));
                assert((p.down_tail.y != 0u) == (read && write && touched > 1u));
            }
        }
    }
    assert(lie_deepseek41_routed_window_storage(rows, 2u, &storage));
    lie_deepseek41_routed_buffers b = window_spans(storage);
    b.lane_carry = b.output;
    assert(!lie_deepseek41_routed_window_bind(rows, 5u, 2u, &b, &p));
    b = window_spans(storage);
    assert(!lie_deepseek41_routed_window_bind(rows, 5u, 8u, &b, &p));
    assert(!lie_deepseek41_routed_window_bind(rows, routes - 1u, UINT32_MAX, &b, &p));
    assert(!lie_deepseek41_routed_window_bind(rows, UINT32_MAX, 1u, &b, &p));
    assert(!lie_deepseek41_routed_window_bind(rows, 5u, 0u, &b, &p));
}

/* The partition test uses a cancellation-sensitive sequence. Summing one
 * reduced scalar per window would change this result in F32. */
static float reduce_lanes(float *x) {
    for (uint32_t step = 16u; step; step >>= 1u)
        for (uint32_t lane = 0; lane < step; ++lane)
            x[lane] += x[lane + step];
    return x[0];
}

static float term(uint32_t token, uint32_t slot, uint32_t lane) {
    const float scale = (float)(token + lane + 1u);
    const float values[] = {1.0e18f, 9.0f, -1.0e18f, 4.0f, -3.0f, 0.5f};
    return scale * values[slot];
}

static void partitioned_accumulation(void) {
    enum { rows = 5, per_row = LIE_DEEPSEEK41_EXPERTS_PER_TOKEN, routes = rows * per_row };
    float expect[rows] = {0};
    for (uint32_t row = 0; row < rows; ++row) {
        float lanes[32] = {0};
        for (uint32_t lane = 0; lane < 32u; ++lane)
            for (uint32_t slot = 0; slot < per_row; ++slot)
                lanes[lane] += term(row, slot, lane);
        expect[row] = reduce_lanes(lanes);
    }
    for (uint32_t capacity = 1u; capacity <= routes; ++capacity) {
        lie_deepseek41_routed_plan storage;
        assert(lie_deepseek41_routed_window_storage(rows, capacity, &storage));
        const lie_deepseek41_routed_buffers b = window_spans(storage);
        float carry[32] = {0}, got[rows] = {0};
        uint32_t published = 0u;
        for (uint32_t first = 0; first < routes;) {
            const uint32_t count = capacity < routes - first ? capacity : routes - first;
            lie_deepseek41_routed_plan p;
            assert(lie_deepseek41_routed_window_bind(rows, first, count, &b, &p));
            for (uint32_t row = 0; row < p.down.y + p.down_tail.y; ++row) {
                const uint32_t token = p.first_row + row;
                const lie_deepseek41_routed_slice s = lie_deepseek41_routed_row_slice(row, first % per_row, count);
                float lanes[32];
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    lanes[lane] = s.resume ? carry[lane] : 0.0f;
                    for (uint32_t i = s.first; i < s.end; ++i)
                        lanes[lane] += term(token, (first + i) % per_row, lane);
                }
                if (s.save) {
                    memcpy(carry, lanes, sizeof(carry));
                } else {
                    assert(token == published++);
                    got[token] = reduce_lanes(lanes);
                }
            }
            first += count;
        }
        assert(published == rows && memcmp(got, expect, sizeof(got)) == 0);
    }
}

static void q2_address_mapping(void) {
    uint32_t state = 20261124u;
    for (uint32_t test = 0; test < 4096u; ++test) {
        uint8_t encoded[LIE_DEEPSEEK41_ROUTED_Q2_BYTES];
        for (size_t i = 0; i < 80u; ++i) {
            state = state * 1664525u + 1013904223u;
            encoded[i] = (uint8_t)(state >> 24u);
        }
        encoded[80] = 0x00u; encoded[81] = 0x38u; /* 0.5 */
        encoded[82] = 0x00u; encoded[83] = 0x34u; /* 0.25 */
        float reference[LIE_DEEPSEEK41_ROUTED_QK];
        assert(lie_deepseek41_q2k_dequantize_reference(encoded, sizeof(encoded),
            LIE_DEEPSEEK41_ROUTED_QK, reference, LIE_DEEPSEEK41_ROUTED_QK, NULL) == LIE_OK);
        for (uint32_t i = 0; i < LIE_DEEPSEEK41_ROUTED_QK; ++i)
            assert(lie_deepseek41_routed_q2_value(encoded, encoded + 16u, i, 0.5f, 0.25f) == reference[i]);
    }
}

static void original_header(const char *path) {
    lie_gguf_file *file = NULL;
    lie_error error = {0};
    lie_deepseek41_gguf_catalog catalog;
    assert(lie_gguf_open(path, &file, &error) == LIE_OK);
    assert(lie_deepseek41_gguf_catalog_read(file, &catalog, &error) == LIE_OK);
    const uint32_t slot_indexes[] = {2, 1};
    lie_expert_view view = {
        .slots = slot_indexes, .count = 2, .part_count = 3, .model_domain = 1234u,
        .parts = {(void *)(uintptr_t)0x10000000u, (void *)(uintptr_t)0x20000000u, (void *)(uintptr_t)0x30000000u},
        .stride = {3100000u, 3100000u, 3900000u}
    };
    const uint64_t arena[] = {9300000u, 9300000u, 11700000u};
    const uint32_t sources = LIE_DEEPSEEK41_LAYERS * LIE_DEEPSEEK41_EXPERTS;
    for (uint32_t key = 0; key < sources; ++key) {
        const uint32_t route = key % 2u;
        lie_deepseek41_routed_slot result;
        assert(lie_deepseek41_routed_slot_bind(&catalog, view.model_domain, key, &view, route,
            arena, &result, &error) == LIE_OK);
        const void *pointers[] = {result.gate, result.up, result.down};
        for (size_t p = 0; p < 3u; ++p)
            assert((uintptr_t)pointers[p] == (uintptr_t)view.parts[p] + slot_indexes[route] * view.stride[p]);
    }
    const uint32_t ordered[] = {384u + 7u, 384u + 3u};
    lie_deepseek41_routed_slot table[2];
    assert(lie_deepseek41_routed_slots_bind(&catalog, view.model_domain, 1u, ordered, 2u, &view, arena,
        table, 2u, &error) == LIE_OK);
    assert((uintptr_t)table[0].gate == (uintptr_t)view.parts[0] + 2u * view.stride[0]);
    assert((uintptr_t)table[1].gate == (uintptr_t)view.parts[0] + view.stride[0]);
    assert(lie_deepseek41_routed_slots_bind(&catalog, view.model_domain, 1u, ordered, 2u, &view, arena,
        table, 1u, &error) == LIE_BUFFER_SMALL);
    assert(lie_deepseek41_routed_slots_bind(&catalog, view.model_domain, 0u, ordered, 2u, &view, arena,
        table, 2u, &error) == LIE_INVALID);
    lie_deepseek41_routed_slot result = {0};
    assert(lie_deepseek41_routed_slot_bind(&catalog, view.model_domain + 1u, 0u, &view, 0u,
        arena, &result, &error) == LIE_INVALID);
    view.stride[2] = 5000000u;
    assert(lie_deepseek41_routed_slot_bind(&catalog, view.model_domain, 0u, &view, 0u,
        arena, &result, &error) == LIE_INVALID);
    view.stride[2] = 3900000u;
    view.parts[2] = (void *)((uintptr_t)view.parts[2] + 2u);
    assert(lie_deepseek41_routed_slot_bind(&catalog, view.model_domain, 0u, &view, 0u,
        arena, &result, &error) == LIE_UNSUPPORTED);
    assert(!result.gate && !result.up && !result.down);
    lie_gguf_close(&file);
    printf("Original header: %u IQ2_XXS/IQ2_XXS/Q2_K expert layouts match the routed HIP contract.\n", sources);
}

int main(int argc, char **argv) {
    assert(argc <= 2);
    geometry();
    windows_geometry();
    partitioned_accumulation();
    q2_address_mapping();
    if (argc == 2)
        original_header(argv[1]);
    return 0;
}
