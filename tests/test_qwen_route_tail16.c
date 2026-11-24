/* SPDX-License-Identifier: MIT */
#include "lie/qwen_route_tail16.h"
#include "lie/qwen_route.h"
#include "lie/qwen_routed.h"
#include "lie/gguf.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef LIE_Q2_TAIL16_REAL_ROUTE
#include "iq2-real-route-fixture.h"
#include "iq2-real-route-data.h"
#endif

static size_t cases, coordinates, refusals, signed_fallbacks;
static const int32_t canary = -1234567;

static void check(const uint32_t *counts, size_t experts, uint32_t tokens,
                   uint32_t used, size_t suffix) {
    size_t down = 0, padded_total = 0;
    uint32_t narrow = 0, fallback = 0;
    size_t *bounds = calloc(experts + 1, sizeof(*bounds));
    assert(bounds);
    for (size_t e = 0; e < experts; ++e) {
        uint32_t padded = (counts[e] + 15u) & ~15u;
        down += (padded + 47u) / 48u;
        padded_total += padded;
        bounds[e + 1] = padded_total;
        if (padded && padded % 48u == 16u) {
            if (((padded - 1u) / 48u) * 3u <= 32767u) ++narrow;
            else ++fallback;
        }
    }
    const size_t n = down + suffix, capacity = n + 8;
    assert(down && down <= UINT32_MAX);
    int32_t *source = malloc(capacity * sizeof(*source));
    int32_t *saved = malloc(capacity * sizeof(*saved));
    int32_t *destination = malloc(capacity * sizeof(*destination));
    uint8_t *owners = calloc(padded_total, sizeof(*owners));
    uint32_t *saved_counts = malloc(experts * sizeof(*counts));
    assert(source && saved && destination && owners && saved_counts);
    memcpy(saved_counts, counts, experts * sizeof(*counts));
    for (size_t i = 0; i < capacity; ++i) source[i] = destination[i] = canary;
    size_t at = 0;
    for (size_t e = 0; e < experts; ++e)
        for (uint32_t base = 0; base < ((counts[e] + 15u) & ~15u); base += 48)
            source[at++] = (int32_t)((uint32_t)e | ((base / 48u) << 16));
    assert(at == down);
    for (size_t i = down; i < n; ++i) source[i] = INT32_MIN + (int32_t)i;
    memcpy(saved, source, capacity * sizeof(*source));
    lie_qwen_route_tail16_request request = {tokens, used, 48, (uint32_t)down};
    const lie_qwen_route_tail16_request old_request = request;
    lie_qwen_route_tail16_plan plan;
    memset(&plan, 0xa5, sizeof(plan));
    assert(lie_qwen_route_tail16_prepare(&request, counts, experts, source, n,
                                         destination, capacity, &plan));
    assert(plan.native_tiles == down - narrow && plan.tail_tiles == narrow &&
           plan.tail_offset == plan.native_tiles && plan.map_tiles == n &&
           plan.signed_index_fallback_tiles == fallback);
    assert(!memcmp(&request, &old_request, sizeof(request)) &&
           !memcmp(counts, saved_counts, experts * sizeof(*counts)) &&
           !memcmp(source, saved, capacity * sizeof(*source)));
    assert(!memcmp(source + down, destination + down, suffix * sizeof(*source)));
    for (size_t i = n; i < capacity; ++i) assert(destination[i] == canary);

    /* An independent source-order filter verifies stable membership and exact
     * descriptor bits. The device arithmetic right shift is modeled explicitly. */
    size_t ni = 0, ti = plan.tail_offset;
    for (size_t i = 0; i < down; ++i) {
        const uint32_t e = (uint32_t)source[i] & 65535u;
        const uint32_t tile = (uint32_t)source[i] >> 16;
        const uint32_t padded = (counts[e] + 15u) & ~15u;
        if (padded - tile * 48u == 16u && tile * 3u < 32768u) {
            const int32_t d = destination[ti++];
            assert(d >= 0 && ((uint32_t)d & 65535u) == e &&
                   (uint32_t)(d >> 16) * 16u == tile * 48u);
        } else assert(destination[ni++] == source[i]);
    }
    assert(ni == plan.native_tiles && ti == down);
    for (size_t i = 0; i < down; ++i) {
        const uint32_t width = i < plan.tail_offset ? 48u : 16u;
        const int32_t descriptor = destination[i];
        assert(descriptor >= 0);
        const uint32_t e = (uint32_t)descriptor & 65535u;
        const uint32_t base = (uint32_t)(descriptor >> 16) * width;
        const uint32_t padded = (counts[e] + 15u) & ~15u;
        assert(base < padded);
        for (uint32_t r = 0; r < width && base + r < padded; ++r) {
            const size_t logical = bounds[e] + base + r;
            assert(owners[logical]++ == 0);
            /* Input and output selection depend on expert/local coordinates,
             * which are unchanged. Padding stays padding, without a write. */
            const int64_t input = base + r < counts[e] ? (int64_t)((logical * 37u + 17u) % tokens) : -1;
            const int64_t output = base + r < counts[e] ? (int64_t)logical : -1;
            assert((input >= 0) == (output >= 0));
            ++coordinates;
        }
    }
    for (size_t i = 0; i < padded_total; ++i) assert(owners[i] == 1);
    for (unsigned arm = 0; arm < 2; ++arm) {
        uint32_t tiles = arm ? plan.tail_tiles : plan.native_tiles;
        if (!tiles) continue; /* Empty subsets never launch an empty grid. */
        lie_qwen_routed_request call = {LIE_QWEN_ROUTED_Q2_SCALED_HALF,
            LIE_GGUF_Q2_K, arm ? 16u : 48u, tiles, 2560, 640, false};
        lie_qwen_routed_plan launch;
        assert(lie_qwen_routed_plan_make(&call, &launch));
        assert(launch.tile_rows == call.tile_rows && launch.grid.x == 20 &&
               launch.grid.y == tiles && launch.grid.threads == 256 && launch.last_error_query);
    }
    signed_fallbacks += fallback;
    ++cases;
    free(saved_counts); free(owners); free(destination); free(saved); free(source); free(bounds);
}

static void invalid(void) {
    const uint32_t initial_counts[4] = {16, 32, 48, 64};
    const int32_t initial_source[8] = {0, 1, 2, 3, 65539, -71, INT32_MIN, 91};
    for (unsigned mutation = 0; mutation < 43; ++mutation) {
        uint32_t counts[4]; memcpy(counts, initial_counts, sizeof(counts));
        int32_t source[8]; memcpy(source, initial_source, sizeof(source));
        int32_t destination[16]; for (size_t i = 0; i < 16; ++i) destination[i] = canary;
        lie_qwen_route_tail16_request request = {160, 1, 48, 5};
        lie_qwen_route_tail16_plan plan; memset(&plan, 0xa5, sizeof(plan));
        const lie_qwen_route_tail16_request *r = &request;
        const uint32_t *c = counts;
        const int32_t *s = source;
        int32_t *d = destination;
        lie_qwen_route_tail16_plan *p = &plan;
        size_t experts = 4, n = 8, capacity = 16;
        switch (mutation) {
        case 0:r = NULL;break; case 1:c = NULL;break; case 2:s = NULL;break;
        case 3:d = NULL;break; case 4:p = NULL;break;
        case 5:experts = 0;break; case 6:experts = 65537;break;
        case 7:n = 0;break; case 8:capacity = 7;break;
        case 9:request.tokens = 0;break; case 10:request.tokens = UINT32_MAX;break;
        case 11:request.used = 0;break; case 12:request.used = 5;break;
        case 13:request.tile_rows = 16;break; case 14:request.down_tiles = 0;break;
        case 15:request.down_tiles = 9;break; case 16:request.down_tiles = 4;break;
        case 17:counts[0] = 161;break; case 18:counts[0] = UINT32_MAX;break;
        case 19:++counts[0];break; case 20:source[1] = 0;break;
        case 21:source[4] = 3;break; case 22:source[0] = INT32_MIN;break;
        case 23:source[3] = 4;break;
        case 24:d = source;break; case 25:d = source + 1;break;
        case 26:d = (int32_t *)counts;break; case 27:d = (int32_t *)&request;break;
        case 28:d = (int32_t *)&plan;break; case 29:p = (void *)source;break;
        case 30:p = (void *)counts;break; case 31:p = (void *)&request;break;
        case 32:capacity = SIZE_MAX;break;
        case 33:c = (const void *)((const char *)counts + 1);break;
        case 34:s = (const void *)((const char *)source + 1);break;
        case 35:r = (const void *)((const char *)&request + 1);break;
        case 36:p = (void *)((char *)&plan + 1);break;
        case 37:d = (void *)((char *)destination + 1);break;
        case 38:s = (const void *)(UINTPTR_MAX - 3u);break;
        case 39:d = (void *)(UINTPTR_MAX - 3u);break;
        case 40:request.tokens = 1048577;counts[0] = 1048577;break;
        case 41:n = SIZE_MAX;break;
        case 42:c = (const void *)source;break;
        }
        int32_t old_source[8], old_destination[16]; uint32_t old_counts[4];
        lie_qwen_route_tail16_plan old_plan = plan;
        const lie_qwen_route_tail16_request old_request = request;
        memcpy(old_source, source, sizeof(source)); memcpy(old_counts, counts, sizeof(counts));
        memcpy(old_destination, destination, sizeof(destination));
        assert(!lie_qwen_route_tail16_prepare(r, c, experts, s, n, d, capacity, p));
        assert(!memcmp(old_source, source, sizeof(source)) &&
               !memcmp(old_counts, counts, sizeof(counts)) &&
               !memcmp(old_destination, destination, sizeof(destination)) &&
               !memcmp(&old_plan, &plan, sizeof(plan)) &&
               !memcmp(&old_request, &request, sizeof(request)));
        ++refusals;
    }
}

#ifdef LIE_Q2_TAIL16_REAL_ROUTE
static void real_routes(void) {
    lie_iq2_real_fixture *f = malloc(sizeof(*f));
    int32_t *partition = malloc(LIE_IQ2_REAL_MAP * sizeof(*partition));
    assert(f && partition);
    size_t total_native = 0, total_tail = 0, total_down = 0, real_coordinates = 0;
    for (uint32_t ordinal = 1; ordinal <= 48; ++ordinal) {
        for (uint32_t mode = 0; mode < 2; ++mode) {
            assert(lie_iq2_real_fixture_make(lie_real_counts[ordinal - 1], ordinal, mode, f));
            assert(f->map_tiles == lie_real_maps[ordinal - 1].size &&
                   !memcmp(f->map, lie_real_maps[ordinal - 1].data, f->map_tiles * sizeof(*f->map)));
            lie_qwen_route_tail16_request request = {2048, 10, f->route.tile_rows, f->route.down_tiles};
            lie_qwen_route_tail16_plan plan;
            for (size_t i = 0; i < LIE_IQ2_REAL_MAP; ++i) partition[i] = canary;
            assert(lie_qwen_route_tail16_prepare(&request, lie_real_counts[ordinal - 1],
                    512, f->map, f->map_tiles, partition, LIE_IQ2_REAL_MAP, &plan));
            assert(!plan.signed_index_fallback_tiles && plan.map_tiles == f->map_tiles &&
                   plan.native_tiles + plan.tail_tiles == f->route.down_tiles);
            assert(!memcmp(partition + f->route.down_tiles, f->map + f->route.down_tiles,
                           (f->map_tiles - f->route.down_tiles) * sizeof(*partition)));
            for (size_t i = f->map_tiles; i < LIE_IQ2_REAL_MAP; ++i) assert(partition[i] == canary);
            uint8_t *row_owners = calloc(f->padded_rows, 1);
            uint8_t *slot_owners = calloc(LIE_IQ2_REAL_SLOTS, 1);
            unsigned *input_owners = calloc(LIE_IQ2_REAL_TOKENS, sizeof(*input_owners));
            assert(row_owners && slot_owners && input_owners);
            for (size_t tile = 0; tile < f->route.down_tiles; ++tile) {
                const int32_t d = partition[tile];
                const uint32_t width = tile < plan.tail_offset ? 48u : 16u;
                const uint32_t e = (uint32_t)d & 65535u;
                assert(d >= 0 && e < 512);
                const uint32_t base = (uint32_t)(d >> 16) * width;
                const uint32_t bucket = (uint32_t)(f->bounds[e + 1] - f->bounds[e]);
                assert(base < bucket);
                for (uint32_t r = base; r < base + width && r < bucket; ++r) {
                    const size_t row = (size_t)f->bounds[e] + r;
                    assert(row_owners[row]++ == 0);
                    const int32_t input = f->rows_in[row], output = f->rows_out[row];
                    if (output < 0) { assert(input == -1); continue; }
                    assert(input >= 0 && input < 2048 && output < LIE_IQ2_REAL_SLOTS);
                    assert(f->expert_for_slot[output] == e && f->input_for_slot[output] == input);
                    assert(slot_owners[output]++ == 0); ++input_owners[input]; ++real_coordinates;
                }
            }
            for (size_t i = 0; i < f->padded_rows; ++i) assert(row_owners[i] == 1);
            for (size_t i = 0; i < LIE_IQ2_REAL_SLOTS; ++i) assert(slot_owners[i] == 1);
            for (size_t i = 0; i < LIE_IQ2_REAL_TOKENS; ++i) assert(input_owners[i] == 10);
            if (!mode) { total_down += f->route.down_tiles; total_tail += plan.tail_tiles; total_native += plan.native_tiles; }
            free(input_owners); free(slot_owners); free(row_owners);
        }
    }
    assert(total_down == 28956 && total_tail == 8077 && total_native == 20879 && real_coordinates == 1966080);
    printf("Q2 captured maps: 48 routes, 2 synthetic gather modes, %zu assignments, %zu native48 + %zu native16; source %s\n",
           real_coordinates, total_native, total_tail, lie_real_route_data_sha256);
    free(partition); free(f);
}
#endif

int main(void) {
    for (uint32_t count = 1; count <= 256; ++count)
        check(&count, 1, count, 1, count % 7);
    for (uint32_t used = 1; used <= 10; ++used) {
        uint32_t counts[512] = {0};
        for (uint32_t t = 0; t < 2048; ++t)
            for (uint32_t u = 0; u < used; ++u) ++counts[(t * 17u + u) % 512u];
        check(counts, 512, 2048, used, 67);
        memset(counts, 0, sizeof(counts));
        for (uint32_t e = 0; e < used; ++e) counts[e] = 2048;
        check(counts, 512, 2048, used, 71);
    }
    const uint32_t limits[] = {524272, 524288, 524320, 1048576};
    for (size_t i = 0; i < sizeof(limits) / sizeof(*limits); ++i)
        check(limits + i, 1, limits[i], 1, 3);
    uint32_t *last = calloc(65536, sizeof(*last)); assert(last);
    last[0] = 16; last[65535] = 16; check(last, 65536, 32, 1, 5); free(last);
    invalid();
    assert(signed_fallbacks == 2);
#ifdef LIE_Q2_TAIL16_REAL_ROUTE
    real_routes();
#endif
    printf("Q2 native tail16: %zu cases, %zu row coordinates, %zu refusals, %zu signed-index fallbacks passed\n",
           cases, coordinates, refusals, signed_fallbacks);
    return 0;
}
