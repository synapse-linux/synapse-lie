/* SPDX-License-Identifier: MIT */
/* Actual shared C17 encoder and fixture, not a second routing implementation. */
#include "iq2-real-route-fixture.h"
#include "q2-compact-real-counts-data.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    unsigned maps = 0, live_slots = 0;
    for (unsigned ordinal = 0; ordinal < 48; ++ordinal) {
        lie_iq2_real_fixture fixture;
        memset(&fixture, 0x5a, sizeof(fixture));
        assert(lie_iq2_real_fixture_make(lie_q2_real_counts[ordinal], ordinal + 1, 0, &fixture));
        assert(fixture.route.tile_rows == 48 && fixture.route.mixed);
        assert(fixture.route.down_tiles == lie_q2_real_down_tiles[ordinal]);
        assert(!memcmp(fixture.map, lie_q2_real_down_maps[ordinal], fixture.route.down_tiles * sizeof(int32_t)));
        assert(fixture.bounds[0] == 0 && fixture.bounds[512] == (int32_t)fixture.padded_rows);
        unsigned cursor = 0;
        for (unsigned expert = 0; expert < 512; ++expert) {
            assert(fixture.bounds[expert + 1] - fixture.bounds[expert] ==
                   (int32_t)((lie_q2_real_counts[ordinal][expert] + 15) / 16 * 16));
            for (int32_t row = fixture.bounds[expert]; row < fixture.bounds[expert + 1]; ++row) {
                const unsigned local = (unsigned)(row - fixture.bounds[expert]);
                if (local < lie_q2_real_counts[ordinal][expert]) {
                    const int32_t slot = (int32_t)(20479 - cursor++);
                    assert(fixture.rows_out[row] == slot && fixture.expert_for_slot[slot] == expert);
                } else assert(fixture.rows_out[row] == -1);
            }
        }
        assert(cursor == 20480); live_slots += cursor; maps += fixture.route.down_tiles;
        const lie_iq2_real_fixture saved = fixture;
        uint32_t invalid[512]; memcpy(invalid, lie_q2_real_counts[ordinal], sizeof(invalid));
        invalid[0] = 2049;
        assert(!lie_iq2_real_fixture_make(invalid, ordinal + 1, 0, &fixture));
        assert(!memcmp(&fixture, &saved, sizeof(fixture)));
        assert(!lie_iq2_real_fixture_make(lie_q2_real_counts[ordinal], 0, 0, &fixture));
        assert(!lie_iq2_real_fixture_make(lie_q2_real_counts[ordinal], 49, 0, &fixture));
        assert(!lie_iq2_real_fixture_make(lie_q2_real_counts[ordinal], ordinal + 1, 2, &fixture));
        assert(!memcmp(&fixture, &saved, sizeof(fixture)));
    }
    assert(live_slots == 983040 && maps > 0);
    printf("Retained real Q2 counts:48banks,%u live slots,%u original down descriptors;CPU only;source=%s\n",
           live_slots, maps, lie_q2_real_data_sha256);
    return 0;
}
