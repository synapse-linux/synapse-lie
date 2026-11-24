/* SPDX-License-Identifier: MIT */
/* Host address oracle only; this does not read weights or run model math. */
#include "q2-panel-row-coordinates.h"
#include <stdint.h>

typedef struct {
    uint8_t scales[16];
    uint8_t codes[64];
    uint16_t dm[2];
} encoded_q2_block;
_Static_assert(sizeof(encoded_q2_block) == 84, "Original encoded Q2 extent");
_Static_assert(offsetof(encoded_q2_block, codes) == 16, "Original codes offset");
_Static_assert(offsetof(encoded_q2_block, dm) == 80, "Original half2 offset");
_Static_assert(LIE_Q2_PANEL_ROW_BYTES == 3 * 84, "Original Q2 block extent");

int lie_qualify_q2_code_owner_addresses(uint32_t row, uint32_t sb,
                                      uint32_t word, uint32_t out[12]) {
    if (!out || row >= 512u * LIE_Q2_PANEL_M || sb >= 3 || word >= 16)
        return 0;
    const uint32_t block = row * 3 + sb;
    const uint32_t scale = word - word % 8 + (word % 8) / 4;
    const lie_q2_panel_load_addresses panel =
        lie_q2_panel_row_load_make((row << 2) | sb, word);
    out[0] = block * sizeof(encoded_q2_block) + offsetof(encoded_q2_block, codes) + word * 4;
    out[1] = block * sizeof(encoded_q2_block) + offsetof(encoded_q2_block, dm);
    out[6] = panel.code;
    out[7] = panel.dm;
    for (unsigned i = 0; i < 4; ++i) {
        out[2 + i] = block * sizeof(encoded_q2_block) + scale + 2 * i;
        out[8 + i] = panel.scales + scale + 2 * i;
    }
    return 1;
}
