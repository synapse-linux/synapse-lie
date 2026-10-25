/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_IQ2_REAL_ROUTE_FIXTURE_H
#define LIE_QUALIFICATION_IQ2_REAL_ROUTE_FIXTURE_H
#include "lie/qwen_route.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { LIE_IQ2_REAL_TOKENS=2048, LIE_IQ2_REAL_EXPERTS=512,
       LIE_IQ2_REAL_USED=10, LIE_IQ2_REAL_SLOTS=20480,
       LIE_IQ2_REAL_PADDED=28160, LIE_IQ2_REAL_MAP=6819 };
/* Qualification-only synthetic bindings over real captured counts. Original
 * C17 routing owns map encoding; this fixture only constructs explicitly
 * synthetic, valid token/slot permutations. It does not capture model values
 * or reproduce unknown model gather locality. No allocation/GPU work occurs. */
typedef struct {
    lie_qwen_route_state route;
    size_t map_tiles, padded_rows;
    int32_t map[LIE_IQ2_REAL_MAP];
    int32_t bounds[LIE_IQ2_REAL_EXPERTS+1];
    int32_t rows_in[LIE_IQ2_REAL_PADDED], rows_out[LIE_IQ2_REAL_PADDED];
    uint16_t expert_for_slot[LIE_IQ2_REAL_SLOTS];
    uint16_t input_for_slot[LIE_IQ2_REAL_SLOTS];
} lie_iq2_real_fixture;
bool lie_iq2_real_fixture_make(const uint32_t *counts, uint32_t ordinal,
                              uint32_t gather_mode, lie_iq2_real_fixture *);
#ifdef __cplusplus
}
#endif
#endif
