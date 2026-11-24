/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_SQLITE_GDN_FRONTIER_H
#define LIE_QUAL_SQLITE_GDN_FRONTIER_H
#include <stdbool.h>
#include <stdint.h>

enum { SQLITE_GDN_PROMPT = 5176, SQLITE_GDN_CHUNK = 2048 };

static inline bool lie_qual_sqlite_gdn_case(uint64_t prompt, uint64_t generated) {
    return prompt == SQLITE_GDN_PROMPT &&
           (generated == 0 || generated == 1 || generated == 64 ||
            generated == 191 || generated == 192);
}

/* The original prompt ends in a batch of 1,080. Replaying its last token
 * as a singleton would measure a different GPU forward at the same position. */
static inline bool lie_qual_sqlite_gdn_batch(uint64_t position, uint64_t rows) {
    if (position < SQLITE_GDN_PROMPT - 1) return false;
    uint64_t generated = position - (SQLITE_GDN_PROMPT - 1);
    return lie_qual_sqlite_gdn_case(SQLITE_GDN_PROMPT, generated) &&
           rows == (generated ? 1u : SQLITE_GDN_PROMPT % SQLITE_GDN_CHUNK);
}
#endif
