/* SPDX-License-Identifier: MIT */
#ifndef LIE_PENALTIES_H
#define LIE_PENALTIES_H
#include "lie/dry.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_PENALTY_WINDOW_MAX 1048576u
#define LIE_DRY_BREAKERS_MAX 16u
#define LIE_DRY_BREAKER_BYTES 40u
#define LIE_PENALTY_REPEAT (1u << 0)
#define LIE_PENALTY_LAST_N (1u << 1)
#define LIE_PENALTY_DRY_MULTIPLIER (1u << 2)
#define LIE_PENALTY_DRY_BASE (1u << 3)
#define LIE_PENALTY_DRY_ALLOWED (1u << 4)
#define LIE_PENALTY_DRY_LAST_N (1u << 5)
#define LIE_PENALTY_DRY_BREAKERS (1u << 6)
#define LIE_PENALTY_FIELDS ((1u << 7) - 1)
#define LIE_PENALTY_FREQUENCY (1u << 7)
#define LIE_PENALTY_PRESENCE (1u << 8)
#define LIE_PENALTY_ALL ((1u << 9) - 1)
/* Only fields named in `set` override defaults. All-zero is neutral/inherit.
 * Frequency/presence values live in lie_generation_options; their bits let an
 * explicit zero override a core default. Strings are inline, never borrowed. */
typedef struct {
  uint32_t set;
  float repeat_penalty;
  uint32_t repeat_last_n;
  lie_dry_options dry;
  uint32_t breaker_count;
  char breakers[LIE_DRY_BREAKERS_MAX][LIE_DRY_BREAKER_BYTES + 1];
} lie_penalty_options;
void lie_penalty_options_init(lie_penalty_options *);
/* NULL defaults selects llama.cpp's neutral defaults. Refusal leaves out intact.
 * Allows out to alias either input. Returned numerical fields are effective. */
int lie_penalty_options_resolve(const lie_penalty_options *defaults,
                               const lie_penalty_options *request,
                               lie_penalty_options *out);
int lie_penalty_options_valid(const lie_penalty_options *);
/* Shared server/client CLI parser. Exact llama.cpp long flag spellings.
 * 0 = unknown option; 1 = consumed; -1 = invalid. Failure is transactional.
 * First --dry-sequence-breaker replaces defaults, "none" clears the list. */
int lie_penalty_cli(lie_penalty_options *, double *frequency, double *presence,
                    const char *flag, const char *value);
const char *lie_penalty_cli_help(void);
#ifdef __cplusplus
}
#endif
#endif
