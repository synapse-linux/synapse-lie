/* SPDX-License-Identifier: MIT */
#ifndef LIE_TOKEN_LOOP_H
#define LIE_TOKEN_LOOP_H
#include <stdbool.h>
#include <stdint.h>
#define LIE_TOKEN_LOOP_ABI 1u
#define LIE_TOKEN_LOOP_INFO_ABI 2u
#define LIE_TOKEN_LOOP_MAX_PERIOD 2048u
typedef enum {
  LIE_LOOP_OFF, LIE_LOOP_REPORT, LIE_LOOP_STOP, LIE_LOOP_CLOSE_REASONING
} lie_loop_mode;
typedef struct {
  uint32_t abi_version, struct_bytes;
  lie_loop_mode mode;
  uint32_t max_period, min_repetitions, min_tokens;
} lie_loop_options;
/* Exact consecutive physical output IDs only. Offsets are zero-based and
 * end/detected_at are exclusive. A hit is a repetition heuristic, not proof
 * of invalid content. No prompt, cache replay or rejected MTP draft is fed.
 * active describes the last observed suffix, not a job's running state. */
typedef struct {
  uint32_t abi_version, struct_bytes;
  uint64_t observed_tokens, episodes;
  uint64_t start_offset, detected_at, end_offset;
  uint32_t period_tokens, repetitions;
  bool active, reasoning, stopped;
} lie_loop_report;
typedef struct {
  uint32_t abi_version, struct_bytes;
  lie_loop_options
      policy; /* Current policy; jobs retain their admission copy. */
  uint64_t observed_tokens, detected_jobs, episodes, stopped_jobs;
  uint64_t reasoning_episodes, answer_episodes;
  uint64_t last_job_id;
  lie_loop_mode last_mode;
  lie_loop_report last;
  /* Lifetime of last_job_id, independent of the historical suffix in last.
   * False before the first hit. Retirement never erases repetition evidence. */
  bool last_job_retired;
} lie_loop_info;
typedef struct lie_loop_detector lie_loop_detector;
#ifdef __cplusplus
extern "C" {
#endif
void lie_loop_options_init(lie_loop_options *);
void lie_loop_report_init(lie_loop_report *);
void lie_loop_info_init(lie_loop_info *);
bool lie_loop_options_valid(const lie_loop_options *);
const char *lie_loop_mode_name(lie_loop_mode);
/* Parse a shared server/bench loop CLI option. Returns 1 when applied, 0 for
 * an unrelated name, and -1 for a recognized option with an invalid value. */
int lie_loop_option_set(lie_loop_options *, const char *name, const char *value);
/* One bounded allocation at admission; no allocation, hashing, callbacks or
 * synchronization in feed. At most max_period exact ID comparisons per token.
 * A maximal detected run emits one hit; after it breaks, a new run must meet
 * thresholds independently. This avoids alerts for harmonic periods. */
lie_loop_detector *lie_loop_detector_create(const lie_loop_options *);
void lie_loop_detector_destroy(lie_loop_detector *);
bool lie_loop_detector_feed(lie_loop_detector *, int32_t token, bool reasoning);
bool lie_loop_detector_snapshot(const lie_loop_detector *, lie_loop_report *);
#ifdef __cplusplus
}
#endif
#endif
