/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_PROCESS_H
#define LIE_AGENT_PROCESS_H
#include "agent.h"
typedef bool (*la_tick)(void *);
typedef struct {
  char *output;
  size_t bytes;
  int exit_code;
  bool truncated, timed_out, cancelled, started;
} la_process_result;
int la_process(const char *const argv[], const char *cwd, unsigned timeout_ms,
                size_t output_limit, la_tick, void *, la_process_result *, la_error *);
/* Managed tools own their descendant lifetime and retain a borrowed session
 * writer lease. Infrastructure commands which create tmux servers use la_process. */
int la_process_owned(const char *const argv[], const char *cwd, unsigned timeout_ms,
                size_t output_limit, la_tick, void *, int guard_fd, la_process_result *, la_error *);
void la_process_free(la_process_result *);
int la_workspace_root(const char *override, char out[LA_PATH_LIMIT], la_error *);
#endif
