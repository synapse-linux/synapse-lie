/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_CHILD_H
#define LIE_AGENT_CHILD_H
#include "agent.h"
#include <sys/types.h>

/* Linux owned-job supervisor. protocol_fd and guard_fd may be -1. The guard
 * is a borrowed flock descriptor: child copies keep its open-file-description
 * lease until the complete owned tree retires, including after owner death.
 * The returned PID is the supervisor, whose exit mirrors the primary worker.
 * TERM requests retirement; USR2 escalates workers, never kills the supervisor.
 * Calls must originate from the session's lifetime-owning thread. */
int la_child_spawn(const char *const argv[], const char *cwd, int protocol_fd,
                   int output_fd, int guard_fd, pid_t *, la_error *);
/* MCP stdio: a full-duplex socket is mapped to worker stdin/stdout; stderr
 * has its own bounded consumer. The worker receives no fd-3 protocol channel. */
int la_child_spawn_stdio(const char *const argv[], const char *cwd, int duplex_fd,
                         int diagnostics_fd, int guard_fd, pid_t *, la_error *);
#endif
