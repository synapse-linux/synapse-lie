/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_RUNNER_H
#define LIE_AGENT_RUNNER_H
#include "process.h"

#define LA_RUNNER_FRAME_LIMIT (256u * 1024u)
#define LA_RUNNER_LOG_LIMIT (64u * 1024u)
#define LA_RUNNER_NESTED_LIMIT 64u
typedef struct la_runner la_runner;
/* Pure admission check using maximum legal IDs and nested-envelope overhead.
 * Refusal sends nothing and does not poison or advance a live runner. */
bool la_runner_frame_fits(const char *operation, json_object *parameters, size_t *bytes);
typedef enum {
  LA_RUNNER_CALL_NOT_SENT,
  LA_RUNNER_CALL_SENT,
  LA_RUNNER_CALL_TERMINAL
} la_runner_phase;
typedef struct {
  int pid, exit_code;
  bool exited, cleanup_completed, term_sent, kill_sent;
} la_runner_retirement;
/* The callback is a dispatch boundary, not an authorization grant. A product
 * host must validate, authorize and journal each nested call before execution. */
typedef json_object *(*la_runner_dispatch)(void *, uint64_t call, const char *name, json_object *arguments, la_error *);
/* argv[0] and cwd must be absolute. Child protocol uses fd 3, separate from
 * bounded diagnostics on stdout/stderr. Spawn does not establish readiness. */
int la_runner_spawn(la_runner **, const char *const argv[], const char *cwd, la_error *);
/* Product sessions pass their writer lock. pid in retirement identifies the
 * tree supervisor; exit_code mirrors its primary worker after all children exit. */
int la_runner_spawn_guarded(la_runner **, const char *const argv[], const char *cwd, int guard_fd, la_error *);
/* Single root flight. Within a synchronous SDK callback, tool/hook operations
 * may nest using that callback's parent_call. Nesting is capped at 16; hello,
 * shutdown and unrelated/reentrant calls remain refused. IDs are JSON-safe.
 * Failure poisons admission. The caller must close; no operation is retried. */
json_object *la_runner_call(la_runner *, const char *operation, json_object *parameters,
                           unsigned timeout_ms, la_tick, void *tick_context,
                           la_runner_dispatch, void *dispatch_context, la_error *);
const char *la_runner_diagnostics(const la_runner *, size_t *bytes, bool *truncated);
bool la_runner_busy(const la_runner *);
/* Framing is a dispatch boundary: no complete request was sent, a request may
 * have executed, or a matching terminal result/error was actually observed. */
la_runner_phase la_runner_last_phase(const la_runner *);
/* 0: retired without an additional close error; 1: cleanup/exit error;
 * -1: retirement not
 * confirmed and *runner preserved for retry. Successful cleanup alone never
 * establishes exit. The optional receipt records actual child status. */
int la_runner_close(la_runner **, la_tick, void *tick_context, la_runner_retirement *, la_error *);
#endif
