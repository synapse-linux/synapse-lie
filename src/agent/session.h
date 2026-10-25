/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_SESSION_H
#define LIE_AGENT_SESSION_H
#include "run.h"
json_object *la_session_status(const char *root, const char *id, la_error *);
int la_session_profile(la_store *, const la_run_options *, bool seed, la_error *);
int la_session_serve(const char *root, const char *id, la_error *);
typedef struct {
  const char *id, *name, *operation, *report;
  bool detach, take_control;
  const char *artifact;
  uint64_t offset;
  unsigned limit;
  bool prune, unregistered;
  bool retention_update, apply;
  unsigned retention_days, retention_keep;
  bool quota_update, adopt;
  uint64_t quota_bytes;
  const char *peer;
  unsigned discovery_window, probe_timeout;
} la_session_cli_options;
int la_session_command(const char *command, const char *root, const char *workspace,
                       const la_run_options *, const la_session_cli_options *, la_error *);
#endif
