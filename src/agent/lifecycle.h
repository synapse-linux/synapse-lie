/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_LIFECYCLE_H
#define LIE_AGENT_LIFECYCLE_H
#include "agent.h"
#include <sqlite3.h>
#define LA_REMOVAL_RECEIPTS 128u
#define LA_RETENTION_SESSION_LIMIT 8192u
typedef struct {
  void *context;
  /* Check or remove only a verified dead, single-pane managed terminal. */
  int (*terminal)(void *, const char *session, const char *pane, bool apply, la_error *);
  /* Optional observation/fault qualification at durable lifecycle frontiers. */
  void (*checkpoint)(void *, const char *phase);
} la_removal_hooks;
/* Short namespace admission guard; never held for the life of a running owner. */
int la_lifecycle_guard(const char *root, bool exclusive, la_error *);
int la_lifecycle_openable(const char *root, const char *session, la_error *);
json_object *la_removal_targets(sqlite3 *, const char *workspace, la_error *);
json_object *la_removal_jobs(sqlite3 *, const char *workspace, la_error *);
json_object *la_session_remove(const char *root, sqlite3 *, const char *workspace,
                                const char *session, const la_removal_hooks *, la_error *);
json_object *la_retention_policy(const char *root, sqlite3 *, const char *workspace,
                                  bool update, unsigned days, unsigned keep, la_error *);
json_object *la_retention(const char *root, sqlite3 *, const char *workspace,
                           bool apply, const la_removal_hooks *, la_error *);
#endif
