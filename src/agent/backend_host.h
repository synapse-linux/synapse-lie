/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_BACKEND_HOST_H
#define LIE_AGENT_BACKEND_HOST_H
#include "run.h"
typedef struct la_backend_host la_backend_host;
/* Compile-time adapter identity. Persisted schema-1 profiles retain "http". */
const char *la_backend_build(void);
int la_backend_match(const char *saved_backend, la_error *);
bool la_backend_is_native(const la_run_options *);
/* Configuration checks only: no model/device work. */
int la_backend_validate(const la_run_options *, la_error *);
/* Native only. On failure *out may own a core that still requires shutdown.
 * Binding keeps ops and operation IDs alive across independent agent runs. */
int la_host_open(la_backend_host **out, const char *state_root, la_run_options *, la_error *);
json_object *la_host_status(la_backend_host *);
/* Nonblocking: 0 retired cleanly, -1 retired with error, 1 pending, 2 retained
 * resources awaiting explicit retry. Never destroys a live/blocked core.
 * A true retry authorizes at most one owner-thread release attempt. */
int la_host_shutdown(la_backend_host *, bool retry, la_error *);
/* Refuses a live core, adapter or lease. */
int la_host_destroy(la_backend_host *);
#endif
