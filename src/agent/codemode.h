/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_CODEMODE_H
#define LIE_AGENT_CODEMODE_H
#include "tools.h"
typedef struct la_codemode la_codemode;
int la_codemode_open(la_codemode **, const char *profile, const char *workspace,
                       int guard_fd, la_tick, void *, la_error *);
bool la_codemode_ready(const la_codemode *);
bool la_codemode_root_only(const la_codemode *);
unsigned la_codemode_timeout(const la_codemode *);
int la_codemode_validate(la_codemode *, json_object *, la_error *);
json_object *la_codemode_catalog(la_codemode *, la_error *);
json_object *la_codemode_identity(la_codemode *, la_error *);
/* The registry owns this complete tool projection. Every nested call still
 * crosses context.sdk_dispatch, with the common C policy and effect graph. */
json_object *la_codemode_execute(la_codemode *, const la_tool_context *, json_object *arguments,
                                  json_object *catalog, la_error *);
/* 0 clean retirement, -1 retired with error, 1 resources/lease still owned. */
int la_codemode_close(la_codemode **, la_store *, la_tick, void *, la_error *);
#endif
