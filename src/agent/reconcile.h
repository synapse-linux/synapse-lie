/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_RECONCILE_H
#define LIE_AGENT_RECONCILE_H
#include "agent.h"
#define LA_RECONCILE_LIMIT 8192u
/* Operator reports are data, not commands or proof of an external effect.
 * No decision authorizes redispatch of the original operation. */
int la_reconcile_validate(json_object *, const char *session, la_error *);
json_object *la_reconcile_read(const char *path, const char *session, la_error *);
#endif
