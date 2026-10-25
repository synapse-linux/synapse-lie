/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_TOOLS_H
#define LIE_AGENT_TOOLS_H
#include "agent.h"
#include "process.h"
#include "store.h"
#include "runner.h"
typedef enum { LA_EFFECT_READ, LA_EFFECT_WRITE, LA_EFFECT_COMMAND } la_effect_class;
typedef struct {
  const char *workspace;
  la_tick tick;
  void *tick_context;
  la_store *store;
  la_runner_dispatch sdk_dispatch;
  void *sdk_context;
  int64_t deadline_ms;
} la_tool_context;
json_object *la_tool_catalog(la_error *);
int la_tool_validate(const char *name, json_object *arguments, bool *effect, la_error *);
json_object *la_tool_execute(const la_tool_context *, const char *name, json_object *arguments, la_error *);
#endif
