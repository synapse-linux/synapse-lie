/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_EXTENSIONS_H
#define LIE_AGENT_EXTENSIONS_H
#include "tools.h"
#include "runner.h"
typedef struct la_extensions la_extensions;
typedef int (*la_extension_validate)(void *, const char *, json_object *, la_effect_class *, la_error *);
/* A run may borrow the common registry validator for before_tool projections.
 * Clear it before that registry view expires; standalone hosts keep the default. */
void la_extensions_validator(la_extensions *, la_extension_validate, void *);
/* Explicit trusted profile; never discovered from project files automatically.
 * Failed open may retain an owned handle which must be closed before exit. */
int la_extensions_open(la_extensions **, const char *profile, const char *workspace,
                       int guard_fd, la_tick, void *, la_error *);
bool la_extensions_ready(const la_extensions *);
unsigned la_extensions_timeout(la_extensions *, const char *tool);
json_object *la_extensions_catalog(la_extensions *, la_error *);
int la_extensions_validate(la_extensions *, const char *, json_object *, la_effect_class *, la_error *);
json_object *la_extensions_identity(la_extensions *, const char *, la_error *);
/* A proposal is {name,arguments}. Hooks run in profile order and every returned
 * proposal is validated again by C; the caller applies policy afterwards. */
json_object *la_extensions_before_tool(la_extensions *, la_store *, const char *run,
                                        json_object *proposal, la_tick, void *, la_error *);
/* A run borrows this C invoker for managed callback SDK scopes. It is cleared
 * before the run context expires. Session/cleanup never receive the invoker. */
typedef struct {
  la_runner *runner;
  const char *id, *origin, *run, *kind, *operation;
  json_object *parameters, *identity;
  unsigned timeout_ms;
  la_tick progress;
  void *progress_context;
} la_extension_callback;
typedef json_object *(*la_extension_invoke)(void *, const la_extension_callback *, la_error *);
void la_extensions_callbacks(la_extensions *, la_extension_invoke, void *);
/* C retains authoritative requests, observed effect results and budgets. */
bool la_extensions_has_hook(la_extensions *, const char *);
bool la_extensions_hook_fits(la_extensions *, const char *hook, json_object *value, size_t *bytes);
json_object *la_extensions_hook(la_extensions *, la_store *, const char *run, const char *hook,
                                 json_object *value, la_tick, void *, la_error *);
json_object *la_extensions_contributions(la_extensions *, la_store *, const char *run,
                                          const char *kind, la_tick, void *, la_error *);
int la_extensions_session(la_extensions *, la_store *, const char *run, json_object *event,
                           la_tick, void *, la_error *);
int la_extensions_start(la_extensions *, la_store *, const char *run, const char *nonce,
                         la_tick, void *, la_error *);
json_object *la_extensions_execute(la_extensions *, const la_tool_context *, const char *, json_object *, la_error *);
/* 0 all retired cleanly, -1 all retired with an error, 1 still owns resources. */
int la_extensions_close(la_extensions **, la_tick, void *, la_error *);
#endif
