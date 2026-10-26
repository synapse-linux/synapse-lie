/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_RUN_H
#define LIE_AGENT_RUN_H
#include "store.h"
#include "process.h"
#include "lie/agent/backend.h"
typedef struct la_extensions la_extensions;
typedef struct la_mcp_registry la_mcp_registry;
typedef struct la_codemode la_codemode;
typedef struct la_discovery_choice la_discovery_choice;
typedef struct {
  const char *workspace, *endpoint, *model, *api_key_env, *prompt;
  const char *api_key, *owner_nonce;
  bool allow_write, allow_command, jsonl;
  unsigned max_turns, max_tokens;
  la_tick tick;
  void *tick_context;
  void (*state_changed)(void *, const char *state);
  /* Optional session-owned transport. The host keeps it and its monotonically
   * increasing operation counter alive across runs; la_run never closes it.
   * Native fixtures must explicitly identify themselves and leave the real
   * inference claim false. Only a REMOTE build can construct an HTTP transport
   * when this field is absent. NATIVE requires the session-owned LIE host. */
  lie_agent_backend_ops *backend;
  const char *backend_name;
  uint64_t *operation_counter;
  bool native_inference;
  const char *backend_type, *model_path; /* backend_type validates persisted identity only. */
  unsigned context_tokens, prefill_chunk;
  const char *instruction_cwd;
  uint64_t max_total_tokens;
  bool auto_compact, compact_only;
  const char *plugins_profile;
  la_extensions *extensions;
  const char *codemode_profile;
  la_codemode *codemode;
  const char *mcp_profile;
  la_mcp_registry *mcp;
  const char *mcp_context_file;
  json_object *mcp_context_selection; /* Borrowed one-invocation selection. */
  const la_discovery_choice *discovery; /* Borrowed copied, pinned connection. */
  bool discovery_fresh;
  bool observe;
  unsigned observer_port;
} la_run_options;
/* Foreground run: 0 success, 1 failure, 3 needs approval/reconciliation/context
 * or storage repair, 130 cancelled. Interactive tmux wraps this loop. */
int la_run(la_store *, const la_run_options *, la_error *);
#endif
