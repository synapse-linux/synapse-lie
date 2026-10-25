/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_STORE_H
#define LIE_AGENT_STORE_H
#include "agent.h"
#include "quota.h"
#include <sqlite3.h>

typedef struct {
  sqlite3 *db;
  int lock_fd;
  unsigned journal_version;
  la_quota quota;
  bool storage_blocked;
  char root[LA_PATH_LIMIT];
  char id[LA_ID_BYTES];
  /* Verified prefix cache is private to this exclusive writer incarnation.
   * Original message APIs append only; a new owner rechecks source hashes. */
  json_object *context_cache;
} la_store;

int la_index_open(const char *root, sqlite3 **, la_error *);
int la_workspace(sqlite3 *, const char *canonical_root, char id[LA_ID_BYTES], la_error *);
int la_session_create(const char *root, sqlite3 *index, const char *workspace,
                      const char *name, const char *cwd, char id[LA_ID_BYTES], la_error *);
json_object *la_sessions(sqlite3 *, const char *workspace, la_error *);
json_object *la_session_info(sqlite3 *, const char *id, la_error *);
int la_store_open(la_store *, const char *root, const char *id, la_error *);
int la_store_readonly(la_store *, const char *root, const char *id, la_error *);
void la_store_close(la_store *);
int la_store_capacity(la_store *, uint64_t payload_bytes, uint64_t blob_bytes, la_error *);
int la_store_state(la_store *, const char *state, const char *nonce, la_error *);
json_object *la_store_snapshot(la_store *, la_error *);
int la_store_metadata_set(la_store *, const char *key, json_object *, la_error *);
json_object *la_store_metadata_get(la_store *, const char *key, la_error *);
json_object *la_session_read(const char *root, const char *id, const char *key, la_error *);
/* 1 held, 0 no owner, -1 cannot establish ownership. Never steals a lock. */
int la_session_owned(const char *root, const char *id, la_error *);
int la_store_event(la_store *, const char *kind, const char *run,
                   json_object *borrowed_data, la_error *);
int la_store_publish(la_store *, const char *kind, const char *run,
                     json_object *borrowed_data, bool jsonl, la_error *);
json_object *la_store_history(la_store *, la_error *);
int la_store_turn(la_store *, const char *run, json_object *message, la_error *);
int la_store_turn_instructions(la_store *, const char *run, json_object *message,
                                const char *instructions_sha256, la_error *);
/* Atomically retain the original assistant turn and C-validated, transformed
 * intents with their immutable registration identities. Hooks run once before
 * this frontier, never again when approval resumes a prepared intent. */
int la_store_turn_registered(la_store *, const char *run, json_object *message,
                              const char *instructions_sha256, json_object *intents, la_error *);
/* Complete a core-rejected proposal without dispatching it or touching a
 * different operation's workspace latch. Result/message commit together. */
int la_effect_reject_prepared(la_store *, const char *operation, const char *run,
                               json_object *result, json_object *message, la_error *);
int la_effect_prepare(la_store *, const char *operation, const char *run,
                      json_object *arguments, la_error *);
#define LA_EFFECT_DEPTH_LIMIT 8u
#define LA_EFFECT_CHILD_LIMIT 64u
/* Relationships are C-owned relational data, never inferred from JSON intent.
 * Preparation requires a dispatched ancestry and its root's workspace latch.
 * At most 64 descendants and depth 8 are admitted under a single root. */
int la_effect_prepare_child(la_store *, const char *operation, const char *parent,
                            const char *run, json_object *arguments, la_error *);
/* Schema-3 callback groups are classified by a C-owned relational table,
 * never by plugin/model JSON. A NULL parent creates a non-model root. observed
 * optionally links a completed tool whose result the callback cannot change. */
int la_effect_callback_prepare(la_store *, const char *operation, const char *parent,
                               const char *run, const char *origin, const char *callback,
                               const char *observed, json_object *details, la_error *);
int la_effect_callback_result(la_store *, const char *operation, json_object *result, la_error *);
int la_effect_callback_abort(la_store *, const char *operation, json_object *result, la_error *);
json_object *la_effect_relation(la_store *, const char *operation, la_error *);
/* Post-tool views are data annotations. The observed result must already be
 * committed and is never changed. A bounded durable queue flushes only after
 * every pending model-tool bundle has settled, preserving message correlation. */
#define LA_TOOL_VIEW_ITEMS 1024u
#define LA_TOOL_VIEW_BYTES 131072u
int la_store_tool_view(la_store *, const char *operation, json_object *observed, json_object *view, la_error *);
int la_store_tool_views_flush(la_store *, const char *run, la_error *);
/* Publish as above and optionally return the newly committed annotation for
 * the current request projection. NULL output means the queue was empty. */
int la_store_tool_views_publish(la_store *, const char *run, json_object **published, la_error *);
/* Child results/audits/artifact references commit together without generating
 * model tool messages or releasing the root latch. Parents settle bottom-up. */
int la_effect_child_result(la_store *, const char *operation, const char *run,
                           json_object *result, json_object *artifact, la_error *);
int la_effect_child_reject(la_store *, const char *operation, const char *run,
                           json_object *result, la_error *);
int la_effect_dispatch(la_store *, const char *operation, la_error *);
int la_effect_complete(la_store *, const char *operation, json_object *result, la_error *);
int la_effect_result_message(la_store *, const char *operation, const char *run,
                             json_object *result, json_object *message, la_error *);
int la_effect_result_artifact(la_store *, const char *operation, const char *run,
                               json_object *result, json_object *message, json_object *artifact, la_error *);
int la_effect_recover(la_store *, la_error *);
json_object *la_effect_pending(la_store *, la_error *);
/* Read-only inspection never acquires the session writer. An operation ID
 * selects a completed or pending operation; NULL selects all pending ones. */
json_object *la_session_effects(const char *root, const char *id, const char *operation, la_error *);
json_object *la_effect_inspect(la_store *, const char *operation, la_error *);
/* Atomically settle an outcome_unknown leaf from an explicit operator report.
 * Children append only audit/result; only a root adds its model tool message
 * and releases the workspace latch. No original execution is repeated. */
int la_effect_reconcile(la_store *, json_object *report, json_object **receipt, la_error *);

#endif
