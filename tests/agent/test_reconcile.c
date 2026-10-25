/* SPDX-License-Identifier: MIT */
/* Private CPU journals and owned child commands only; no inference. */
#include "store.h"
#include "session.h"
#include "tools.h"
#include "reconcile.h"
#include <assert.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static json_object *field(json_object *o, const char *key) {
  json_object *value = NULL; json_object_object_get_ex(o, key, &value); return value;
}
static json_object *parse(const char *wire) {
  la_error e = {{0}}; json_object *o = la_json(wire, strlen(wire), &e); assert(o); return o;
}
static int remove_owned(const char *path, const struct stat *st, int type, struct FTW *where) {
  (void)st; (void)type; (void)where; return remove(path);
}
static void prepare_turn(la_store *s, unsigned count, const char *arguments, char operations[3][LA_ID_BYTES]) {
  la_error e = {{0}}; char run[LA_ID_BYTES]; assert(!la_id(run, &e));
  json_object *turn = parse("{\"role\":\"assistant\",\"content\":null}");
  json_object *calls = json_object_new_array();
  for (unsigned i = 0; i < count; ++i) {
    char id[32]; snprintf(id, sizeof(id), "fixture_call_%u", i);
    json_object *call = json_object_new_object(), *function = json_object_new_object();
    json_object_object_add(call, "id", json_object_new_string(id));
    json_object_object_add(call, "type", json_object_new_string("function"));
    json_object_object_add(function, "name", json_object_new_string("run_command"));
    json_object_object_add(function, "arguments", json_object_new_string(arguments));
    json_object_object_add(call, "function", function); json_object_array_add(calls, call);
  }
  json_object_object_add(turn, "tool_calls", calls);
  assert(!la_store_turn(s, run, turn, &e)); json_object_put(turn);
  json_object *pending = la_effect_pending(s, &e); assert(pending && json_object_array_length(pending) == count);
  for (unsigned i = 0; i < count; ++i) strcpy(operations[i], la_string(json_object_array_get_idx(pending, i), "operation"));
  json_object_put(pending);
}
static json_object *report(const char *id, const char *operation, const char *decision) {
  json_object *o = parse("{\"schema\":1,\"note\":\"Operator checked the temporary fixture.\"}");
  json_object_object_add(o, "session", json_object_new_string(id));
  json_object_object_add(o, "operation", json_object_new_string(operation));
  json_object_object_add(o, "decision", json_object_new_string(decision));
  if (!strcmp(decision, "observed")) json_object_object_add(o, "result", parse("{\"exit_code\":7}"));
  return o;
}
static const char *effect_state(la_store *s, const char *operation, char state[32]) {
  la_error e = {{0}}; json_object *rows = la_effect_inspect(s, operation, &e); assert(rows && json_object_array_length(rows) == 1);
  snprintf(state, 32, "%s", la_string(json_object_array_get_idx(rows, 0), "state")); json_object_put(rows); return state;
}
static unsigned event_count(la_store *s) {
  sqlite3_stmt *q = NULL;
  assert(sqlite3_prepare_v2(s->db, "SELECT count(*) FROM events WHERE kind='effect.reconciled'", -1, &q, NULL) == SQLITE_OK);
  assert(sqlite3_step(q) == SQLITE_ROW); unsigned n = (unsigned)sqlite3_column_int(q, 0); sqlite3_finalize(q); return n;
}
static void file_reports(const char *root, const char *id, const char *operation) {
  char path[LA_PATH_LIMIT], link[LA_PATH_LIMIT]; la_error e = {{0}};
  assert(!la_join(path, root, "report.json", &e) && !la_join(link, root, "report-link", &e));
  json_object *o = report(id, operation, "observed");
  FILE *f = fopen(path, "w"); assert(f); assert(fputs(json_object_to_json_string_ext(o, JSON_C_TO_STRING_PLAIN), f) >= 0); assert(!fclose(f));
  json_object *read = la_reconcile_read(path, id, &e); assert(read); json_object_put(read);
  assert(!symlink(path, link)); assert(!la_reconcile_read(link, id, &e)); assert(!unlink(link));
  assert(!mkfifo(link, 0600)); assert(!la_reconcile_read(link, id, &e)); assert(!unlink(link));
  json_object_object_add(o, "force", json_object_new_boolean(true)); assert(la_reconcile_validate(o, id, &e)); json_object_object_del(o, "force");
  json_object_object_add(field(o, "result"), "outcome_unknown", json_object_new_boolean(true)); assert(la_reconcile_validate(o, id, &e));
  json_object_put(o);
  f = fopen(path, "w"); assert(f); assert(fputs("{\"schema\":1,\"schema\":1}", f) >= 0 && !fclose(f));
  assert(!la_reconcile_read(path, id, &e));
  f = fopen(path, "w"); assert(f);
  for (unsigned i = 0; i <= LA_RECONCILE_LIMIT; ++i) assert(fputc(' ', f) != EOF);
  assert(!fclose(f) && !la_reconcile_read(path, id, &e));
}

static int seed(const char *root, const char *workspace_root, const char *endpoint) {
  la_error e = {{0}}; sqlite3 *index = NULL; char workspace[LA_ID_BYTES], id[LA_ID_BYTES], operations[3][LA_ID_BYTES];
  assert(!la_index_open(root, &index, &e) && !la_workspace(index, workspace_root, workspace, &e));
  assert(!la_session_create(root, index, workspace, "Interrupted fixture", workspace_root, id, &e)); sqlite3_close(index);
  la_store s; assert(!la_store_open(&s, root, id, &e));
  la_run_options options = {.workspace = workspace_root, .endpoint = endpoint, .model = "fixture", .api_key_env = "LIE_API_KEY", .max_tokens = 128, .max_turns = 4};
  assert(!la_session_profile(&s, &options, false, &e));
  if (getenv("LIE_AGENT_RECONCILE_SEED_APPROVED")) {
    json_object *config = la_store_metadata_get(&s, "config", &e); assert(config);
    json_object_object_add(config, "autostart", json_object_new_boolean(true));
    json_object_object_add(config, "initial_allow_command", json_object_new_boolean(true));
    assert(!la_store_metadata_set(&s, "config", config, &e)); json_object_put(config);
  }
  json_object *user = parse("{\"role\":\"user\",\"content\":\"Recover the interrupted fixture\"}");
  assert(!la_store_event(&s, "message", NULL, user, &e)); json_object_put(user);
  const char *wire = "{\"argv\":[\"/bin/sh\",\"-c\",\"printf 'executed\\n' >> counter.txt\"],\"timeout_ms\":1000}";
  prepare_turn(&s, 1, wire, operations);
  assert(!la_effect_dispatch(&s, operations[0], &e));
  la_tool_context context = {.workspace = workspace_root};
  json_object *arguments = parse(wire), *result = la_tool_execute(&context, "run_command", arguments, &e);
  assert(result && json_object_get_int(field(result, "exit_code")) == 0);
  printf("{\"session\":\"%s\",\"operation\":\"%s\"}\n", id, operations[0]); fflush(stdout);
  /* Deliberately lose the result before its durable frontier, after the child
   * command retired. Crash evidence, not an allocation/leak qualification. */
  _exit(0);
}

int main(int argc, char **argv) {
  if (argc == 5 && !strcmp(argv[1], "--seed")) return seed(argv[2], argv[3], argv[4]);
  assert(argc == 1);
  char root[] = "/tmp/lie-agent-reconcile-XXXXXX"; assert(mkdtemp(root));
  la_error e = {{0}}; sqlite3 *index = NULL; char workspace[LA_ID_BYTES], id[LA_ID_BYTES], peer_id[LA_ID_BYTES];
  assert(!la_index_open(root, &index, &e) && !la_workspace(index, "/tmp/reconcile-workspace", workspace, &e));
  assert(!la_session_create(root, index, workspace, "Unknown operation", "/tmp/reconcile-workspace", id, &e));
  assert(!la_session_create(root, index, workspace, "Peer", "/tmp/reconcile-workspace", peer_id, &e));
  sqlite3_close(index);
  la_store s, peer; assert(!la_store_open(&s, root, id, &e) && !la_store_open(&peer, root, peer_id, &e));
  char operations[3][LA_ID_BYTES], peer_operations[3][LA_ID_BYTES], state[32];
  prepare_turn(&s, 3, "{\"argv\":[\"/bin/true\"]}", operations);
  prepare_turn(&peer, 1, "{\"argv\":[\"/bin/true\"]}", peer_operations);
  assert(!la_effect_dispatch(&s, operations[0], &e) && !la_effect_recover(&s, &e));
  assert(la_effect_dispatch(&peer, peer_operations[0], &e));
  json_object *view = la_session_effects(root, id, NULL, &e); assert(view && json_object_array_length(view) == 3); json_object_put(view);
  json_object *receipt = NULL, *resolution = report(peer_id, operations[0], "observed");
  assert(la_effect_reconcile(&s, resolution, &receipt, &e) && !receipt); json_object_put(resolution);
  resolution = report(id, operations[1], "not_applied"); assert(la_effect_reconcile(&s, resolution, &receipt, &e)); json_object_put(resolution);
  resolution = report(id, operations[0], "observed"); file_reports(root, id, operations[0]);
  /* Fail at the last journal insertion, after the proposed row/latch/message
   * changes. The entire session + workspace transaction must roll back. */
  assert(sqlite3_exec(s.db, "CREATE TEMP TRIGGER reject_resolution BEFORE INSERT ON events WHEN NEW.kind='effect.reconciled' BEGIN SELECT RAISE(ABORT,'fixture audit failure'); END", NULL, NULL, NULL) == SQLITE_OK);
  assert(la_effect_reconcile(&s, resolution, &receipt, &e) && !receipt);
  assert(!strcmp(effect_state(&s, operations[0], state), "outcome_unknown"));
  assert(event_count(&s) == 0 && la_effect_dispatch(&peer, peer_operations[0], &e));
  view = la_store_history(&s, &e); assert(view && json_object_array_length(view) == 1); json_object_put(view);
  assert(sqlite3_exec(s.db, "DROP TRIGGER reject_resolution", NULL, NULL, NULL) == SQLITE_OK);
  /* A mismatched ownership record must not clear somebody else's latch or
   * leave a completed row after its own resolution is refused. */
  sqlite3_stmt *change = NULL;
  assert(sqlite3_prepare_v2(s.db, "UPDATE workspace_index.effect_latches SET session=?", -1, &change, NULL) == SQLITE_OK);
  sqlite3_bind_text(change, 1, peer_id, -1, SQLITE_STATIC); assert(sqlite3_step(change) == SQLITE_DONE); sqlite3_finalize(change);
  assert(la_effect_reconcile(&s, resolution, &receipt, &e) && !receipt);
  assert(!strcmp(effect_state(&s, operations[0], state), "outcome_unknown") && event_count(&s) == 0);
  assert(la_effect_dispatch(&peer, peer_operations[0], &e));
  assert(sqlite3_prepare_v2(s.db, "UPDATE workspace_index.effect_latches SET session=?", -1, &change, NULL) == SQLITE_OK);
  sqlite3_bind_text(change, 1, id, -1, SQLITE_STATIC); assert(sqlite3_step(change) == SQLITE_DONE); sqlite3_finalize(change);
  assert(!la_effect_reconcile(&s, resolution, &receipt, &e) && receipt); json_object_put(receipt); receipt = NULL;
  assert(event_count(&s) == 1 && !strcmp(effect_state(&s, operations[0], state), "completed"));
  assert(la_effect_reconcile(&s, resolution, &receipt, &e) && !receipt && event_count(&s) == 1); json_object_put(resolution);
  assert(!la_effect_dispatch(&peer, peer_operations[0], &e));
  json_object *result = parse("{\"fixture\":true}"); assert(!la_effect_complete(&peer, peer_operations[0], result, &e)); json_object_put(result);
  for (unsigned i = 1; i < 3; ++i) {
    assert(!la_effect_dispatch(&s, operations[i], &e) && !la_effect_recover(&s, &e));
    resolution = report(id, operations[i], i == 1 ? "not_applied" : "accept_unknown");
    assert(!la_effect_reconcile(&s, resolution, &receipt, &e)); json_object_put(receipt); json_object_put(resolution);
    view = la_effect_inspect(&s, operations[i], &e); assert(view);
    result = field(json_object_array_get_idx(view, 0), "result");
    assert(json_object_get_boolean(field(result, "outcome_unknown")) == (i == 2));
    assert(!json_object_get_boolean(field(result, "execution_replayed"))); json_object_put(view);
  }
  assert(event_count(&s) == 3);
  view = la_store_history(&s, &e); assert(view && json_object_array_length(view) == 4);
  json_object *tool = json_object_array_get_idx(view, 1); assert(!strcmp(la_string(tool, "tool_call_id"), "fixture_call_0"));
  assert(strstr(la_string(tool, "content"), "operator_reconciliation")); json_object_put(view);
  view = la_effect_pending(&s, &e); assert(view && !json_object_array_length(view)); json_object_put(view);
  la_store_close(&s); la_store_close(&peer);
  assert(!nftw(root, remove_owned, 16, FTW_DEPTH | FTW_PHYS));
  puts("Operator reconciliation: bound identities, atomic rollback, correlated results, latch release, all decisions and bounded files passed (CPU).");
  return 0;
}
