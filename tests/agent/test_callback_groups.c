/* SPDX-License-Identifier: MIT */
/* CPU journal semantics and real writer exits; no plugin dispatch or inference. */
#include "store.h"
#include "process.h"
#include <assert.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static la_error error;
static json_object *parse(const char *s) { json_object *o = la_json(s, strlen(s), &error); assert(o); return o; }
static json_object *field(json_object *o, const char *k) { json_object *v = NULL; json_object_object_get_ex(o, k, &v); return v; }
static void sql(sqlite3 *db, const char *s) { assert(sqlite3_exec(db, s, NULL, NULL, NULL) == SQLITE_OK); }
static int scalar(sqlite3 *db, const char *s) {
  sqlite3_stmt *q = NULL; assert(sqlite3_prepare_v2(db, s, -1, &q, NULL) == SQLITE_OK);
  assert(sqlite3_step(q) == SQLITE_ROW); int n = sqlite3_column_int(q, 0); sqlite3_finalize(q); return n;
}
static void identity(char out[LA_ID_BYTES]) { assert(!la_id(out, &error)); }
static json_object *intent(void) { return parse("{\"name\":\"run_command\",\"call_id\":\"cpu_call\",\"arguments\":{}}"); }
static void state(la_store *s, const char *op, const char *expected) {
  json_object *a = la_effect_inspect(s, op, &error); assert(a && json_object_array_length(a) == 1);
  assert(!strcmp(la_string(json_object_array_get_idx(a, 0), "state"), expected)); json_object_put(a);
}
static void relation(la_store *s, const char *op, const char *kind, const char *root_kind, unsigned depth, const char *observed) {
  json_object *o = la_effect_relation(s, op, &error); assert(o);
  assert(!strcmp(la_string(o, "kind"), kind) && !strcmp(la_string(o, "root_kind"), root_kind));
  assert(json_object_get_int(field(o, "depth")) == (int)depth);
  if (!strcmp(kind, "callback")) {
    json_object *c = field(o, "callback"); assert(!strcmp(la_string(c, "origin"), "fixture-plugin"));
    assert(observed ? !strcmp(la_string(c, "observed"), observed) : !field(c, "observed"));
  } else assert(!field(o, "callback"));
  json_object_put(o);
}
static int group(la_store *s, const char *op, const char *parent, const char *run, const char *observed) {
  json_object *details = parse("{\"cpu_fixture\":true}");
  int rc = la_effect_callback_prepare(s, op, parent, run, "fixture-plugin", "after_tool", observed, details, &error);
  json_object_put(details); return rc;
}
static int reconcile(la_store *s, const char *op) {
  json_object *report = parse("{\"schema\":1,\"decision\":\"accept_unknown\",\"note\":\"CPU fixture inspected the tree.\"}"), *receipt = NULL;
  json_object_object_add(report, "session", json_object_new_string(s->id));
  json_object_object_add(report, "operation", json_object_new_string(op));
  int rc = la_effect_reconcile(s, report, &receipt, &error);
  if (!rc) assert(receipt && !json_object_get_boolean(field(receipt, "execution_replayed")));
  json_object_put(receipt); json_object_put(report); return rc;
}
static int remove_owned(const char *path, const struct stat *st, int type, struct FTW *where) {
  (void)st; (void)type; (void)where; return remove(path);
}
static void crash(sqlite3_context *context, int argc, sqlite3_value **argv) {
  (void)context; assert(argc == 1); _exit(sqlite3_value_int(argv[0]));
}
static void crash_trigger(sqlite3 *db, const char *kind, int code) {
  assert(sqlite3_create_function(db, "owned_exit", 1, SQLITE_UTF8, NULL, crash, NULL, NULL) == SQLITE_OK);
  char text[300]; snprintf(text, sizeof(text),
    "CREATE TEMP TRIGGER owned_crash BEFORE INSERT ON events WHEN NEW.kind='%s' BEGIN SELECT owned_exit(%d); END;", kind, code);
  sql(db, text);
}
static void wait_exit(pid_t child, int code) { int status; assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == code); }

int main(int argc, char **argv) {
  assert(argc == 1 || argc == 2);
  char root[] = "/tmp/lie-agent-callback-groups-XXXXXX"; assert(mkdtemp(root));
  sqlite3 *index = NULL; assert(!la_index_open(root, &index, &error));
  char workspace[LA_ID_BYTES], id[LA_ID_BYTES], other[LA_ID_BYTES];
  assert(!la_workspace(index, root, workspace, &error));
  assert(!la_session_create(root, index, workspace, "callbacks", root, id, &error));
  assert(!la_session_create(root, index, workspace, "peer", root, other, &error));
  la_store s, peer; assert(!la_store_open(&s, root, id, &error)); assert(!la_store_open(&peer, root, other, &error));
  assert(s.journal_version == 3 && scalar(index, "PRAGMA user_version") == 1);
  char run[LA_ID_BYTES], op[LA_ID_BYTES], nested[LA_ID_BYTES], leaf[LA_ID_BYTES], observed[LA_ID_BYTES], competitor[LA_ID_BYTES];
  identity(run); identity(op); identity(competitor);
  json_object *args = intent(), *result = parse("{\"observed\":true}"), *message = parse("{\"role\":\"tool\",\"tool_call_id\":\"cpu_call\",\"content\":\"{}\"}");
  assert(!la_effect_prepare(&peer, competitor, run, args, &error));
  assert(!group(&s, op, NULL, run, NULL)); relation(&s, op, "callback", "callback", 0, NULL);
  assert(la_effect_reject_prepared(&s, op, run, result, message, &error)); state(&s, op, "prepared");
  assert(!la_effect_dispatch(&s, op, &error));
  assert(la_effect_dispatch(&peer, competitor, &error));
  identity(nested); assert(!group(&s, nested, op, run, NULL)); assert(!la_effect_dispatch(&s, nested, &error));
  relation(&s, nested, "callback", "callback", 1, NULL);
  identity(leaf); assert(!la_effect_prepare_child(&s, leaf, nested, run, args, &error)); assert(!la_effect_dispatch(&s, leaf, &error));
  relation(&s, leaf, "tool", "callback", 2, NULL);
  assert(la_effect_callback_result(&s, nested, result, &error));
  assert(la_effect_callback_result(&s, leaf, result, &error));
  assert(!la_effect_child_result(&s, leaf, run, result, NULL, &error));
  assert(!la_effect_callback_result(&s, nested, result, &error));
  assert(la_effect_result_message(&s, op, run, result, message, &error));
  state(&s, op, "dispatched"); assert(scalar(index, "SELECT count(*) FROM effect_latches") == 1);
  sql(s.db, "CREATE TRIGGER fail_result BEFORE INSERT ON events WHEN NEW.kind='extension.effect.result' BEGIN SELECT RAISE(ABORT,'owned fault'); END;");
  assert(la_effect_callback_result(&s, op, result, &error)); state(&s, op, "dispatched");
  assert(scalar(index, "SELECT count(*) FROM effect_latches") == 1); sql(s.db, "DROP TRIGGER fail_result;");
  assert(!la_effect_callback_result(&s, op, result, &error));
  assert(scalar(s.db, "SELECT count(*) FROM events WHERE kind='message'") == 0);
  assert(!la_effect_dispatch(&peer, competitor, &error)); assert(!la_effect_complete(&peer, competitor, result, &error));

  // Callback children under a model root retain its eventual tool correlation.
  identity(op); assert(!la_effect_prepare(&s, op, run, args, &error)); assert(!la_effect_dispatch(&s, op, &error));
  identity(nested); assert(!group(&s, nested, op, run, NULL)); assert(!la_effect_dispatch(&s, nested, &error));
  relation(&s, nested, "callback", "tool", 1, NULL);
  assert(!la_effect_recover(&s, &error)); assert(reconcile(&s, op)); assert(!reconcile(&s, nested));
  assert(scalar(s.db, "SELECT count(*) FROM events WHERE kind='message'") == 0);
  assert(scalar(index, "SELECT count(*) FROM effect_latches") == 1); assert(!reconcile(&s, op));
  assert(scalar(s.db, "SELECT count(*) FROM events WHERE kind='message'") == 1);

  // Aborting an unexecuted root cannot release another session's ownership.
  identity(competitor); assert(!la_effect_prepare(&peer, competitor, run, args, &error)); assert(!la_effect_dispatch(&peer, competitor, &error));
  identity(op); assert(!group(&s, op, NULL, run, NULL)); assert(!la_effect_callback_abort(&s, op, result, &error));
  assert(scalar(index, "SELECT count(*) FROM effect_latches") == 1);
  assert(!la_effect_complete(&peer, competitor, result, &error));

  // C-owned identity overrides JSON claims. A forged callback remains a tool.
  identity(op); json_object_object_add(args, "kind", json_object_new_string("callback"));
  assert(!la_effect_prepare(&s, op, run, args, &error)); relation(&s, op, "tool", "tool", 0, NULL);
  assert(la_effect_callback_result(&s, op, result, &error));
  assert(!la_effect_dispatch(&s, op, &error)); assert(!la_effect_recover(&s, &error)); assert(!reconcile(&s, op));
  assert(scalar(s.db, "SELECT count(*) FROM events WHERE kind='message'") == 2);

  // An after-tool group can only observe a completed same-run actual tool.
  identity(observed); assert(!la_effect_prepare(&s, observed, run, args, &error));
  identity(op); int before = scalar(s.db, "SELECT count(*) FROM effects");
  assert(group(&s, op, NULL, run, observed)); assert(scalar(s.db, "SELECT count(*) FROM effects") == before);
  assert(!la_effect_dispatch(&s, observed, &error)); assert(!la_effect_complete(&s, observed, result, &error));
  char other_run[LA_ID_BYTES]; identity(other_run);
  assert(group(&s, op, NULL, other_run, observed)); assert(group(&s, op, NULL, run, competitor));
  assert(!group(&s, op, NULL, run, observed)); relation(&s, op, "callback", "callback", 0, observed);
  assert(!la_effect_dispatch(&s, op, &error));
  identity(nested); assert(!group(&s, nested, op, run, observed)); assert(!la_effect_dispatch(&s, nested, &error));
  identity(leaf); assert(!la_effect_prepare_child(&s, leaf, nested, run, args, &error)); assert(!la_effect_dispatch(&s, leaf, &error));
  char prepared[LA_ID_BYTES]; identity(prepared); assert(!group(&s, prepared, nested, run, observed));
  assert(!la_effect_recover(&s, &error)); state(&s, op, "outcome_unknown"); state(&s, nested, "outcome_unknown");
  state(&s, leaf, "outcome_unknown"); state(&s, prepared, "completed");
  assert(reconcile(&s, op) && reconcile(&s, nested));
  assert(!reconcile(&s, leaf)); assert(scalar(index, "SELECT count(*) FROM effect_latches") == 1);
  assert(!reconcile(&s, nested)); assert(scalar(index, "SELECT count(*) FROM effect_latches") == 1);
  assert(!reconcile(&s, op)); assert(scalar(index, "SELECT count(*) FROM effect_latches") == 0);
  assert(scalar(s.db, "SELECT count(*) FROM events WHERE kind='message'") == 2);
  json_object *rows = la_effect_inspect(&s, observed, &error); assert(rows);
  assert(json_object_equal(field(json_object_array_get_idx(rows, 0), "result"), result)); json_object_put(rows);
  identity(nested); assert(group(&s, nested, NULL, run, op));

  // Prepared callback roots are closed unexecuted on recovery; model proposals survive.
  identity(op); assert(!group(&s, op, NULL, run, observed)); identity(leaf); assert(!la_effect_prepare(&s, leaf, run, args, &error));
  assert(!la_effect_recover(&s, &error)); state(&s, op, "completed"); state(&s, leaf, "prepared");
  int events = scalar(s.db, "SELECT count(*) FROM events"); assert(!la_effect_recover(&s, &error));
  assert(scalar(s.db, "SELECT count(*) FROM events") == events);
  assert(!la_effect_reject_prepared(&s, leaf, run, result, message, &error));
  identity(op); assert(!group(&s, op, NULL, run, NULL)); assert(!la_effect_callback_abort(&s, op, result, &error));
  assert(la_effect_callback_abort(&s, op, result, &error));
  identity(op); assert(!group(&s, op, NULL, run, NULL));
  sql(s.db, "UPDATE effect_callbacks SET origin='BAD' WHERE operation=(SELECT operation FROM effects WHERE state='prepared' LIMIT 1)");
  assert(!la_effect_relation(&s, op, &error)); assert(la_effect_dispatch(&s, op, &error));
  sql(s.db, "UPDATE effect_callbacks SET origin='fixture-plugin' WHERE origin='BAD'"); assert(!la_effect_callback_abort(&s, op, result, &error));

  // Effects, markers, edges and preparation audit roll back as one transaction.
  identity(op); assert(!group(&s, op, NULL, run, NULL)); assert(!la_effect_dispatch(&s, op, &error));
  before = scalar(s.db, "SELECT count(*) FROM effects"); identity(nested);
  sql(s.db, "CREATE TRIGGER fail_prepare BEFORE INSERT ON events WHEN NEW.kind='extension.effect.prepared' BEGIN SELECT RAISE(ABORT,'owned fault'); END;");
  assert(group(&s, nested, op, run, NULL)); assert(scalar(s.db, "SELECT count(*) FROM effects") == before);
  assert(scalar(s.db, "SELECT count(*) FROM effect_callbacks c LEFT JOIN effects e ON e.operation=c.operation WHERE e.operation IS NULL") == 0);
  sql(s.db, "DROP TRIGGER fail_prepare;");
  int messages = scalar(s.db, "SELECT count(*) FROM events WHERE kind='message'");
  la_store_close(&s); la_store_close(&peer); assert(sqlite3_close(index) == SQLITE_OK); index = NULL;
  pid_t child = fork(); assert(child >= 0);
  if (!child) {
    la_store own; assert(!la_store_open(&own, root, id, &error)); crash_trigger(own.db, "extension.effect.prepared", 86);
    (void)group(&own, nested, op, run, NULL); _exit(2);
  }
  wait_exit(child, 86); assert(!la_store_open(&s, root, id, &error));
  assert(scalar(s.db, "SELECT count(*) FROM effects") == before); state(&s, op, "dispatched");
  la_store_close(&s);
  child = fork(); assert(child >= 0);
  if (!child) {
    la_store own; assert(!la_store_open(&own, root, id, &error)); crash_trigger(own.db, "extension.effect.result", 87);
    (void)la_effect_callback_result(&own, op, result, &error); _exit(2);
  }
  wait_exit(child, 87); assert(!la_store_open(&s, root, id, &error)); state(&s, op, "dispatched");
  assert(!la_index_open(root, &index, &error)); assert(scalar(index, "SELECT count(*) FROM effect_latches WHERE state='dispatched'") == 1);
  assert(!la_effect_recover(&s, &error)); la_store_close(&s); assert(sqlite3_close(index) == SQLITE_OK); index = NULL;
  child = fork(); assert(child >= 0);
  if (!child) {
    la_store own; assert(!la_store_open(&own, root, id, &error)); crash_trigger(own.db, "effect.reconciled", 88);
    (void)reconcile(&own, op); _exit(2);
  }
  wait_exit(child, 88); assert(!la_store_open(&s, root, id, &error)); state(&s, op, "outcome_unknown");
  assert(!la_index_open(root, &index, &error)); assert(scalar(index, "SELECT count(*) FROM effect_latches WHERE state='outcome_unknown'") == 1);
  assert(scalar(s.db, "SELECT count(*) FROM events WHERE kind='message'") == messages);
  assert(!reconcile(&s, op)); assert(scalar(index, "SELECT count(*) FROM effect_latches") == 0);
  identity(op); assert(!group(&s, op, NULL, run, observed)); la_store_close(&s); assert(sqlite3_close(index) == SQLITE_OK); index = NULL;
  child = fork(); assert(child >= 0);
  if (!child) {
    la_store own; assert(!la_store_open(&own, root, id, &error)); crash_trigger(own.db, "extension.effect.aborted", 89);
    (void)la_effect_recover(&own, &error); _exit(2);
  }
  wait_exit(child, 89); assert(!la_store_open(&s, root, id, &error)); state(&s, op, "prepared");
  assert(!la_effect_recover(&s, &error)); state(&s, op, "completed");
  assert(scalar(s.db, "SELECT count(*) FROM events WHERE kind='message'") == messages); la_store_close(&s);

  // Draft-2 inspection is read-only. Writer adoption retains edges and history.
  assert(!la_index_open(root, &index, &error));
  char legacy[LA_ID_BYTES]; assert(!la_session_create(root, index, workspace, "draft2", root, legacy, &error));
  assert(!la_store_open(&s, root, legacy, &error)); identity(op); identity(nested);
  assert(!la_effect_prepare(&s, op, run, args, &error)); assert(!la_effect_dispatch(&s, op, &error));
  assert(!la_effect_prepare_child(&s, nested, op, run, args, &error)); assert(!la_effect_child_reject(&s, nested, run, result, &error));
  assert(!la_effect_complete(&s, op, result, &error));
  json_object *user = parse("{\"role\":\"user\",\"content\":\"Retain the draft-2 history.\"}");
  assert(!la_store_event(&s, "message", run, user, &error));
  json_object *history = la_store_history(&s, &error); assert(history);
  sql(s.db, "DROP TABLE effect_callbacks;PRAGMA user_version=2;"); la_store_close(&s);
  assert(!la_store_readonly(&s, root, legacy, &error) && s.journal_version == 2);
  relation(&s, nested, "tool", "tool", 1, NULL); assert(scalar(s.db, "PRAGMA user_version") == 2); la_store_close(&s);
  assert(!la_store_open(&s, root, legacy, &error) && s.journal_version == 3);
  json_object *after = la_store_history(&s, &error); assert(after && json_object_equal(history, after));
  relation(&s, nested, "tool", "tool", 1, NULL); assert(scalar(s.db, "SELECT count(*) FROM effect_callbacks") == 0); la_store_close(&s);
  if (argc == 2) {
    const char *old[] = {argv[1], "effects", legacy, "--workspace", root, "--state-dir", root, "--jsonl", NULL};
    la_process_result out; assert(!la_process(old, root, 3000, 4096, NULL, NULL, &out, &error));
    assert(out.exit_code == 1 && strstr(out.output, "Unsupported session database schema 3")); la_process_free(&out);
  }
  json_object_put(history); json_object_put(after); json_object_put(user); json_object_put(args); json_object_put(result); json_object_put(message);
  assert(sqlite3_close(index) == SQLITE_OK); assert(!nftw(root, remove_owned, 24, FTW_DEPTH|FTW_PHYS));
  puts("Callback groups passed: typed authority, no model messages, bottom-up recovery, four writer exits and draft-2 adoption.");
  return 0;
}
