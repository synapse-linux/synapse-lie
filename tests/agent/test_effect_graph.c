/* SPDX-License-Identifier: MIT */
/* CPU journal transactions and actual writer-crash fixtures, not SDK dispatch
 * or model inference. Expected states/latch/message counts are independent. */
#include "store.h"
#include "artifact.h"
#include "process.h"
#include <assert.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static la_error error;
static json_object *parse(const char *text) { json_object *o = la_json(text, strlen(text), &error); assert(o); return o; }
static json_object *field(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static void sql(sqlite3 *db, const char *text) { if (sqlite3_exec(db,text,NULL,NULL,NULL) != SQLITE_OK) fprintf(stderr,"SQL: %s\n",sqlite3_errmsg(db)); assert(sqlite3_errcode(db) == SQLITE_OK); }
static int scalar(sqlite3 *db, const char *text) {
  sqlite3_stmt *q = NULL; assert(sqlite3_prepare_v2(db,text,-1,&q,NULL) == SQLITE_OK);
  assert(sqlite3_step(q) == SQLITE_ROW); int value = sqlite3_column_int(q,0); sqlite3_finalize(q); return value;
}
static void identity(char out[LA_ID_BYTES]) { assert(!la_id(out,&error)); }
static json_object *intent(void) { return parse("{\"name\":\"run_command\",\"call_id\":\"fixture_call\",\"arguments\":{}}"); }
static void root_prepare(la_store *s, char op[LA_ID_BYTES], char run[LA_ID_BYTES]) {
  identity(op); identity(run); json_object *args = intent();
  assert(!la_effect_prepare(s,op,run,args,&error)); json_object_put(args);
}
static void child_prepare(la_store *s, char op[LA_ID_BYTES], const char *parent, const char *run) {
  identity(op); json_object *args = intent();
  if (la_effect_prepare_child(s,op,parent,run,args,&error)) fprintf(stderr,"prepare: %s\n",error.text);
  else { json_object_put(args); return; }
  assert(0);
}
static void check_state(la_store *s, const char *op, const char *expected) {
  json_object *rows = la_effect_inspect(s,op,&error); assert(rows && json_object_array_length(rows) == 1);
  assert(!strcmp(la_string(json_object_array_get_idx(rows,0),"state"),expected)); json_object_put(rows);
}
static json_object *report(la_store *s, const char *op) {
  json_object *o = parse("{\"schema\":1,\"decision\":\"accept_unknown\",\"note\":\"Owned CPU fixture inspected the interrupted tree.\"}");
  json_object_object_add(o,"session",json_object_new_string(s->id));
  json_object_object_add(o,"operation",json_object_new_string(op)); return o;
}
static int reconcile(la_store *s, const char *op) {
  json_object *o = report(s,op), *receipt = NULL;
  int rc = la_effect_reconcile(s,o,&receipt,&error);
  if (!rc) { assert(receipt && field(receipt,"relation")); assert(!json_object_get_boolean(field(receipt,"execution_replayed"))); }
  json_object_put(o); json_object_put(receipt); return rc;
}
static int remove_owned(const char *path, const struct stat *st, int type, struct FTW *where) {
  (void)st; (void)type; (void)where; return remove(path);
}
static void crash_audit(sqlite3_context *context, int argc, sqlite3_value **argv) {
  (void)context; (void)argc; (void)argv; _exit(84);
}

int main(int argc, char **argv) {
  assert(argc == 1 || argc == 2);
  char root[] = "/tmp/lie-agent-effect-graph-XXXXXX"; assert(mkdtemp(root));
  sqlite3 *index = NULL; assert(!la_index_open(root,&index,&error));
  char workspace[LA_ID_BYTES], id[LA_ID_BYTES], peer_id[LA_ID_BYTES];
  assert(!la_workspace(index,root,workspace,&error));
  assert(!la_session_create(root,index,workspace,"graph",root,id,&error));
  assert(!la_session_create(root,index,workspace,"peer",root,peer_id,&error));
  la_store s, peer; assert(!la_store_open(&s,root,id,&error));
  assert(!la_store_open(&peer,root,peer_id,&error));
  char op[LA_ID_BYTES], run[LA_ID_BYTES], child[LA_ID_BYTES], leaf[LA_ID_BYTES], competitor[LA_ID_BYTES], peer_run[LA_ID_BYTES];
  json_object *result = parse("{\"fixture\":true}"), *args = intent();
  root_prepare(&s,op,run); root_prepare(&peer,competitor,peer_run);
  identity(child);
  assert(la_effect_prepare_child(&s,child,op,run,args,&error));
  assert(scalar(s.db,"SELECT count(*) FROM effects") == 1);
  assert(!la_effect_dispatch(&s,op,&error));
  child_prepare(&s,child,op,run); assert(!la_effect_dispatch(&s,child,&error));
  child_prepare(&s,leaf,child,run); assert(!la_effect_dispatch(&s,leaf,&error));
  json_object *relation = la_effect_relation(&s,leaf,&error);
  assert(relation && !strcmp(la_string(relation,"root"),op) && !strcmp(la_string(relation,"parent"),child));
  assert(json_object_get_int(field(relation,"depth")) == 2 && json_object_get_int(field(relation,"ordinal")) == 1);
  json_object_put(relation);
  assert(la_effect_complete(&s,op,result,&error));
  assert(la_effect_child_result(&s,child,run,result,NULL,&error));
  assert(la_effect_complete(&s,leaf,result,&error));
  assert(la_effect_child_result(&s,leaf,peer_run,result,NULL,&error));
  json_object *unknown = parse("{\"outcome_unknown\":true}");
  assert(la_effect_child_result(&s,leaf,run,unknown,NULL,&error)); json_object_put(unknown);
  assert(la_effect_dispatch(&peer,competitor,&error));
  // An artifact/result/audit failure must leave the child dispatched and the
  // root latch intact. It may leave a published unregistered object to inspect.
  char large[12001]; memset(large,'x',sizeof(large)-1); large[sizeof(large)-1] = 0;
  json_object *payload = json_object_new_string(large), *artifact = NULL;
  json_object *saved = la_artifact_externalize(&s,payload,&artifact,&error); assert(saved && artifact);
  sql(s.db,"CREATE TRIGGER fail_nested_result BEFORE INSERT ON events WHEN NEW.kind='tool.nested.result' BEGIN SELECT RAISE(ABORT,'fixture audit failure'); END;");
  assert(la_effect_child_result(&s,leaf,run,saved,artifact,&error)); check_state(&s,leaf,"dispatched");
  assert(scalar(s.db,"SELECT count(*) FROM artifact_refs") == 0);
  sql(s.db,"DROP TRIGGER fail_nested_result;");
  assert(!la_effect_child_result(&s,leaf,run,saved,artifact,&error));
  assert(scalar(s.db,"SELECT count(*) FROM artifact_refs") == 1);
  json_object *view = parse("{\"name\":\"run_command\",\"result\":{\"summary\":\"Derived fixture observation.\"}}");
  assert(la_store_tool_view(&s,leaf,result,view,&error)); /* Wrong observed result. */
  assert(!la_store_tool_view(&s,leaf,saved,view,&error));
  assert(la_store_tool_views_flush(&s,run,&error)); /* Root/bundle still active. */
  json_object *observed = la_effect_inspect(&s,leaf,&error); assert(observed);
  assert(json_object_equal(field(json_object_array_get_idx(observed,0),"result"),saved)); json_object_put(observed);
  assert(!la_effect_child_result(&s,child,run,result,NULL,&error));
  assert(scalar(s.db,"SELECT count(*) FROM events WHERE kind='message'") == 0);
  assert(scalar(index,"SELECT count(*) FROM effect_latches") == 1);
  assert(!la_effect_complete(&s,op,result,&error));
  sql(s.db,"CREATE TRIGGER fail_views_publish BEFORE INSERT ON events WHEN NEW.kind='extension.views.published' BEGIN SELECT RAISE(ABORT,'fixture view audit failure'); END;");
  assert(la_store_tool_views_flush(&s,run,&error));
  assert(scalar(s.db,"SELECT count(*) FROM events WHERE kind='message'") == 0);
  sql(s.db,"DROP TRIGGER fail_views_publish;");
  la_store_close(&s); la_store_close(&peer);
  pid_t view_crash = fork(); assert(view_crash >= 0);
  if (!view_crash) {
    la_store owned; if (la_store_open(&owned,root,id,&error)) _exit(96);
    if (sqlite3_create_function_v2(owned.db,"fixture_crash",0,SQLITE_UTF8|SQLITE_INNOCUOUS,NULL,crash_audit,NULL,NULL,NULL) != SQLITE_OK) _exit(97);
    sql(owned.db,"CREATE TRIGGER crash_views_publish BEFORE INSERT ON events WHEN NEW.kind='extension.views.published' BEGIN SELECT fixture_crash(); END;");
    (void)la_store_tool_views_flush(&owned,run,&error); _exit(98);
  }
  int view_status; assert(waitpid(view_crash,&view_status,0) == view_crash && WIFEXITED(view_status) && WEXITSTATUS(view_status) == 84);
  assert(!la_store_open(&s,root,id,&error) && !la_store_open(&peer,root,peer_id,&error));
  assert(scalar(s.db,"SELECT count(*) FROM events WHERE kind='message'") == 0);
  sql(s.db,"DROP TRIGGER crash_views_publish;");
  assert(!la_store_tool_views_flush(&s,run,&error));
  assert(scalar(s.db,"SELECT count(*) FROM events WHERE kind='message'") == 1);
  int view_events = scalar(s.db,"SELECT count(*) FROM events");
  assert(!la_store_tool_views_flush(&s,run,&error) && scalar(s.db,"SELECT count(*) FROM events") == view_events);
  json_object_put(view);
  assert(!la_effect_dispatch(&peer,competitor,&error)); assert(!la_effect_complete(&peer,competitor,result,&error));
  json_object_put(payload); json_object_put(artifact); json_object_put(saved);

  // Child admission is atomically tied to the actual root latch and run.
  root_prepare(&s,op,run); assert(!la_effect_dispatch(&s,op,&error));
  identity(child); assert(la_effect_prepare_child(&s,child,op,peer_run,args,&error));
  child_prepare(&s,child,op,run);
  sql(index,"UPDATE effect_latches SET state='outcome_unknown';");
  assert(la_effect_dispatch(&s,child,&error)); check_state(&s,child,"prepared");
  sql(index,"UPDATE effect_latches SET state='dispatched';");
  assert(!la_effect_child_reject(&s,child,run,result,&error));
  assert(!la_effect_complete(&s,op,result,&error));

  // A bounded depth and a total root call budget apply across the entire tree.
  root_prepare(&s,op,run); assert(!la_effect_dispatch(&s,op,&error));
  char chain[LA_EFFECT_DEPTH_LIMIT][LA_ID_BYTES];
  for (unsigned i=0;i<LA_EFFECT_DEPTH_LIMIT;++i) {
    child_prepare(&s,chain[i],i ? chain[i-1] : op,run); assert(!la_effect_dispatch(&s,chain[i],&error));
  }
  identity(leaf); assert(la_effect_prepare_child(&s,leaf,chain[LA_EFFECT_DEPTH_LIMIT-1],run,args,&error));
  for (unsigned i=LA_EFFECT_DEPTH_LIMIT;i>0;--i) assert(!la_effect_child_result(&s,chain[i-1],run,result,NULL,&error));
  assert(!la_effect_complete(&s,op,result,&error));
  root_prepare(&s,op,run); assert(!la_effect_dispatch(&s,op,&error));
  for (unsigned i=0;i<LA_EFFECT_CHILD_LIMIT;++i) {
    child_prepare(&s,child,op,run); assert(!la_effect_child_reject(&s,child,run,result,&error));
  }
  identity(child); assert(la_effect_prepare_child(&s,child,op,run,args,&error));
  assert(!la_effect_complete(&s,op,result,&error));

  // An actual writer dies after child dispatch and one owned external write.
  root_prepare(&s,op,run); assert(!la_effect_dispatch(&s,op,&error));
  la_store_close(&s); la_store_close(&peer);
  identity(child); identity(leaf);
  pid_t crashed = fork(); assert(crashed >= 0);
  if (!crashed) {
    la_store owned; if (la_store_open(&owned,root,id,&error)) _exit(90);
    if (la_effect_prepare_child(&owned,child,op,run,args,&error) || la_effect_dispatch(&owned,child,&error) ||
        la_effect_prepare_child(&owned,leaf,child,run,args,&error)) _exit(91);
    char path[LA_PATH_LIMIT]; assert(!la_join(path,root,"external-once",&error));
    int fd = open(path,O_WRONLY|O_CREAT|O_EXCL,0600); if (fd < 0 || write(fd,"once\n",5) != 5 || fsync(fd)) _exit(92);
    _exit(83);
  }
  int status; assert(waitpid(crashed,&status,0) == crashed && WIFEXITED(status) && WEXITSTATUS(status) == 83);
  // Crash between state updates and the nested-abort audit/commit. Opening the
  // journal rolls back its hot transaction, including the attached root latch.
  crashed = fork(); assert(crashed >= 0);
  if (!crashed) {
    la_store owned; if (la_store_open(&owned,root,id,&error)) _exit(93);
    if (sqlite3_create_function_v2(owned.db,"fixture_crash",0,SQLITE_UTF8|SQLITE_INNOCUOUS,NULL,crash_audit,NULL,NULL,NULL) != SQLITE_OK) _exit(94);
    sql(owned.db,"CREATE TRIGGER crash_nested_recovery BEFORE INSERT ON events WHEN NEW.kind='tool.nested.aborted' BEGIN SELECT fixture_crash(); END;");
    (void)la_effect_recover(&owned,&error); _exit(95);
  }
  assert(waitpid(crashed,&status,0) == crashed && WIFEXITED(status) && WEXITSTATUS(status) == 84);
  assert(!la_store_open(&s,root,id,&error)); assert(!la_store_open(&peer,root,peer_id,&error));
  check_state(&s,op,"dispatched"); check_state(&s,child,"dispatched"); check_state(&s,leaf,"prepared");
  assert(scalar(index,"SELECT count(*) FROM effect_latches WHERE state='dispatched'") == 1);
  sql(s.db,"DROP TRIGGER crash_nested_recovery;");
  assert(!la_effect_recover(&s,&error));
  check_state(&s,op,"outcome_unknown"); check_state(&s,child,"outcome_unknown"); check_state(&s,leaf,"completed");
  json_object *rows = la_effect_inspect(&s,leaf,&error); assert(rows);
  json_object *aborted = field(json_object_array_get_idx(rows,0),"result");
  assert(!json_object_get_boolean(field(aborted,"execution_started")) && !json_object_get_boolean(field(aborted,"outcome_unknown")));
  assert(!strcmp(la_string(aborted,"source"),"core_recovery")); json_object_put(rows);
  int events = scalar(s.db,"SELECT count(*) FROM events");
  assert(!la_effect_recover(&s,&error) && scalar(s.db,"SELECT count(*) FROM events") == events);
  assert(reconcile(&s,op));
  sql(s.db,"CREATE TRIGGER fail_child_reconcile BEFORE INSERT ON events WHEN NEW.kind='effect.reconciled' BEGIN SELECT RAISE(ABORT,'fixture child audit failure'); END;");
  assert(reconcile(&s,child)); check_state(&s,child,"outcome_unknown");
  assert(scalar(index,"SELECT count(*) FROM effect_latches WHERE state='outcome_unknown'") == 1);
  sql(s.db,"DROP TRIGGER fail_child_reconcile;");
  assert(!reconcile(&s,child));
  assert(scalar(s.db,"SELECT count(*) FROM events WHERE kind='message'") == 1);
  assert(scalar(index,"SELECT count(*) FROM effect_latches WHERE state='outcome_unknown'") == 1);
  root_prepare(&peer,competitor,peer_run); assert(la_effect_dispatch(&peer,competitor,&error));
  sql(s.db,"CREATE TRIGGER fail_parent_reconcile BEFORE INSERT ON events WHEN NEW.kind='effect.reconciled' BEGIN SELECT RAISE(ABORT,'fixture audit failure'); END;");
  assert(reconcile(&s,op)); check_state(&s,op,"outcome_unknown");
  assert(scalar(index,"SELECT count(*) FROM effect_latches") == 1);
  sql(s.db,"DROP TRIGGER fail_parent_reconcile;");
  assert(!reconcile(&s,op));
  assert(scalar(s.db,"SELECT count(*) FROM events WHERE kind='message'") == 2);
  assert(!la_effect_dispatch(&peer,competitor,&error)); assert(!la_effect_complete(&peer,competitor,result,&error));
  char file[LA_PATH_LIMIT]; assert(!la_join(file,root,"external-once",&error));
  FILE *input = fopen(file,"rb"); assert(input); char bytes[16] = {0}; assert(fread(bytes,1,sizeof(bytes),input) == 5);
  assert(!fclose(input) && !strcmp(bytes,"once\n"));

  // A cyclic graph is rejected without admitting execution or changing states.
  root_prepare(&s,op,run); assert(!la_effect_dispatch(&s,op,&error)); child_prepare(&s,child,op,run);
  char text[512]; snprintf(text,sizeof(text),"INSERT INTO effect_edges VALUES('%s','%s',1)",op,child); sql(s.db,text);
  assert(!la_effect_relation(&s,child,&error) && la_effect_recover(&s,&error));
  snprintf(text,sizeof(text),"DELETE FROM effect_edges WHERE child='%s'",op); sql(s.db,text);
  assert(!la_effect_child_reject(&s,child,run,result,&error)); assert(!la_effect_complete(&s,op,result,&error));
  la_store_close(&s); la_store_close(&peer);

  // Draft-1 is inspectable without migration. Its next exclusive writer adds
  // edges and callback classification/version 3 atomically; old readers refuse it.
  char legacy[LA_ID_BYTES]; assert(!la_session_create(root,index,workspace,"legacy",root,legacy,&error));
  assert(!la_store_open(&s,root,legacy,&error));
  root_prepare(&s,op,run);
  json_object *message = parse("{\"role\":\"user\",\"content\":\"Preserve this draft-1 message.\"}");
  assert(!la_store_event(&s,"message",run,message,&error));
  sql(s.db,"DROP TABLE effect_callbacks;DROP TABLE effect_edges;PRAGMA user_version=1;"); la_store_close(&s);
  assert(!la_store_readonly(&s,root,legacy,&error) && s.journal_version == 1);
  assert(scalar(s.db,"PRAGMA user_version") == 1 && scalar(s.db,"SELECT count(*) FROM sqlite_schema WHERE name='effect_edges'") == 0);
  rows = la_effect_pending(&s,&error); assert(rows && json_object_array_length(rows) == 1);
  relation = field(json_object_array_get_idx(rows,0),"relation");
  assert(!strcmp(la_string(relation,"root"),op) && !field(relation,"parent")); json_object_put(rows);
  json_object *history = la_store_history(&s,&error); assert(history && json_object_equal(json_object_array_get_idx(history,0),message));
  la_store_close(&s);
  assert(!la_store_open(&s,root,legacy,&error) && s.journal_version == 3);
  assert(scalar(s.db,"PRAGMA user_version") == 3 && scalar(index,"PRAGMA user_version") == 1);
  json_object *migrated = la_store_history(&s,&error); assert(migrated && json_object_equal(history,migrated));
  assert(scalar(s.db,"SELECT count(*) FROM effects WHERE state='prepared'") == 1 && scalar(s.db,"SELECT count(*) FROM effect_edges") == 0);
  json_object_put(history); json_object_put(migrated); json_object_put(message);
  la_store_close(&s);
  if (argc == 2) {
    const char *old[] = {argv[1],"effects",legacy,"--workspace",root,"--state-dir",root,"--jsonl",NULL};
    la_process_result out; assert(!la_process(old,root,3000,4096,NULL,NULL,&out,&error));
    assert(out.exit_code == 1 && strstr(out.output,"Unsupported session database schema 3")); la_process_free(&out);
  }
  json_object_put(result); json_object_put(args); assert(sqlite3_close(index) == SQLITE_OK);
  assert(!nftw(root,remove_owned,24,FTW_DEPTH|FTW_PHYS));
  puts("Nested journal: bounded ancestry, root lease, bottom-up results/artifacts/reconciliation, real crash rollback, no child messages/replay and draft migration passed.");
  return 0;
}
