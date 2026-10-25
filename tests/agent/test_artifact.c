/* SPDX-License-Identifier: MIT */
/* Owned CPU files, sparse quota fixtures and actual journal-writer crash only. */
#include "artifact.h"
#include <assert.h>
#include <fcntl.h>
#include <ftw.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static json_object *field(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static json_object *parse(const char *text) {
  la_error e = {{0}}; json_object *o = la_json(text, strlen(text), &e); assert(o); return o;
}
static void sql(la_store *s, const char *text) { assert(sqlite3_exec(s->db, text, NULL, NULL, NULL) == SQLITE_OK); }
static int64_t scalar(la_store *s, const char *text) {
  sqlite3_stmt *q = NULL; assert(sqlite3_prepare_v2(s->db, text, -1, &q, NULL) == SQLITE_OK);
  assert(sqlite3_step(q) == SQLITE_ROW); int64_t n = sqlite3_column_int64(q, 0); sqlite3_finalize(q); return n;
}
static void write_file(const char *path, const char *data, size_t bytes) {
  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600); assert(fd >= 0);
  size_t offset = 0; while (offset < bytes) { ssize_t n = write(fd, data+offset, bytes-offset); assert(n > 0); offset += (size_t)n; }
  assert(!close(fd));
}
static json_object *large_result(const char *prefix) {
  size_t size = 24000; char *content = malloc(size+1); assert(content);
  memset(content, 'x', size); memcpy(content, prefix, strlen(prefix)); content[size] = 0;
  json_object *o = json_object_new_object(); json_object_object_add(o, "content", json_object_new_string(content)); free(content);
  json_object_object_add(o, "exit_code", json_object_new_int(7)); return o;
}
static json_object *tool_message(json_object *result) {
  json_object *m = json_object_new_object(); json_object_object_add(m, "role", json_object_new_string("tool"));
  json_object_object_add(m, "tool_call_id", json_object_new_string("artifact_call"));
  json_object_object_add(m, "content", json_object_new_string(json_object_to_json_string_ext(result, JSON_C_TO_STRING_PLAIN))); return m;
}
static void prepare(la_store *s, char op[LA_ID_BYTES], la_error *e) {
  assert(!la_id(op, e)); json_object *intent = parse("{\"name\":\"run_command\",\"call_id\":\"artifact_call\",\"arguments\":{\"argv\":[\"/bin/true\"],\"timeout_ms\":1000}}");
  assert(!la_effect_prepare(s, op, op, intent, e) && !la_effect_dispatch(s, op, e)); json_object_put(intent);
}
static void reconcile(la_store *s, const char *op, json_object *artifact, la_error *e) {
  json_object *report = json_object_new_object(), *receipt = NULL;
  json_object_object_add(report, "schema", json_object_new_int(1)); json_object_object_add(report, "session", json_object_new_string(s->id));
  json_object_object_add(report, "operation", json_object_new_string(op)); json_object_object_add(report, "decision", json_object_new_string("not_applied"));
  json_object_object_add(report, "note", json_object_new_string("Synthetic storage fixture did not execute a command."));
  if (artifact) json_object_object_add(report, "artifact", json_object_get(artifact));
  assert(!la_effect_reconcile(s, report, &receipt, e)); json_object_put(receipt); json_object_put(report);
}
static int cleanup(const char *path, const struct stat *st, int type, struct FTW *where) {
  (void)st; (void)type; (void)where; return remove(path);
}
static void crash(sqlite3_context *context, int count, sqlite3_value **values) {
  (void)context; (void)count; (void)values; _exit(77);
}
static bool cancelled(void *unused) { (void)unused; return false; }

int main(void) {
  char root[] = "/tmp/lie-agent-artifact-XXXXXX"; assert(mkdtemp(root)); la_error e = {{0}};
  char state[LA_PATH_LIMIT], workspace[LA_ID_BYTES], id[LA_ID_BYTES], other[LA_ID_BYTES], op[LA_ID_BYTES] = ""; sqlite3 *index = NULL;
  assert(!la_join(state, root, "state", &e) && !la_index_open(state, &index, &e));
  assert(!la_workspace(index, root, workspace, &e) && !la_session_create(state, index, workspace, "Artifacts", root, id, &e));
  assert(!la_session_create(state, index, workspace, "Other", root, other, &e)); sqlite3_close(index);
  la_store s; assert(!la_store_open(&s, state, id, &e));
  json_object *small = parse("{\"content\":\"small\"}"), *ref = NULL;
  json_object *saved = la_artifact_externalize(&s, small, &ref, &e); assert(saved == small && !ref); json_object_put(saved); json_object_put(small);
  assert(!la_artifact_admit(&s, &e));
  char dir[LA_PATH_LIMIT], path[LA_PATH_LIMIT], backup[LA_PATH_LIMIT];
  int n = snprintf(dir, sizeof(dir), "%s/sessions/%s/artifacts", state, id); assert(n > 0 && (size_t)n < sizeof(dir));
  json_object *result = large_result("café 🙂 captured result\n");
  saved = la_artifact_externalize(&s, result, &ref, &e); assert(saved && ref && json_object_get_boolean(field(saved, "external_result")));
  assert(!field(saved, "content") && !json_object_get_boolean(field(saved, "preview_complete")));
  assert(json_object_get_int(field(saved, "exit_code")) == 7);
  char hash[65]; strcpy(hash, la_string(ref, "sha256")); assert(!la_join(path, dir, hash, &e));
  struct stat st; assert(!stat(path, &st) && (st.st_mode & 0777) == 0400 && st.st_nlink == 1);
  assert(!la_artifact_read(&s, hash, 0, 32, NULL, NULL, &e));
  json_object *page = la_artifact_inspect(&s, hash, 0, 32, true, &e); assert(page && !json_object_get_boolean(field(page, "registered"))); json_object_put(page);
  assert(la_artifact_register(&s, op, ref, &e));
  prepare(&s, op, &e); json_object *message = tool_message(saved);
  sql(&s, "CREATE TEMP TRIGGER fail_ref BEFORE INSERT ON artifact_refs BEGIN SELECT RAISE(FAIL,'injected artifact reference failure'); END;");
  assert(la_effect_result_artifact(&s, op, op, saved, message, ref, &e));
  assert(scalar(&s, "SELECT count(*) FROM artifacts") == 0 && scalar(&s, "SELECT count(*) FROM artifact_refs") == 0);
  assert(scalar(&s, "SELECT count(*) FROM effects WHERE state='dispatched'") == 1);
  assert(scalar(&s, "SELECT count(*) FROM events WHERE kind='message'") == 0);
  assert(scalar(&s, "SELECT count(*) FROM workspace_index.effect_latches") == 1 && !la_artifact_prune(&s, &e));
  sql(&s, "DROP TRIGGER fail_ref"); assert(!la_effect_recover(&s, &e));
  assert(la_effect_result_artifact(&s, op, op, saved, message, ref, &e)); reconcile(&s, op, NULL, &e); json_object_put(message);
  for (unsigned i = 0; i < 2; ++i) {
    json_object *duplicate_ref = NULL, *duplicate = la_artifact_externalize(&s, result, &duplicate_ref, &e);
    assert(duplicate && !strcmp(hash, la_string(duplicate_ref, "sha256")));
    prepare(&s, op, &e); message = tool_message(duplicate);
    assert(!la_effect_result_artifact(&s, op, op, duplicate, message, duplicate_ref, &e));
    json_object_put(message); json_object_put(duplicate); json_object_put(duplicate_ref);
  }
  assert(scalar(&s, "SELECT count(*) FROM artifacts") == 1 && scalar(&s, "SELECT count(*) FROM artifact_refs") == 2);
  assert(!la_artifact_verify_all(&s, NULL, NULL, &e) && !la_artifact_read(&s, hash, 0, 32, cancelled, NULL, &e));
  size_t wire_bytes = 0; const char *wire = json_object_to_json_string_length(result, JSON_C_TO_STRING_PLAIN, &wire_bytes);
  char *joined = calloc(wire_bytes+1, 1); assert(joined); uint64_t offset = 0;
  while (offset < wire_bytes) {
    page = la_artifact_read(&s, hash, offset, offset < 40 ? 1 : 4096, NULL, NULL, &e); assert(page);
    const char *data = la_string(page, "data"); size_t bytes = (size_t)(json_object_get_uint64(field(page, "next_offset"))-offset);
    if (!strcmp(la_string(page, "encoding"), "utf8")) memcpy(joined+offset, data, bytes);
    else { unsigned char decoded[LA_ARTIFACT_PAGE_BYTES+4]; assert(EVP_DecodeBlock(decoded, (const unsigned char *)data, (int)strlen(data)) >= (int)bytes); memcpy(joined+offset, decoded, bytes); }
    offset += bytes; json_object_put(page);
  }
  assert(!memcmp(joined, wire, wire_bytes)); free(joined);
  page = la_artifact_read(&s, hash, wire_bytes, 4096, NULL, NULL, &e); assert(page && json_object_get_boolean(field(page, "eof"))); json_object_put(page);
  assert(!la_artifact_read(&s, hash, wire_bytes+1, 4096, NULL, NULL, &e));
  assert(!la_artifact_read(&s, "../escape", 0, 32, NULL, NULL, &e));
  assert(!la_artifact_read(&s, hash, 0, LA_ARTIFACT_PAGE_BYTES+1, NULL, NULL, &e));
  la_store view; assert(!la_store_readonly(&view, state, id, &e));
  page = la_artifact_read(&view, hash, 0, 32, NULL, NULL, &e); assert(page); json_object_put(page); assert(!la_artifact_prune(&view, &e)); la_store_close(&view);
  assert(!la_store_readonly(&view, state, other, &e)); assert(!la_artifact_read(&view, hash, 0, 32, NULL, NULL, &e)); la_store_close(&view);
  /* Even a first-page read verifies damage outside that range. */
  assert(!chmod(path, 0600)); int fd = open(path, O_WRONLY); assert(fd >= 0 && pwrite(fd, "!", 1, (off_t)wire_bytes-1) == 1 && !close(fd));
  assert(!la_artifact_read(&s, hash, 0, 16, NULL, NULL, &e) && la_artifact_verify_all(&s, NULL, NULL, &e));
  write_file(path, wire, wire_bytes); assert(!chmod(path, 0400));
  assert(!la_join(backup, root, "backup", &e) && !rename(path, backup));
  assert(!symlink(backup, path) && !la_artifact_read(&s, hash, 0, 16, NULL, NULL, &e)); assert(!unlink(path));
  assert(!mkfifo(path, 0600) && !la_artifact_read(&s, hash, 0, 16, NULL, NULL, &e)); assert(!unlink(path) && !rename(backup, path));
  json_object *orphan_result = large_result("Unregistered published output.\n"), *orphan_ref = NULL;
  json_object *orphan = la_artifact_externalize(&s, orphan_result, &orphan_ref, &e); assert(orphan);
  char staged[LA_PATH_LIMIT], staged_id[LA_ID_BYTES]; assert(!la_id(staged_id, &e));
  char staged_name[40]; snprintf(staged_name, sizeof(staged_name), ".tmp-%s", staged_id);
  assert(!la_join(staged, dir, staged_name, &e)); write_file(staged, "partial", 7);
  json_object *inventory = la_artifact_inventory(&s, true, &e); assert(inventory && json_object_array_length(field(inventory, "registered")) == 1 && json_object_array_length(field(inventory, "unregistered")) == 2); json_object_put(inventory);
  json_object *receipt = la_artifact_prune(&s, &e); assert(receipt && json_object_get_int(field(receipt, "removed_files")) == 2); json_object_put(receipt); assert(!access(path, F_OK) && access(staged, F_OK));
  json_object_put(orphan); json_object_put(orphan_ref); json_object_put(orphan_result);
  /* An actual writer dies after reference insertion, before result COMMIT. */
  la_store_close(&s); pid_t child = fork(); assert(child >= 0);
  if (!child) {
    la_store owned; assert(!la_store_open(&owned, state, id, &e)); prepare(&owned, op, &e);
    assert(sqlite3_create_function(owned.db, "abort_ref", 0, SQLITE_UTF8 | SQLITE_INNOCUOUS, NULL, crash, NULL, NULL) == SQLITE_OK);
    sql(&owned, "CREATE TEMP TRIGGER crash_ref AFTER INSERT ON artifact_refs BEGIN SELECT abort_ref(); END;");
    json_object *data = large_result("Child output before transaction crash.\n"), *child_ref = NULL;
    json_object *value = la_artifact_externalize(&owned, data, &child_ref, &e); assert(value); json_object *m = tool_message(value);
    (void)la_effect_result_artifact(&owned, op, op, value, m, child_ref, &e); _exit(99);
  }
  int status; assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 77);
  assert(!la_store_open(&s, state, id, &e) && !la_effect_recover(&s, &e));
  assert(scalar(&s, "SELECT count(*) FROM artifacts") == 1 && scalar(&s, "SELECT count(*) FROM artifact_refs") == 2);
  assert(scalar(&s, "SELECT count(*) FROM effects WHERE state='outcome_unknown'") == 1 && !la_artifact_prune(&s, &e));
  inventory = la_artifact_inventory(&s, true, &e); assert(inventory);
  json_object *entry = json_object_array_get_idx(field(inventory, "unregistered"), 0); assert(entry);
  json_object *attachment = json_object_new_object();
  json_object_object_add(attachment, "schema", json_object_new_int(1));
  json_object_object_add(attachment, "sha256", json_object_get(field(entry, "sha256")));
  json_object_object_add(attachment, "bytes", json_object_get(field(entry, "bytes")));
  json_object_object_add(attachment, "media_type", json_object_new_string("application/json"));
  assert(!la_artifact_read(&s, la_string(entry, "sha256"), 0, 64, NULL, NULL, &e));
  page = la_artifact_inspect(&s, la_string(entry, "sha256"), 0, 64, true, &e); assert(page); json_object_put(page); json_object_put(inventory);
  json_object *pending = la_effect_pending(&s, &e); assert(pending); strcpy(op, la_string(json_object_array_get_idx(pending, 0), "operation")); json_object_put(pending);
  reconcile(&s, op, attachment, &e); json_object_put(attachment);
  receipt = la_artifact_prune(&s, &e); assert(receipt && !json_object_get_int(field(receipt, "removed_files"))); json_object_put(receipt);
  assert(scalar(&s, "SELECT count(*) FROM artifacts") == 2 && scalar(&s, "SELECT count(*) FROM artifact_refs") == 3);
  assert(!la_artifact_verify_all(&s, NULL, NULL, &e));
  json_object_put(saved); json_object_put(ref); json_object_put(result); la_store_close(&s);
  /* Logical byte ceiling: sparse private files, no 1 GiB allocation/hash. */
  assert(!la_store_open(&s, state, other, &e) && !la_artifact_admit(&s, &e));
  n = snprintf(dir, sizeof(dir), "%s/sessions/%s/artifacts", state, other); assert(n > 0 && (size_t)n < sizeof(dir));
  for (unsigned i = 0; i < 128; ++i) {
    char name[65]; snprintf(name, sizeof(name), "%064x", i+1); assert(!la_join(path, dir, name, &e));
    fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600); assert(fd >= 0 && !ftruncate(fd, LA_ARTIFACT_MAX_BYTES) && !close(fd));
  }
  assert(la_artifact_admit(&s, &e)); result = large_result("Quota refusal."); ref = NULL;
  assert(!la_artifact_externalize(&s, result, &ref, &e) && !ref); json_object_put(result);
  receipt = la_artifact_prune(&s, &e); assert(receipt && json_object_get_int(field(receipt, "removed_files")) == 128); json_object_put(receipt);
  assert(!la_artifact_admit(&s, &e));
  /* Valid file text can encode as >4 MiB JSON. Keep it outside the message
   * ceiling, while a result above the 8 MiB object ceiling is refused. */
  char *controls = malloc(2u*1024u*1024u); assert(controls); memset(controls, 1, 2u*1024u*1024u);
  result = json_object_new_object(); json_object_object_add(result, "content", json_object_new_string_len(controls, 1024*1024));
  ref = NULL; saved = la_artifact_externalize(&s, result, &ref, &e);
  assert(saved && ref && json_object_get_uint64(field(ref, "bytes")) > LA_MESSAGE_LIMIT);
  prepare(&s, op, &e); message = tool_message(saved);
  assert(!la_effect_result_artifact(&s, op, op, saved, message, ref, &e));
  page = la_artifact_read(&s, la_string(ref, "sha256"), 0, 4096, NULL, NULL, &e); assert(page); json_object_put(page);
  json_object_put(message); json_object_put(saved); json_object_put(ref); json_object_put(result);
  result = json_object_new_object(); json_object_object_add(result, "content", json_object_new_string_len(controls, 2*1024*1024)); free(controls);
  ref = NULL; assert(!la_artifact_externalize(&s, result, &ref, &e) && !ref); json_object_put(result);
  la_store_close(&s); assert(!nftw(root, cleanup, 32, FTW_DEPTH | FTW_PHYS));
  puts("Artifact atomicity, ranged integrity, session isolation, orphan protection and logical ceilings passed (CPU)."); return 0;
}
