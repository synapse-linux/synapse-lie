/* SPDX-License-Identifier: MIT */
/* Product store/allocator/lifecycle paths on owned CPU files; no inference. */
#include "storage.h"
#include "artifact.h"
#include "lifecycle.h"
#include <assert.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static void sql(sqlite3 *db, const char *text) { assert(sqlite3_exec(db, text, NULL, NULL, NULL) == SQLITE_OK); }
static json_object *field(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static uint64_t scalar(sqlite3 *db, const char *text) {
  sqlite3_stmt *q = NULL; assert(sqlite3_prepare_v2(db, text, -1, &q, NULL) == SQLITE_OK && sqlite3_step(q) == SQLITE_ROW);
  uint64_t n = (uint64_t)sqlite3_column_int64(q, 0); sqlite3_finalize(q); return n;
}
static void path(char out[LA_PATH_LIMIT], const char *root, const char *id, const char *file) {
  int n = snprintf(out, LA_PATH_LIMIT, "%s/sessions/%s/%s", root, id, file); assert(n > 0 && n < LA_PATH_LIMIT);
}
static int cleanup(const char *name, const struct stat *st, int type, struct FTW *where) { (void)st; (void)type; (void)where; return remove(name); }
static void crash(sqlite3_context *context, int count, sqlite3_value **values) { (void)context; (void)count; (void)values; _exit(77); }
static void remove_tracked(const char *root, sqlite3 *index, const char *wid, const char *id) {
  la_error e = {{0}}; json_object *receipt = la_session_remove(root, index, wid, id, NULL, &e); assert(receipt);
  assert(json_object_get_boolean(field(receipt, "data_removed"))); json_object_put(receipt);
  char dir[LA_PATH_LIMIT]; path(dir, root, id, ""); assert(access(dir, F_OK));
  assert(!la_storage_recorded(root, id)); la_store stale; assert(la_store_open(&stale, root, id, &e));
}

int main(void) {
  char root[] = "/tmp/lie-agent-storage-XXXXXX"; assert(mkdtemp(root)); la_error e = {{0}}; sqlite3 *index = NULL;
  char wid[LA_ID_BYTES], first[LA_ID_BYTES], second[LA_ID_BYTES], id[LA_ID_BYTES], file[LA_PATH_LIMIT];
  assert(!la_index_open(root, &index, &e) && !la_workspace(index, root, wid, &e));
  assert(!la_session_create(root, index, wid, "First", root, first, &e));
  assert(!la_session_create(root, index, wid, "Second", root, second, &e));
  assert(scalar(index, "SELECT count(*) FROM session_creations") == 0);
  la_store s; assert(!la_store_open(&s, root, first, &e));
  assert(scalar(s.db, "PRAGMA max_page_count")*scalar(s.db, "PRAGMA page_size") == s.quota.journal_bytes);
  json_object *before = la_store_snapshot(&s, &e); assert(before);
  assert(sqlite3_exec(s.db, "UPDATE metadata SET value=zeroblob(1048576) WHERE key='snapshot'", NULL, NULL, NULL) == SQLITE_FULL);
  json_object *after = la_store_snapshot(&s, &e); assert(after && json_object_equal(before, after)); json_object_put(before); json_object_put(after);
  size_t length = 2*1024*1024; char *bytes = malloc(length+1); assert(bytes); memset(bytes, 'x', length); bytes[length] = 0;
  json_object *message = json_object_new_object(); json_object_object_add(message, "role", json_object_new_string("user"));
  json_object_object_add(message, "content", json_object_new_string(bytes)); free(bytes);
  assert(!la_store_event(&s, "message", NULL, message, &e)); json_object_put(message);
  path(file, root, first, "journal.sqlite"); struct stat st; assert(!stat(file, &st) && (uint64_t)st.st_size <= s.quota.journal_bytes);
  la_store_close(&s);
  json_object *view = la_storage_view(root, index, wid, true, LA_QUOTA_MIN_BYTES, false, &e); assert(view);
  uint64_t charged = json_object_get_uint64(field(view, "charged_bytes")); json_object_put(view);
  assert(!la_store_open(&s, root, second, &e));
  uint64_t old_cap = s.quota.journal_bytes;
  assert(la_store_capacity(&s, 8*UINT64_C(1048576), 8*UINT64_C(1048576), &e) && s.storage_blocked);
  assert(s.quota.journal_bytes == old_cap);
  la_store_close(&s);
  view = la_storage_view(root, index, wid, false, 0, false, &e); assert(view && json_object_get_uint64(field(view, "charged_bytes")) == charged); json_object_put(view);

  /* A publication failure leaves a charged, visible creation, not an archive. */
  sql(index, "CREATE TEMP TRIGGER fail_publication BEFORE INSERT ON sessions BEGIN SELECT RAISE(FAIL,'injected publication failure'); END;");
  assert(la_session_create(root, index, wid, "Incomplete", root, id, &e)); sql(index, "DROP TRIGGER fail_publication");
  assert(scalar(index, "SELECT count(*) FROM session_creations") == 1 && la_storage_recorded(root, id));
  path(file, root, id, "owner.lock"); assert(!unlink(file)); /* interrupted before lock publication */
  remove_tracked(root, index, wid, id);
  assert(scalar(index, "SELECT count(*) FROM session_creations") == 0);

  /* An allocation before the index creation mark has no data yet; it too can
   * be explicitly removed by full identity without inventing a journal. */
  sql(index, "CREATE TEMP TRIGGER fail_creation BEFORE INSERT ON session_creations BEGIN SELECT RAISE(FAIL,'injected creation mark failure'); END;");
  assert(la_session_create(root, index, wid, "Unpublished", root, id, &e)); sql(index, "DROP TRIGGER fail_creation");
  path(file, root, id, ""); assert(access(file, F_OK) && la_storage_recorded(root, id)); remove_tracked(root, index, wid, id);

  /* Inconsistent unregistered history is preserved for operator inspection. */
  sql(index, "CREATE TEMP TRIGGER fail_publication BEFORE INSERT ON sessions BEGIN SELECT RAISE(FAIL,'injected publication failure'); END;");
  assert(la_session_create(root, index, wid, "Preserved", root, id, &e)); sql(index, "DROP TRIGGER fail_publication");
  path(file, root, id, "journal.sqlite"); sqlite3 *owned = NULL; assert(sqlite3_open_v2(file, &owned, SQLITE_OPEN_READWRITE | SQLITE_OPEN_NOFOLLOW, NULL) == SQLITE_OK);
  sql(owned, "INSERT INTO events(at_ms,kind,data) VALUES(0,'message','{\"role\":\"user\",\"content\":\"preserve unknown history\"}')");
  assert(sqlite3_close(owned) == SQLITE_OK && !la_session_remove(root, index, wid, id, NULL, &e));
  assert(!access(file, F_OK) && la_storage_recorded(root, id));
  assert(sqlite3_open_v2(file, &owned, SQLITE_OPEN_READWRITE | SQLITE_OPEN_NOFOLLOW, NULL) == SQLITE_OK);
  sql(owned, "DELETE FROM events WHERE kind='message'"); assert(sqlite3_close(owned) == SQLITE_OK); remove_tracked(root, index, wid, id);

  /* Actual owned creator crashes on both sides of initial data creation. */
  const char *tables[] = {"session_creations", "sessions"};
  for (size_t i = 0; i < 2; ++i) {
    assert(sqlite3_close(index) == SQLITE_OK); index = NULL;
    pid_t child = fork(); assert(child >= 0);
    if (!child) {
      sqlite3 *local = NULL; assert(!la_index_open(root, &local, &e));
      assert(sqlite3_create_function(local, "crash_here", 0, SQLITE_UTF8 | SQLITE_INNOCUOUS, NULL, crash, NULL, NULL) == SQLITE_OK);
      char trigger[256]; int n = snprintf(trigger, sizeof(trigger), "CREATE TEMP TRIGGER crash_creation AFTER INSERT ON %s BEGIN SELECT crash_here(); END", tables[i]); assert(n > 0 && (size_t)n < sizeof(trigger)); sql(local, trigger);
      (void)la_session_create(root, local, wid, "Owned crash", root, id, &e); _exit(99);
    }
    int status; assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 77);
    assert(!la_index_open(root, &index, &e)); view = la_storage_view(root, index, wid, false, 0, false, &e); assert(view);
    json_object *rows = field(view, "allocations"); bool found = false;
    for (size_t j = 0; j < json_object_array_length(rows); ++j) {
      json_object *row = json_object_array_get_idx(rows, j); const char *registration = la_string(row, "registration");
      if (!strcmp(registration, "unpublished") || !strcmp(registration, "incomplete")) { assert(!found); found = true; strcpy(id, la_string(row, "session")); }
    }
    assert(found); json_object_put(view); remove_tracked(root, index, wid, id);
  }
  /* Fill only a private fixture index. New identities/creations stop before
   * the reserved tail, while removal still has room to commit its receipts. */
  sql(index, "CREATE TABLE fixture_pressure(data BLOB)");
  uint64_t occupied = (scalar(index, "PRAGMA page_count")-scalar(index, "PRAGMA freelist_count"))*scalar(index, "PRAGMA page_size");
  uint64_t payload = LA_STORAGE_INDEX_BYTES-UINT64_C(131072)-occupied-UINT64_C(32768);
  sqlite3_stmt *fill = NULL; assert(sqlite3_prepare_v2(index, "INSERT INTO fixture_pressure VALUES(zeroblob(?))", -1, &fill, NULL) == SQLITE_OK);
  for (unsigned i = 0; i < 2; ++i) {
    sqlite3_bind_int64(fill, 1, (sqlite3_int64)(i ? payload-payload/2 : payload/2));
    assert(sqlite3_step(fill) == SQLITE_DONE); assert(sqlite3_reset(fill) == SQLITE_OK);
  }
  sqlite3_finalize(fill);
  assert(la_storage_index_admit(index, &e));
  char refused_workspace[LA_ID_BYTES]; assert(la_workspace(index, "/tmp/lie-agent-index-pressure-new-workspace", refused_workspace, &e));
  assert(la_session_create(root, index, wid, "Index pressure", root, id, &e)); remove_tracked(root, index, wid, id);
  remove_tracked(root, index, wid, first); remove_tracked(root, index, wid, second);
  view = la_storage_view(root, index, wid, false, 0, false, &e); assert(view);
  assert(json_object_get_uint64(field(view, "charged_bytes")) == LA_QUOTA_CONTROL_BYTES && json_object_get_boolean(field(view, "coverage_complete"))); json_object_put(view);
  assert(sqlite3_close(index) == SQLITE_OK && !nftw(root, cleanup, 16, FTW_DEPTH | FTW_PHYS));
  puts("Product storage passed: enforced page caps, shared accounting, publication failures, orphan cleanup and owned creator crashes."); return 0;
}
