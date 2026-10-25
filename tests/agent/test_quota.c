/* SPDX-License-Identifier: MIT */
/* Private allocator/database contracts. No model, GPU or installed service. */
#include "quota.h"
#include <assert.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define MIB UINT64_C(1048576)
static void sql(sqlite3 *db, const char *text) { assert(sqlite3_exec(db, text, NULL, NULL, NULL) == SQLITE_OK); }
static uint64_t scalar(sqlite3 *db, const char *text) {
  sqlite3_stmt *q = NULL; assert(sqlite3_prepare_v2(db, text, -1, &q, NULL) == SQLITE_OK);
  assert(sqlite3_step(q) == SQLITE_ROW); uint64_t n = (uint64_t)sqlite3_column_int64(q, 0); sqlite3_finalize(q); return n;
}
static json_object *field(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static uint64_t charged(sqlite3 *db, const char *wid, bool warning) {
  la_error e = {{0}}; json_object *o = la_quota_status(db, wid, &e); assert(o);
  assert(json_object_get_int(field(o, "schema")) == 1 && !strcmp(la_string(o, "workspace"), wid));
  assert(json_object_get_boolean(field(o, "warning")) == warning);
  uint64_t bytes = json_object_get_uint64(field(o, "charged_bytes"));
  assert(bytes+json_object_get_uint64(field(o, "remaining_bytes")) == json_object_get_uint64(field(o, "limit_bytes")));
  json_object_put(o); return bytes;
}
static sqlite3 *journal_open(const char *path) {
  la_error e = {{0}}; int fd = la_private_file(path, &e); assert(fd >= 0); close(fd);
  sqlite3 *db = NULL; assert(sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_NOFOLLOW, NULL) == SQLITE_OK);
  sql(db, "PRAGMA journal_mode=DELETE;PRAGMA synchronous=FULL;"); return db;
}
static int cleanup(const char *path, const struct stat *st, int type, struct FTW *where) {
  (void)st; (void)type; (void)where; return remove(path);
}
static void crash(sqlite3_context *context, int count, sqlite3_value **values) { (void)context; (void)count; (void)values; _exit(77); }
static void crash_allocator(const char *root, const char *wid, const char *id, uint64_t bytes, bool during) {
  pid_t child = fork(); assert(child >= 0);
  if (!child) {
    la_error e = {{0}}; sqlite3 *db = NULL; la_quota allocation;
    assert(!la_quota_open(root, &db, &e) && !la_quota_claim(&allocation, db, wid, id, false, 0, 0, &e));
    if (during) {
      assert(sqlite3_create_function(db, "crash_here", 0, SQLITE_UTF8 | SQLITE_INNOCUOUS, NULL, crash, NULL, NULL) == SQLITE_OK);
      sql(db, "CREATE TEMP TRIGGER crash_growth AFTER UPDATE ON quota_allocations BEGIN SELECT crash_here(); END;");
    }
    assert(!la_quota_grow(&allocation, bytes, allocation.blob_bytes, &e)); _exit(77);
  }
  int status; assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 77);
}

int main(void) {
  char root[] = "/tmp/lie-agent-quota-XXXXXX"; assert(mkdtemp(root)); la_error e = {{0}}; sqlite3 *db = NULL;
  char wid[LA_ID_BYTES], peer[LA_ID_BYTES], id[LA_ID_BYTES], other[LA_ID_BYTES], third[LA_ID_BYTES];
  assert(!la_id(wid, &e) && !la_id(peer, &e) && !la_id(id, &e) && !la_id(other, &e) && !la_id(third, &e));
  assert(!la_quota_open(root, &db, &e) && !la_quota_workspace(db, wid, false, 0, &e));
  assert(charged(db, wid, false) == LA_QUOTA_CONTROL_BYTES);
  assert(la_quota_workspace(db, wid, true, LA_QUOTA_MIN_BYTES-1, &e));
  assert(!la_quota_workspace(db, wid, true, LA_QUOTA_MIN_BYTES, &e));
  la_quota one, two, missing;
  assert(la_quota_claim(&missing, db, wid, id, false, 0, 0, &e));
  assert(!la_quota_claim(&one, db, wid, id, true, 1, 0, &e));
  assert(one.journal_bytes == LA_QUOTA_JOURNAL_CHUNK && !one.blob_bytes);
  assert(!la_quota_claim(&two, db, wid, other, true, 1, 0, &e));
  assert(la_quota_claim(&missing, db, wid, id, true, 1, 0, &e));
  assert(la_quota_claim(&missing, db, peer, id, false, 0, 0, &e));
  assert(la_quota_grow(&one, UINT64_MAX, 0, &e) && la_quota_grow(&one, 0, UINT64_MAX, &e));
  assert(!la_quota_grow(&one, MIB, 4*MIB, &e));
  assert(!la_quota_grow(&two, 1, 20*MIB, &e));
  uint64_t full = charged(db, wid, true);
  assert(full == LA_QUOTA_CONTROL_BYTES+4*MIB+4*MIB+4*LA_QUOTA_JOURNAL_CHUNK+20*MIB);
  assert(la_quota_claim(&missing, db, wid, third, true, 1, 4*MIB, &e) && missing.refused);
  assert(charged(db, wid, true) == full);
  assert(la_quota_grow(&one, 2*MIB, 4*MIB, &e) && one.refused);
  assert(la_quota_workspace(db, wid, true, LA_QUOTA_MIN_BYTES-1, &e));
  assert(!la_quota_workspace(db, peer, false, 0, &e));
  assert(!la_quota_claim(&missing, db, peer, third, true, 4*MIB, 32*MIB, &e));
  assert(charged(db, wid, true) == full); /* Other projects have independent budgets. */
  assert(!la_quota_release(db, wid, other, two.nonce, &e));
  assert(!la_quota_release(db, wid, other, two.nonce, &e));
  assert(!la_quota_claim(&two, db, wid, other, true, 1, 0, &e));
  assert(!la_quota_grow(&one, 1, 0, &e) && one.journal_bytes == MIB && one.blob_bytes == 4*MIB);
  sql(db, "CREATE TEMP TRIGGER fail_growth BEFORE UPDATE ON quota_allocations BEGIN SELECT RAISE(FAIL,'injected quota update failure'); END;");
  uint64_t before = charged(db, wid, false); assert(la_quota_grow(&one, 2*MIB, 8*MIB, &e));
  assert(charged(db, wid, false) == before && one.journal_bytes == MIB && one.blob_bytes == 4*MIB);
  sql(db, "DROP TRIGGER fail_growth;");
  la_quota stale = two;
  char saved_nonce[LA_ID_BYTES]; strcpy(saved_nonce, two.nonce);
  assert(!la_quota_release(db, wid, other, saved_nonce, &e));
  assert(!la_quota_claim(&two, db, wid, other, true, 1, 0, &e) && strcmp(saved_nonce, two.nonce));
  assert(la_quota_release(db, wid, other, saved_nonce, &e));
  assert(la_quota_grow(&stale, MIB, MIB, &e));
  assert(la_quota_release(db, peer, other, two.nonce, &e));

  /* A committed cap is a real SQLite file ceiling, not a reported estimate. */
  char path[LA_PATH_LIMIT]; assert(!la_join(path, root, "private-journal.sqlite", &e)); sqlite3 *journal = journal_open(path);
  sql(journal, "CREATE TABLE payload(data BLOB);");
  assert(!la_quota_sqlite_limit(&two, journal, &e));
  assert(scalar(journal, "PRAGMA max_page_count") == two.journal_bytes/4096);
  assert(sqlite3_exec(journal, "INSERT INTO payload VALUES(zeroblob(262144));", NULL, NULL, NULL) == SQLITE_FULL);
  assert(scalar(journal, "SELECT count(*) FROM payload") == 0);
  assert(!la_quota_sqlite_need(&two, journal, 262144, 0, &e));
  sql(journal, "INSERT INTO payload VALUES(zeroblob(262144));");
  assert(scalar(journal, "PRAGMA page_count")*4096 <= two.journal_bytes);
  uint64_t original = two.journal_bytes;
  sql(journal, "BEGIN IMMEDIATE;");
  assert(!la_quota_sqlite_need(&two, journal, 786432, 0, &e));
  sql(journal, "INSERT INTO payload VALUES(zeroblob(786432));ROLLBACK;");
  assert(two.journal_bytes > original && scalar(journal, "SELECT count(*) FROM payload") == 1);
  assert(scalar(journal, "PRAGMA max_page_count") == two.journal_bytes/4096);
  la_quota fresh; assert(!la_quota_claim(&fresh, db, wid, other, false, 0, 0, &e) && fresh.journal_bytes == two.journal_bytes);
  assert(!la_quota_reduce(&two, journal, 0, &e) && two.journal_bytes < original);
  assert(scalar(journal, "PRAGMA max_page_count") == two.journal_bytes/4096);

  /* The allocator commits independently: both interruption directions fail
   * conservatively. No inherited live SQLite handles are used by children. */
  uint64_t committed = two.journal_bytes;
  assert(sqlite3_close(journal) == SQLITE_OK && sqlite3_close(db) == SQLITE_OK); journal = db = NULL;
  crash_allocator(root, wid, other, committed+MIB, true);
  assert(!la_quota_open(root, &db, &e) && !la_quota_claim(&two, db, wid, other, false, 0, 0, &e));
  assert(two.journal_bytes == committed); assert(sqlite3_close(db) == SQLITE_OK); db = NULL;
  crash_allocator(root, wid, other, committed+MIB, false);
  assert(!la_quota_open(root, &db, &e) && !la_quota_claim(&two, db, wid, other, false, 0, 0, &e));
  assert(two.journal_bytes == committed+MIB); journal = journal_open(path);
  assert(!la_quota_sqlite_limit(&two, journal, &e) && scalar(journal, "PRAGMA max_page_count") == two.journal_bytes/4096);
  assert(sqlite3_close(journal) == SQLITE_OK && sqlite3_close(db) == SQLITE_OK); db = journal = NULL;

  /* Two independent processes cannot each consume the same remaining bytes. */
  char race[LA_ID_BYTES], racer[2][LA_ID_BYTES]; assert(!la_id(race, &e) && !la_id(racer[0], &e) && !la_id(racer[1], &e));
  assert(!la_quota_open(root, &db, &e) && !la_quota_workspace(db, race, true, LA_QUOTA_MIN_BYTES, &e));
  assert(sqlite3_close(db) == SQLITE_OK); db = NULL;
  int gate[2]; assert(!pipe(gate)); pid_t children[2];
  for (size_t i = 0; i < 2; ++i) {
    children[i] = fork(); assert(children[i] >= 0);
    if (!children[i]) {
      close(gate[1]); char start; assert(read(gate[0], &start, 1) == 1); close(gate[0]);
      sqlite3 *own = NULL; la_quota allocation;
      assert(!la_quota_open(root, &own, &e));
      int rc = la_quota_claim(&allocation, own, race, racer[i], true, 1, 20*MIB, &e);
      assert(!rc || allocation.refused); assert(sqlite3_close(own) == SQLITE_OK); _exit(rc ? 3 : 0);
    }
  }
  close(gate[0]); assert(write(gate[1], "go", 2) == 2); close(gate[1]); unsigned successes = 0, refusals = 0;
  for (size_t i = 0; i < 2; ++i) { int status; assert(waitpid(children[i], &status, 0) == children[i] && WIFEXITED(status));
    if (WEXITSTATUS(status) == 0) ++successes; else { assert(WEXITSTATUS(status) == 3); ++refusals; } }
  assert(successes == 1 && refusals == 1);
  assert(!la_quota_open(root, &db, &e));
  assert(charged(db, race, true) == LA_QUOTA_CONTROL_BYTES+20*MIB+4*LA_QUOTA_JOURNAL_CHUNK);
  assert(!la_quota_workspace(db, race, true, LA_QUOTA_DEFAULT_BYTES, &e));
  assert(charged(db, race, false) == LA_QUOTA_CONTROL_BYTES+20*MIB+4*LA_QUOTA_JOURNAL_CHUNK);
  /* Count admission refuses before exceeding the inventory's bounded size. */
  char bounded[LA_ID_BYTES]; assert(!la_id(bounded, &e) && !la_quota_workspace(db, bounded, false, 0, &e));
  sqlite3_stmt *seed = NULL;
  assert(sqlite3_prepare_v2(db, "WITH RECURSIVE n(v) AS (VALUES(1) UNION ALL SELECT v+1 FROM n WHERE v<8192) INSERT INTO quota_allocations(session,workspace,nonce,journal_bytes,blob_bytes,created_ms,updated_ms) SELECT printf('%032x',v),?,printf('%032x',v),0,0,0,0 FROM n", -1, &seed, NULL) == SQLITE_OK);
  sqlite3_bind_text(seed, 1, bounded, -1, SQLITE_TRANSIENT); assert(sqlite3_step(seed) == SQLITE_DONE); sqlite3_finalize(seed);
  json_object *inventory = la_quota_status(db, bounded, &e); assert(inventory && json_object_array_length(field(inventory, "allocations")) == LA_QUOTA_ROWS); json_object_put(inventory);
  assert(!la_id(id, &e) && la_quota_claim(&one, db, bounded, id, true, 0, 0, &e));
  assert(charged(db, bounded, false) == LA_QUOTA_CONTROL_BYTES);
  la_quota invalid = {0}; journal = journal_open(path);
  uint64_t old_limit = scalar(journal, "PRAGMA max_page_count");
  assert(la_quota_sqlite_limit(&invalid, journal, &e) && la_quota_sqlite_need(&invalid, journal, 1, 0, &e) && la_quota_reduce(&invalid, journal, 0, &e));
  assert(scalar(journal, "PRAGMA max_page_count") == old_limit && sqlite3_close(journal) == SQLITE_OK);
  assert(sqlite3_close(db) == SQLITE_OK);
  /* An unsupported private ledger version is refused without downgrading it. */
  char incompatible[LA_PATH_LIMIT], file[LA_PATH_LIMIT]; assert(!la_join(incompatible, root, "incompatible", &e) && !la_private_dir(incompatible, &e));
  assert(!la_join(file, incompatible, "quota.sqlite", &e)); journal = journal_open(file); sql(journal, "PRAGMA user_version=99;");
  assert(sqlite3_close(journal) == SQLITE_OK && la_quota_open(incompatible, &db, &e) && !db);
  journal = journal_open(file); assert(scalar(journal, "PRAGMA user_version") == 99); assert(sqlite3_close(journal) == SQLITE_OK);
  char foreign[LA_PATH_LIMIT]; assert(!la_join(foreign, root, "foreign", &e) && !la_private_dir(foreign, &e));
  assert(!la_join(file, foreign, "quota.sqlite", &e)); journal = journal_open(file); sql(journal, "CREATE TABLE unrelated(value TEXT);INSERT INTO unrelated VALUES('preserve');");
  assert(sqlite3_close(journal) == SQLITE_OK && la_quota_open(foreign, &db, &e) && !db);
  journal = journal_open(file); assert(scalar(journal, "SELECT count(*) FROM unrelated") == 1 && scalar(journal, "PRAGMA user_version") == 0); assert(sqlite3_close(journal) == SQLITE_OK);
  assert(!nftw(root, cleanup, 16, FTW_DEPTH | FTW_PHYS));
  puts("Quota allocator passed: shared durable reservations, bounds, SQLite caps, rollback, owned crashes and cross-process admission.");
  return 0;
}
