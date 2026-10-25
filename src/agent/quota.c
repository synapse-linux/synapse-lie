/* SPDX-License-Identifier: MIT */
#include "quota.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int sql(sqlite3 *db, const char *text, la_error *e) {
  if (sqlite3_exec(db, text, NULL, NULL, NULL) == SQLITE_OK) return 0;
  la_fail(e, "Storage quota registry: %s", sqlite3_errmsg(db)); return -1;
}
static sqlite3_stmt *query(sqlite3 *db, const char *text, la_error *e) {
  sqlite3_stmt *q = NULL;
  if (sqlite3_prepare_v2(db, text, -1, &q, NULL) != SQLITE_OK) la_fail(e, "Storage quota registry: %s", sqlite3_errmsg(db));
  return q;
}
static void bind(sqlite3_stmt *q, int n, const char *text) { sqlite3_bind_text(q, n, text, -1, SQLITE_TRANSIENT); }
static int done(sqlite3 *db, sqlite3_stmt *q, la_error *e) {
  int status = sqlite3_step(q); sqlite3_finalize(q);
  if (status == SQLITE_DONE) return 0;
  la_fail(e, "Storage quota registry: %s", sqlite3_errmsg(db)); return -1;
}
static int scalar(sqlite3 *db, const char *text, uint64_t *out, la_error *e) {
  sqlite3_stmt *q = query(db, text, e); int status = q ? sqlite3_step(q) : SQLITE_ERROR;
  bool valid = status == SQLITE_ROW && sqlite3_column_type(q, 0) == SQLITE_INTEGER && sqlite3_column_int64(q, 0) >= 0;
  if (valid) *out = (uint64_t)sqlite3_column_int64(q, 0);
  sqlite3_finalize(q);
  if (!valid) la_fail(e, "Cannot verify integer storage quota or SQLite capacity");
  return valid ? 0 : -1;
}
static bool rounded(uint64_t bytes, uint64_t chunk, uint64_t *out) {
  if (bytes > LA_QUOTA_MAX_BYTES || bytes > UINT64_MAX-(chunk-1)) return false;
  *out = ((bytes+chunk-1)/chunk)*chunk; return *out <= LA_QUOTA_MAX_BYTES;
}
static bool capacities(uint64_t journal, uint64_t blobs, uint64_t *charge) {
  if (journal > LA_QUOTA_MAX_BYTES/LA_QUOTA_JOURNAL_FACTOR || blobs > LA_QUOTA_MAX_BYTES ||
      journal*LA_QUOTA_JOURNAL_FACTOR > LA_QUOTA_MAX_BYTES-blobs) return false;
  *charge = journal*LA_QUOTA_JOURNAL_FACTOR+blobs; return true;
}
static bool valid_allocation(const la_quota *allocation) {
  return allocation && allocation->db && la_valid_id(allocation->workspace) &&
    la_valid_id(allocation->session) && la_valid_id(allocation->nonce);
}
int la_quota_open(const char *root, sqlite3 **out, la_error *e) {
  *out = NULL; char path[LA_PATH_LIMIT];
  if (la_private_dir(root, e) || la_join(path, root, "quota.sqlite", e)) return -1;
  int fd = la_private_file(path, e); if (fd < 0) return -1; close(fd);
  if (sqlite3_open_v2(path, out, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX | SQLITE_OPEN_NOFOLLOW, NULL) != SQLITE_OK) goto fail;
  sqlite3_busy_timeout(*out, 1000); sqlite3_limit(*out, SQLITE_LIMIT_LENGTH, LA_MESSAGE_LIMIT+4096);
  sqlite3_db_config(*out, SQLITE_DBCONFIG_DEFENSIVE, 1, NULL);
  uint64_t version, limit, page, application, tables;
  if (scalar(*out, "PRAGMA user_version", &version, e) || scalar(*out, "PRAGMA application_id", &application, e) ||
      (version != 0 && version != 1) || (version == 1 && application != UINT64_C(0x4c415154))) {
    la_fail(e, "Unsupported quota registry identity or schema"); goto fail;
  }
  if (!version && (application || scalar(*out, "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'", &tables, e) || tables)) {
    la_fail(e, "Uninitialized quota registry contains unrelated state"); goto fail;
  }
  if (scalar(*out, "PRAGMA page_size", &page, e) || page != 4096) { la_fail(e, "Quota registry requires 4096-byte SQLite pages"); goto fail; }
  if (sql(*out, "PRAGMA foreign_keys=ON;PRAGMA journal_mode=DELETE;PRAGMA synchronous=FULL;PRAGMA trusted_schema=OFF;", e)) goto fail;
  if (scalar(*out, "PRAGMA max_page_count=2048", &limit, e) || limit > 2048 ||
      sql(*out, "BEGIN IMMEDIATE;"
        "CREATE TABLE IF NOT EXISTS quota_workspaces(id TEXT PRIMARY KEY,limit_bytes INTEGER NOT NULL CHECK(limit_bytes BETWEEN 67108864 AND 1099511627776),revision INTEGER NOT NULL CHECK(revision>0));"
        "CREATE TABLE IF NOT EXISTS quota_allocations(session TEXT PRIMARY KEY,workspace TEXT NOT NULL REFERENCES quota_workspaces(id),nonce TEXT NOT NULL,"
        "journal_bytes INTEGER NOT NULL CHECK(journal_bytes BETWEEN 0 AND 274877906944),blob_bytes INTEGER NOT NULL CHECK(blob_bytes BETWEEN 0 AND 1099511627776),"
        "created_ms INTEGER NOT NULL,updated_ms INTEGER NOT NULL);"
        "CREATE INDEX IF NOT EXISTS quota_workspace_allocations ON quota_allocations(workspace);"
        "PRAGMA application_id=0x4c415154;PRAGMA user_version=1;COMMIT;", e)) goto fail;
  return 0;
fail:
  if (!e->text[0]) la_fail(e, "Cannot open the private storage quota registry");
  sqlite3_close(*out); *out = NULL; return -1;
}
static int budget(sqlite3 *db, const char *wid, const char *except, uint64_t *limit, uint64_t *used, la_error *e) {
  sqlite3_stmt *q = query(db, "SELECT limit_bytes FROM quota_workspaces WHERE id=?", e);
  if (!q) return -1;
  bind(q, 1, wid); int status = sqlite3_step(q);
  bool valid = status == SQLITE_ROW && sqlite3_column_type(q, 0) == SQLITE_INTEGER && sqlite3_column_int64(q, 0) >= (int64_t)LA_QUOTA_MIN_BYTES &&
    sqlite3_column_int64(q, 0) <= (int64_t)LA_QUOTA_MAX_BYTES;
  if (valid) *limit = (uint64_t)sqlite3_column_int64(q, 0);
  sqlite3_finalize(q);
  if (!valid) { la_fail(e, "Workspace quota policy is missing or invalid"); return -1; }
  q = query(db, "SELECT journal_bytes,blob_bytes FROM quota_allocations WHERE workspace=? AND session!=?", e);
  if (!q) return -1;
  bind(q, 1, wid); bind(q, 2, except ? except : ""); *used = LA_QUOTA_CONTROL_BYTES; size_t count = 0;
  while ((status = sqlite3_step(q)) == SQLITE_ROW) {
    uint64_t charge;
    int64_t journal = sqlite3_column_int64(q, 0), blob = sqlite3_column_int64(q, 1);
    if (sqlite3_column_type(q, 0) != SQLITE_INTEGER || sqlite3_column_type(q, 1) != SQLITE_INTEGER || journal < 0 || blob < 0 ||
        !capacities((uint64_t)journal, (uint64_t)blob, &charge) || charge > LA_QUOTA_MAX_BYTES-*used || ++count > LA_QUOTA_ROWS) { status = SQLITE_ERROR; break; }
    *used += charge;
  }
  sqlite3_finalize(q);
  if (status != SQLITE_DONE) { la_fail(e, "Storage quota allocations exceed their numeric or entry bounds"); return -1; }
  return 0;
}
int la_quota_workspace(sqlite3 *db, const char *wid, bool configure, uint64_t bytes, la_error *e) {
  if (!la_valid_id(wid) || (configure && (bytes < LA_QUOTA_MIN_BYTES || bytes > LA_QUOTA_MAX_BYTES))) {
    la_fail(e, "Quota must be 64 MiB..1 TiB with a complete workspace ID"); return -1;
  }
  if (sql(db, "BEGIN IMMEDIATE", e)) return -1;
  sqlite3_stmt *q = query(db, "INSERT INTO quota_workspaces(id,limit_bytes,revision) VALUES(?,?,1) ON CONFLICT(id) DO NOTHING", e); int rc = -1;
  if (q) { bind(q, 1, wid); sqlite3_bind_int64(q, 2, (sqlite3_int64)(configure ? bytes : LA_QUOTA_DEFAULT_BYTES)); rc = done(db, q, e); }
  if (!rc && configure) {
    uint64_t limit, used;
    rc = budget(db, wid, NULL, &limit, &used, e);
    if (!rc && used > bytes) { la_fail(e, "Quota cannot be lowered below committed storage reservations"); rc = -1; }
    q = !rc ? query(db, "UPDATE quota_workspaces SET limit_bytes=?,revision=revision+1 WHERE id=? AND revision<9223372036854775807", e) : NULL;
    if (q) {
      sqlite3_bind_int64(q, 1, (sqlite3_int64)bytes); bind(q, 2, wid); rc = done(db, q, e);
      if (!rc && sqlite3_changes(db) != 1) { la_fail(e, "Quota policy revision exhausted"); rc = -1; }
    } else rc = -1;
  }
  if (!rc) rc = sql(db, "COMMIT", e);
  if (rc) sql(db, "ROLLBACK", NULL);
  return rc;
}
static int load(la_quota *allocation, sqlite3 *db, const char *wid, const char *id, const char *nonce, la_error *e) {
  sqlite3_stmt *q = query(db, "SELECT workspace,nonce,journal_bytes,blob_bytes FROM quota_allocations WHERE session=?", e); if (!q) return -1;
  bind(q, 1, id); int status = sqlite3_step(q); uint64_t charge = 0;
  const char *workspace = status == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
  const char *saved_nonce = status == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 1) : NULL;
  int64_t journal = status == SQLITE_ROW ? sqlite3_column_int64(q, 2) : -1, blobs = status == SQLITE_ROW ? sqlite3_column_int64(q, 3) : -1;
  bool valid = workspace && !strcmp(workspace, wid) && la_valid_id(saved_nonce) && (!nonce || !strcmp(nonce, saved_nonce)) &&
    journal >= 0 && blobs >= 0 && sqlite3_column_type(q, 2) == SQLITE_INTEGER && sqlite3_column_type(q, 3) == SQLITE_INTEGER &&
    capacities((uint64_t)journal, (uint64_t)blobs, &charge);
  if (valid) {
    allocation->db = db; strcpy(allocation->workspace, wid); strcpy(allocation->session, id); strcpy(allocation->nonce, saved_nonce);
    allocation->journal_bytes = (uint64_t)journal; allocation->blob_bytes = (uint64_t)blobs; allocation->refused = false;
  }
  sqlite3_finalize(q);
  if (!valid) la_fail(e, "Storage allocation is absent, incompatible or belongs to another workspace/incarnation");
  return valid ? 0 : -1;
}
int la_quota_claim(la_quota *allocation, sqlite3 *db, const char *wid, const char *id, bool create,
                     uint64_t journal, uint64_t blobs, la_error *e) {
  memset(allocation, 0, sizeof(*allocation)); uint64_t j, b, charge;
  if (!la_valid_id(wid) || !la_valid_id(id) || !rounded(journal, LA_QUOTA_JOURNAL_CHUNK, &j) ||
      !rounded(blobs, LA_QUOTA_BLOB_CHUNK, &b) || !capacities(j, b, &charge)) { la_fail(e, "Invalid quota allocation request"); return -1; }
  if (!create) return load(allocation, db, wid, id, NULL, e);
  if (sql(db, "BEGIN IMMEDIATE", e)) return -1;
  uint64_t limit = 0, used = 0; int rc = budget(db, wid, NULL, &limit, &used, e); char nonce[LA_ID_BYTES];
  if (!rc && (used > limit || charge > limit-used)) { allocation->refused = true; la_fail(e, "Workspace storage quota has no capacity for this session"); rc = -1; }
  if (!rc) rc = la_id(nonce, e);
  sqlite3_stmt *q = !rc ? query(db, "INSERT INTO quota_allocations(session,workspace,nonce,journal_bytes,blob_bytes,created_ms,updated_ms) SELECT ?,?,?,?,?,?,? WHERE (SELECT count(*) FROM quota_allocations WHERE workspace=?)<8192", e) : NULL;
  if (q) {
    bind(q, 1, id); bind(q, 2, wid); bind(q, 3, nonce); sqlite3_bind_int64(q, 4, (sqlite3_int64)j); sqlite3_bind_int64(q, 5, (sqlite3_int64)b);
    sqlite3_bind_int64(q, 6, la_now_ms()); sqlite3_bind_int64(q, 7, la_now_ms()); bind(q, 8, wid); rc = done(db, q, e);
    if (!rc && sqlite3_changes(db) != 1) { la_fail(e, "Workspace storage allocation count ceiling reached"); rc = -1; }
  } else rc = -1;
  if (!rc) rc = sql(db, "COMMIT", e);
  if (rc) { sql(db, "ROLLBACK", NULL); return -1; }
  return load(allocation, db, wid, id, nonce, e);
}
static int resize(la_quota *allocation, uint64_t journal, uint64_t blobs, bool reduce, la_error *e) {
  uint64_t j, b, charge;
  if (!valid_allocation(allocation)) { la_fail(e, "Missing valid session storage allocation"); return -1; }
  allocation->refused = false;
  if (!rounded(journal, LA_QUOTA_JOURNAL_CHUNK, &j) || !rounded(blobs, LA_QUOTA_BLOB_CHUNK, &b) ||
      !capacities(j, b, &charge)) { la_fail(e, "Invalid storage quota growth"); return -1; }
  sqlite3 *db = allocation->db; if (sql(db, "BEGIN IMMEDIATE", e)) return -1;
  la_quota current = {0}; int rc = load(&current, db, allocation->workspace, allocation->session, allocation->nonce, e);
  if (!rc && reduce && (j > current.journal_bytes || b > current.blob_bytes)) { la_fail(e, "Storage trimming cannot grow a committed cap"); rc = -1; }
  if (!rc && !reduce) {
    if (j < current.journal_bytes) j = current.journal_bytes;
    if (b < current.blob_bytes) b = current.blob_bytes;
  }
  if (!rc && !capacities(j, b, &charge)) { la_fail(e, "Storage quota capacity arithmetic overflow"); rc = -1; }
  uint64_t limit = 0, used = 0;
  if (!rc) rc = budget(db, allocation->workspace, allocation->session, &limit, &used, e);
  if (!rc && (used > limit || charge > limit-used)) { allocation->refused = true; la_fail(e, "Workspace storage quota exhausted; inspect storage and remove settled sessions"); rc = -1; }
  if (!rc && j == current.journal_bytes && b == current.blob_bytes) {
    rc = sql(db, "COMMIT", e);
    if (rc) { sql(db, "ROLLBACK", NULL); return -1; }
    allocation->journal_bytes = j; allocation->blob_bytes = b; return 0;
  }
  sqlite3_stmt *q = !rc ? query(db, "UPDATE quota_allocations SET journal_bytes=?,blob_bytes=?,updated_ms=? WHERE session=? AND workspace=? AND nonce=?", e) : NULL;
  if (q) {
    sqlite3_bind_int64(q, 1, (sqlite3_int64)j); sqlite3_bind_int64(q, 2, (sqlite3_int64)b); sqlite3_bind_int64(q, 3, la_now_ms());
    bind(q, 4, allocation->session); bind(q, 5, allocation->workspace); bind(q, 6, allocation->nonce); rc = done(db, q, e);
    if (!rc && sqlite3_changes(db) != 1) { la_fail(e, "Storage allocation changed while reserving capacity"); rc = -1; }
  } else rc = -1;
  if (!rc) rc = sql(db, "COMMIT", e);
  if (rc) { sql(db, "ROLLBACK", NULL); return -1; }
  allocation->journal_bytes = j; allocation->blob_bytes = b; return 0;
}
int la_quota_grow(la_quota *allocation, uint64_t journal, uint64_t blobs, la_error *e) { return resize(allocation, journal, blobs, false, e); }
static int page_size(sqlite3 *db, uint64_t *out, la_error *e) {
  if (scalar(db, "PRAGMA main.page_size", out, e) || *out < 512 || *out > 65536 || (*out & (*out-1))) {
    la_fail(e, "Unsupported SQLite page size for bounded session storage"); return -1;
  }
  return 0;
}
static int apply(sqlite3 *db, uint64_t bytes, la_error *e) {
  uint64_t page, actual; if (page_size(db, &page, e) || bytes < page) { la_fail(e, "Journal reservation is below one SQLite page"); return -1; }
  char text[96]; snprintf(text, sizeof(text), "PRAGMA main.max_page_count=%llu", (unsigned long long)(bytes/page));
  if (scalar(db, text, &actual, e) || actual != bytes/page) { la_fail(e, "Existing SQLite journal exceeds its committed reservation"); return -1; }
  return 0;
}
int la_quota_sqlite_limit(la_quota *allocation, sqlite3 *db, la_error *e) {
  if (!valid_allocation(allocation) || !db || allocation->db == db) { la_fail(e, "Journal and quota registry require distinct valid connections"); return -1; }
  la_quota current = {0};
  if (load(&current, allocation->db, allocation->workspace, allocation->session, allocation->nonce, e) || apply(db, current.journal_bytes, e)) return -1;
  *allocation = current; return 0;
}
int la_quota_sqlite_need(la_quota *allocation, sqlite3 *db, uint64_t payload, uint64_t blobs, la_error *e) {
  if (!valid_allocation(allocation) || !db || allocation->db == db) { la_fail(e, "Journal and quota registry require distinct valid connections"); return -1; }
  uint64_t page, pages, free_pages;
  if (page_size(db, &page, e) || scalar(db, "PRAGMA main.page_count", &pages, e) || scalar(db, "PRAGMA main.freelist_count", &free_pages, e) ||
      free_pages > pages || pages > LA_QUOTA_MAX_BYTES/page || payload > (LA_QUOTA_MAX_BYTES-UINT64_C(65536))/4) {
    la_fail(e, "Cannot plan bounded SQLite journal growth"); return -1;
  }
  uint64_t need = (pages-free_pages)*page, extra = 4*payload+UINT64_C(65536);
  if (need > LA_QUOTA_MAX_BYTES-extra) { la_fail(e, "Storage quota planning overflow"); return -1; }
  need += extra; if (need < pages*page) need = pages*page;
  if (la_quota_grow(allocation, need, blobs, e)) return -1;
  return la_quota_sqlite_limit(allocation, db, e);
}
int la_quota_reduce(la_quota *allocation, sqlite3 *db, uint64_t blobs, la_error *e) {
  if (!valid_allocation(allocation) || !db || allocation->db == db) { la_fail(e, "Journal and quota registry require distinct valid connections"); return -1; }
  uint64_t page, pages, bytes;
  if (page_size(db, &page, e) || scalar(db, "PRAGMA main.page_count", &pages, e) || pages > LA_QUOTA_MAX_BYTES/page ||
      !rounded(pages*page, LA_QUOTA_JOURNAL_CHUNK, &bytes) || apply(db, bytes, e)) return -1;
  return resize(allocation, bytes, blobs, true, e);
}
int la_quota_release(sqlite3 *db, const char *wid, const char *id, const char *nonce, la_error *e) {
  if (!la_valid_id(wid) || !la_valid_id(id) || !la_valid_id(nonce)) { la_fail(e, "Invalid quota release identity"); return -1; }
  if (sql(db, "BEGIN IMMEDIATE", e)) return -1;
  sqlite3_stmt *q = query(db, "SELECT count(*) FROM quota_allocations WHERE session=?", e); int rc = -1;
  if (q) {
    bind(q, 1, id); int status = sqlite3_step(q); rc = status == SQLITE_ROW && sqlite3_column_int64(q, 0) == 0 ? 0 : 1; sqlite3_finalize(q);
    if (status != SQLITE_ROW) rc = -1;
  }
  if (rc == 1) {
    la_quota current = {0}; rc = load(&current, db, wid, id, nonce, e);
    q = !rc ? query(db, "DELETE FROM quota_allocations WHERE session=? AND workspace=? AND nonce=?", e) : NULL;
    if (q) { bind(q, 1, id); bind(q, 2, wid); bind(q, 3, nonce); rc = done(db, q, e); } else rc = -1;
  }
  if (!rc) rc = sql(db, "COMMIT", e);
  if (rc) { sql(db, "ROLLBACK", NULL); if (!e->text[0]) la_fail(e, "Cannot release storage allocation"); }
  return rc;
}
json_object *la_quota_status(sqlite3 *db, const char *wid, la_error *e) {
  if (!la_valid_id(wid) || sql(db, "BEGIN", e)) return NULL;
  uint64_t limit, used; json_object *answer = NULL, *rows = NULL;
  if (budget(db, wid, NULL, &limit, &used, e)) goto done;
  sqlite3_stmt *q = query(db, "SELECT session,nonce,journal_bytes,blob_bytes FROM quota_allocations WHERE workspace=? ORDER BY session", e);
  if (!q) goto done;
  bind(q, 1, wid); rows = json_object_new_array(); int status;
  while ((status = sqlite3_step(q)) == SQLITE_ROW) {
    const char *id = (const char *)sqlite3_column_text(q, 0), *nonce = (const char *)sqlite3_column_text(q, 1);
    if (!la_valid_id(id) || !la_valid_id(nonce) || json_object_array_length(rows) >= LA_QUOTA_ROWS) { status = SQLITE_ERROR; break; }
    json_object *row = json_object_new_object(); json_object_object_add(row, "session", json_object_new_string(id));
    json_object_object_add(row, "allocation", json_object_new_string(nonce));
    json_object_object_add(row, "journal_limit_bytes", json_object_new_int64(sqlite3_column_int64(q, 2)));
    json_object_object_add(row, "blob_limit_bytes", json_object_new_int64(sqlite3_column_int64(q, 3))); json_object_array_add(rows, row);
  }
  sqlite3_finalize(q); if (status != SQLITE_DONE) { la_fail(e, "Cannot read bounded storage allocation inventory"); goto done; }
  answer = json_object_new_object(); json_object_object_add(answer, "schema", json_object_new_int(1));
  json_object_object_add(answer, "workspace", json_object_new_string(wid)); json_object_object_add(answer, "limit_bytes", json_object_new_uint64(limit));
  json_object_object_add(answer, "charged_bytes", json_object_new_uint64(used));
  json_object_object_add(answer, "remaining_bytes", json_object_new_uint64(used < limit ? limit-used : 0));
  json_object_object_add(answer, "warning", json_object_new_boolean(used >= limit-(limit/5)));
  json_object_object_add(answer, "control_allowance_bytes", json_object_new_uint64(LA_QUOTA_CONTROL_BYTES));
  json_object_object_add(answer, "journal_allowance_factor", json_object_new_int(LA_QUOTA_JOURNAL_FACTOR));
  json_object_object_add(answer, "allocations", rows); rows = NULL;
done:
  if (sql(db, answer ? "COMMIT" : "ROLLBACK", e)) { json_object_put(answer); answer = NULL; sql(db, "ROLLBACK", NULL); }
  json_object_put(rows); return answer;
}
