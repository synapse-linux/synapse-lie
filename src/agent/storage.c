/* SPDX-License-Identifier: MIT */
#include "storage.h"
#include "artifact.h"
#include "lifecycle.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

static sqlite3_stmt *query(sqlite3 *db, const char *text, la_error *e) {
  sqlite3_stmt *q = NULL;
  if (sqlite3_prepare_v2(db, text, -1, &q, NULL) != SQLITE_OK) la_fail(e, "Workspace storage: %s", sqlite3_errmsg(db));
  return q;
}
static void bind(sqlite3_stmt *q, int n, const char *text) { sqlite3_bind_text(q, n, text, -1, SQLITE_TRANSIENT); }
static int done(sqlite3 *db, sqlite3_stmt *q, la_error *e) {
  int rc = sqlite3_step(q); sqlite3_finalize(q);
  if (rc == SQLITE_DONE) return 0;
  la_fail(e, "Workspace storage: %s", sqlite3_errmsg(db)); return -1;
}
static int scalar(sqlite3 *db, const char *text, uint64_t *out, la_error *e) {
  sqlite3_stmt *q = query(db, text, e); bool good = q && sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) >= 0;
  if (good) *out = (uint64_t)sqlite3_column_int64(q, 0);
  sqlite3_finalize(q); if (!good) la_fail(e, "Cannot verify workspace storage size"); return good ? 0 : -1;
}
int la_storage_index_bound(sqlite3 *db, bool attached, la_error *e) {
  uint64_t page, pages; const char *schema = attached ? "workspace_index" : "main"; char text[96];
  snprintf(text, sizeof(text), "PRAGMA %s.page_size", schema);
  if (scalar(db, text, &page, e) || page < 512 || page > 65536) return -1;
  snprintf(text, sizeof(text), "PRAGMA %s.page_count", schema);
  if (scalar(db, text, &pages, e)) return -1;
  uint64_t cap = LA_STORAGE_INDEX_BYTES/page;
  /* Existing oversized draft state remains inspectable/removable; it cannot
   * silently grow further. Adoption/normal writer admission checks its size. */
  if (cap < pages) cap = pages;
  snprintf(text, sizeof(text), "PRAGMA %s.max_page_count=%llu", schema, (unsigned long long)cap);
  uint64_t actual; return scalar(db, text, &actual, e) || actual != cap ? -1 : 0;
}
int la_storage_index_admit(sqlite3 *db, la_error *e) {
  uint64_t page, pages, free_pages, creating;
  if (scalar(db, "PRAGMA page_size", &page, e) || !page || scalar(db, "PRAGMA page_count", &pages, e) ||
      scalar(db, "PRAGMA freelist_count", &free_pages, e) || free_pages > pages || pages > LA_STORAGE_INDEX_BYTES/page ||
      scalar(db, "SELECT count(*) FROM session_creations", &creating, e)) return -1;
  uint64_t normal = LA_STORAGE_INDEX_BYTES-UINT64_C(131072), used = (pages-free_pages)*page;
  /* Each recorded creator retains a conservative row/split allowance until
   * publication, while a separate tail remains for removal/recovery records. */
  if (used > normal || creating >= normal/32768 || (creating+1)*32768 > normal-used) {
    la_fail(e, "Workspace index admission ceiling reached; inspect and remove settled sessions"); return -1;
  }
  return 0;
}
static sqlite3 *read_index(const char *root, la_error *e) {
  char path[LA_PATH_LIMIT]; if (la_join(path, root, "index.sqlite", e)) return NULL;
  sqlite3 *db = NULL;
  if (sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOFOLLOW, NULL) != SQLITE_OK) {
    sqlite3_close(db); la_fail(e, "Cannot read registered storage identities"); return NULL;
  }
  sqlite3_busy_timeout(db, 1000); return db;
}
static int missing_paths(const char *root, const char *id, const char *token, la_error *e) {
  char dir[LA_PATH_LIMIT], path[LA_PATH_LIMIT], name[80]; struct stat st;
  if (la_join(dir, root, "sessions", e) || la_join(path, dir, id, e)) return -1;
  if (!lstat(path, &st) || errno != ENOENT) return -1;
  if (!token) return 0;
  snprintf(name, sizeof(name), "%s-%s", id, token);
  if (la_join(dir, root, "removing", e) || la_join(path, dir, name, e)) return -1;
  return lstat(path, &st) && errno == ENOENT ? 0 : -1;
}
static json_object *coverage(const char *root, sqlite3 *index, sqlite3 *quota, const char *wid, la_error *e) {
  sqlite3_stmt *q = query(index, "SELECT id,NULL FROM sessions WHERE workspace=? UNION ALL SELECT session,token FROM session_removals WHERE workspace=? UNION ALL SELECT id,NULL FROM session_creations WHERE workspace=?", e);
  if (!q) return NULL;
  bind(q, 1, wid); bind(q, 2, wid); bind(q, 3, wid); json_object *missing = json_object_new_array(); size_t count = 0; int status;
  while ((status = sqlite3_step(q)) == SQLITE_ROW) {
    const char *id = (const char *)sqlite3_column_text(q, 0), *token = (const char *)sqlite3_column_text(q, 1);
    if (!la_valid_id(id) || (token && !la_valid_id(token)) || ++count > LA_QUOTA_ROWS) { status = SQLITE_ERROR; break; }
    la_quota a; la_error ignored = {{0}};
    if (la_quota_claim(&a, quota, wid, id, false, 0, 0, &ignored) && (!token || missing_paths(root, id, token, &ignored)))
      json_object_array_add(missing, json_object_new_string(id));
  }
  sqlite3_finalize(q);
  if (status != SQLITE_DONE) { json_object_put(missing); la_fail(e, "Cannot verify bounded workspace quota coverage"); return NULL; }
  return missing;
}
int la_storage_bind(la_store *s, const char *new_wid, sqlite3 *creator, la_error *e) {
  sqlite3 *index = creator ? creator : read_index(s->root, e); if (!index) return -1;
  char wid[LA_ID_BYTES] = {0}; int rc = -1;
  if (new_wid && la_valid_id(new_wid)) strcpy(wid, new_wid);
  else {
    json_object *info = la_session_info(index, s->id, e); const char *value = la_string(info, "workspace");
    if (la_valid_id(value)) strcpy(wid, value);
    json_object_put(info);
  }
  uint64_t page, pages;
  if (!*wid || scalar(index, "PRAGMA page_size", &page, e) || scalar(index, "PRAGMA page_count", &pages, e) ||
      !page || pages > LA_STORAGE_INDEX_BYTES/page) { la_fail(e, "Workspace index exceeds normal quota admission capacity; inspection/removal remain available"); goto done; }
  sqlite3 *quota = NULL;
  if (la_quota_open(s->root, &quota, e)) goto done;
  json_object *missing = coverage(s->root, index, quota, wid, e);
  if (!missing || json_object_array_length(missing)) {
    json_object_put(missing); sqlite3_close(quota);
    la_fail(e, "Workspace has unaccounted session storage; stop its owners and inspect storage --adopt"); goto done;
  }
  json_object_put(missing);
  if (la_quota_workspace(quota, wid, false, 0, e) ||
      la_quota_claim(&s->quota, quota, wid, s->id, new_wid != NULL, new_wid ? LA_QUOTA_JOURNAL_CHUNK : 0, 0, e)) {
    sqlite3_close(quota); s->quota.db = NULL; goto done;
  }
  if (new_wid) {
    if (sqlite3_exec(index, "BEGIN IMMEDIATE", NULL, NULL, NULL) != SQLITE_OK) { la_fail(e, "Cannot reserve index creation capacity"); goto done; }
    int marked = la_storage_index_admit(index, e);
    sqlite3_stmt *q = !marked ? query(index, "INSERT INTO session_creations(id,workspace,at_ms) VALUES(?,?,?)", e) : NULL;
    if (q) { bind(q, 1, s->id); bind(q, 2, wid); sqlite3_bind_int64(q, 3, la_now_ms()); marked = done(index, q, e); } else marked = -1;
    if (!marked && sqlite3_exec(index, "COMMIT", NULL, NULL, NULL) != SQLITE_OK) marked = -1;
    if (marked) { sqlite3_exec(index, "ROLLBACK", NULL, NULL, NULL); goto done; }
  }
  rc = 0;
done:
  if (!creator) sqlite3_close(index);
  return rc;
}
int la_store_capacity(la_store *s, uint64_t payload, uint64_t blobs, la_error *e) {
  if (!s->quota.db || !s->db || s->lock_fd < 0) { la_fail(e, "Writable state requires a committed storage allocation"); return -1; }
  int rc = la_quota_sqlite_need(&s->quota, s->db, payload, blobs, e);
  if (rc && s->quota.refused) s->storage_blocked = true;
  return rc;
}
int la_storage_trim(la_store *s, la_error *e) {
  if (!s->db || !s->quota.db || !sqlite3_get_autocommit(s->db)) { la_fail(e, "Storage trimming requires an idle exclusive writer"); return -1; }
  uint64_t blobs; unsigned files;
  uint64_t pending;
  if (scalar(s->db, "SELECT count(*) FROM effects WHERE state!='completed'", &pending, e) || pending) {
    la_fail(e, "Pending effects retain their storage recovery headroom"); return -1;
  }
  if (la_artifact_usage(s, &blobs, &files, e)) return -1;
  return la_quota_reduce(&s->quota, s->db, blobs, e);
}
int la_storage_refresh(la_store *s, la_error *e) {
  uint64_t blobs; unsigned files;
  if (la_artifact_usage(s, &blobs, &files, e)) return -1;
  return la_store_capacity(s, 8192, blobs, e);
}
int la_storage_retry_ready(la_store *s, la_tick tick, void *context, la_error *e) {
  if (tick && !tick(context)) { la_fail(e, "Storage continuation cancelled"); return -1; }
  json_object *pending = la_effect_pending(s, e); if (!pending) return -1;
  bool blob_headroom = false;
  for (size_t i = 0; i < json_object_array_length(pending); ++i) {
    json_object *row = json_object_array_get_idx(pending, i); const char *state = la_string(row, "state");
    /* An uncertainty transition belongs to normal reconciliation handling,
     * rather than being hidden behind another space reservation attempt. */
    if (!state || strcmp(state, "prepared")) { json_object_put(pending); return 0; }
    const char *raw = la_string(row, "arguments");
    json_object *intent = raw ? la_json(raw, strlen(raw), e) : NULL;
    const char *name = la_string(intent, "name");
    if (!name) { json_object_put(intent); json_object_put(pending); la_fail(e, "Pending tool identity is invalid; inspect effects before continuing"); return -1; }
    if (strcmp(name, "read_artifact")) blob_headroom = true;
    json_object_put(intent);
  }
  json_object_put(pending);
  if (la_artifact_verify_all(s, tick, context, e)) return -1;
  uint64_t blobs; unsigned files;
  if (la_artifact_usage(s, &blobs, &files, e)) return -1;
  if (blob_headroom) {
    if (files >= LA_ARTIFACT_SESSION_FILES || blobs > LA_ARTIFACT_SESSION_BYTES-LA_ARTIFACT_MAX_BYTES) {
      la_fail(e, "Artifact session ceiling still lacks output headroom"); return -1;
    }
    blobs += LA_ARTIFACT_MAX_BYTES;
  }
  return la_store_capacity(s, LA_STORAGE_MODEL_PAYLOAD, blobs, e);
}
json_object *la_storage_budget(la_store *s, la_error *e) {
  json_object *view = s->quota.db ? la_quota_status(s->quota.db, s->quota.workspace, e) : NULL;
  if (view) json_object_object_del(view, "allocations");
  return view;
}
bool la_storage_recorded(const char *root, const char *id) {
  char path[LA_PATH_LIMIT]; la_error ignored = {{0}}; sqlite3 *db = NULL;
  if (!la_valid_id(id) || la_join(path, root, "quota.sqlite", &ignored) ||
      sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOFOLLOW, NULL) != SQLITE_OK) { sqlite3_close(db); return false; }
  sqlite3_busy_timeout(db, 100);
  uint64_t application = 0, version = 0;
  if (scalar(db, "PRAGMA application_id", &application, &ignored) || scalar(db, "PRAGMA user_version", &version, &ignored) ||
      application != UINT64_C(0x4c415154) || version != 1) { sqlite3_close(db); return false; }
  sqlite3_stmt *q = query(db, "SELECT 1 FROM quota_allocations WHERE session=?", &ignored);
  if (q) bind(q, 1, id);
  bool found = q && sqlite3_step(q) == SQLITE_ROW; sqlite3_finalize(q); sqlite3_close(db); return found;
}
int la_storage_forget(const char *root, const char *wid, const char *id, la_error *e) {
  char path[LA_PATH_LIMIT]; struct stat st;
  if (la_join(path, root, "quota.sqlite", e)) return -1;
  if (lstat(path, &st) && errno == ENOENT) return 0; /* Pre-quota draft removal. */
  sqlite3 *db = NULL; if (la_quota_open(root, &db, e)) return -1;
  sqlite3_stmt *q = query(db, "SELECT workspace,nonce FROM quota_allocations WHERE session=?", e); int rc = -1;
  char nonce[LA_ID_BYTES] = {0};
  if (q) {
    bind(q, 1, id); int status = sqlite3_step(q);
    const char *workspace = status == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
    const char *value = status == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 1) : NULL;
    if (status == SQLITE_DONE) rc = 0;
    else if (workspace && !strcmp(workspace, wid) && la_valid_id(value)) { strcpy(nonce, value); rc = 0; }
    sqlite3_finalize(q);
  }
  if (!rc && *nonce) rc = la_quota_release(db, wid, id, nonce, e);
  sqlite3_close(db); return rc;
}
json_object *la_storage_unpublished(const char *root, sqlite3 *index, const char *wid, const char *id, la_error *e) {
  if (!la_valid_id(wid) || !la_valid_id(id) || !la_storage_recorded(root, id)) { la_fail(e, "Session has no tracked incomplete creation"); return NULL; }
  sqlite3 *db = NULL; la_quota allocation;
  if (la_quota_open(root, &db, e)) return NULL;
  int rc = la_quota_claim(&allocation, db, wid, id, false, 0, 0, e); sqlite3_close(db); if (rc) return NULL;
  sqlite3_stmt *q = query(index, "SELECT workspace FROM session_creations WHERE id=?", e); if (!q) return NULL;
  bind(q, 1, id); int status = sqlite3_step(q);
  const char *saved = status == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
  bool tracked = saved && !strcmp(saved, wid); sqlite3_finalize(q);
  if ((!tracked && status != SQLITE_DONE) || (!tracked && missing_paths(root, id, NULL, e))) {
    la_fail(e, "Unregistered data has no creation record; inspect without deleting it"); return NULL;
  }
  json_object *answer = json_object_new_object();
  json_object_object_add(answer, "id", json_object_new_string(id)); json_object_object_add(answer, "workspace", json_object_new_string(wid));
  json_object_object_add(answer, "name", json_object_new_string("Incomplete session"));
  json_object_object_add(answer, "incomplete", json_object_new_boolean(true)); e->text[0] = 0; return answer;
}
static int adopt_workspace(const char *root, sqlite3 *index, sqlite3 *quota, const char *wid, la_error *e) {
  int guard = la_lifecycle_guard(root, true, e); if (guard < 0) return -1;
  sqlite3_stmt *q = query(index, "SELECT id FROM sessions WHERE workspace=? ORDER BY id", e); int rc = q ? 0 : -1;
  if (q) bind(q, 1, wid);
  size_t count = 0; int status = SQLITE_DONE;
  while (!rc && (status = sqlite3_step(q)) == SQLITE_ROW) {
    const char *id = (const char *)sqlite3_column_text(q, 0); char sessions[LA_PATH_LIMIT], dir[LA_PATH_LIMIT], path[LA_PATH_LIMIT];
    if (!la_valid_id(id) || ++count > LA_QUOTA_ROWS || la_join(sessions, root, "sessions", e) || la_join(dir, sessions, id, e) || la_join(path, dir, "owner.lock", e)) { rc = -1; break; }
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC); struct stat st;
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() || st.st_nlink != 1 || (st.st_mode & 077) || flock(fd, LOCK_EX | LOCK_NB)) {
      if (fd >= 0) close(fd);
      la_fail(e, "Stop every workspace owner before adopting existing storage"); rc = -1; break;
    }
    la_store view;
    if (la_store_readonly(&view, root, id, e)) { close(fd); rc = -1; break; }
    uint64_t page = 0, pages = 0, blobs = 0; unsigned files;
    rc = scalar(view.db, "PRAGMA page_size", &page, e) || scalar(view.db, "PRAGMA page_count", &pages, e) || !page || pages > LA_QUOTA_MAX_BYTES/page || la_artifact_usage(&view, &blobs, &files, e) ? -1 : 0;
    la_quota a; la_error ignored = {{0}};
    if (!rc && la_quota_claim(&a, quota, wid, id, false, 0, 0, &ignored)) rc = la_quota_claim(&a, quota, wid, id, true, pages*page, blobs, e);
    else if (!rc) rc = la_quota_grow(&a, pages*page, blobs, e);
    la_store_close(&view); close(fd);
  }
  if (!rc && status != SQLITE_DONE) { la_fail(e, "Cannot enumerate existing session storage for adoption"); rc = -1; }
  sqlite3_finalize(q); close(guard); return rc;
}
json_object *la_storage_view(const char *root, sqlite3 *index, const char *wid, bool configure, uint64_t limit, bool adopt, la_error *e) {
  sqlite3 *db = NULL;
  if (la_quota_open(root, &db, e)) return NULL;
  int guard = configure ? la_lifecycle_guard(root, false, e) : -1;
  if (configure && guard < 0) { sqlite3_close(db); return NULL; }
  int rc = la_quota_workspace(db, wid, configure, limit, e);
  if (guard >= 0) close(guard);
  if (!rc && adopt) rc = adopt_workspace(root, index, db, wid, e);
  json_object *answer = rc ? NULL : la_quota_status(db, wid, e);
  json_object *missing = answer ? coverage(root, index, db, wid, e) : NULL;
  if (answer && missing) {
    json_object_object_add(answer, "coverage_complete", json_object_new_boolean(!json_object_array_length(missing)));
    json_object_object_add(answer, "unaccounted_sessions", missing);
    json_object_object_add(answer, "os_blocks_reserved", json_object_new_boolean(false));
    json_object *rows = NULL; json_object_object_get_ex(answer, "allocations", &rows);
    for (size_t i = 0; i < json_object_array_length(rows); ++i) {
      json_object *row = json_object_array_get_idx(rows, i); const char *id = la_string(row, "session");
      sqlite3_stmt *q = query(index, "SELECT 'active' FROM sessions WHERE id=? AND workspace=? UNION ALL SELECT 'removing' FROM session_removals WHERE session=? AND workspace=? UNION ALL SELECT 'incomplete' FROM session_creations WHERE id=? AND workspace=?", e);
      if (!q) { json_object_put(answer); answer = NULL; break; }
      bind(q, 1, id); bind(q, 2, wid); bind(q, 3, id); bind(q, 4, wid); bind(q, 5, id); bind(q, 6, wid);
      int status = sqlite3_step(q); const char *registration = status == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : "unpublished";
      if (status != SQLITE_ROW && status != SQLITE_DONE) { sqlite3_finalize(q); json_object_put(answer); answer = NULL; la_fail(e, "Cannot inspect storage registration state"); break; }
      json_object_object_add(row, "registration", json_object_new_string(registration)); sqlite3_finalize(q);
    }
  } else { json_object_put(answer); json_object_put(missing); answer = NULL; }
  sqlite3_close(db); return answer;
}
