/* SPDX-License-Identifier: MIT */
#include "lifecycle.h"
#include "store.h"
#include "artifact.h"
#include "storage.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

static json_object *field(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static sqlite3_stmt *query(sqlite3 *db, const char *text, la_error *e) {
  sqlite3_stmt *q = NULL;
  if (sqlite3_prepare_v2(db, text, -1, &q, NULL) != SQLITE_OK) la_fail(e, "Session lifecycle storage: %s", sqlite3_errmsg(db));
  return q;
}
static int sql(sqlite3 *db, const char *text, la_error *e) {
  if (sqlite3_exec(db, text, NULL, NULL, NULL) == SQLITE_OK) return 0;
  la_fail(e, "Session lifecycle storage: %s", sqlite3_errmsg(db)); return -1;
}
static void bind(sqlite3_stmt *q, int i, const char *text) {
  if (text) sqlite3_bind_text(q, i, text, -1, SQLITE_TRANSIENT); else sqlite3_bind_null(q, i);
}
static int done(sqlite3 *db, sqlite3_stmt *q, la_error *e) {
  int status = sqlite3_step(q); sqlite3_finalize(q);
  if (status == SQLITE_DONE) return 0;
  la_fail(e, "Session lifecycle storage: %s", sqlite3_errmsg(db)); return -1;
}
static bool private_file(const struct stat *st) {
  return S_ISREG(st->st_mode) && st->st_uid == getuid() && !(st->st_mode & 077) && st->st_nlink == 1 && st->st_size >= 0;
}
static bool private_dir(const struct stat *st) { return S_ISDIR(st->st_mode) && st->st_uid == getuid() && !(st->st_mode & 077); }
static int existing_file(const char *path, la_error *e) {
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC); struct stat st;
  if (fd < 0 || fstat(fd, &st) || !private_file(&st)) {
    if (fd >= 0) close(fd);
    la_fail(e, "Lifecycle requires a private owned regular state file"); return -1;
  }
  return fd;
}
int la_lifecycle_guard(const char *root, bool exclusive, la_error *e) {
  char path[LA_PATH_LIMIT];
  if (la_private_dir(root, e) || la_join(path, root, "lifecycle.lock", e)) return -1;
  int fd = la_private_file(path, e); if (fd < 0) return -1;
  if (flock(fd, (exclusive ? LOCK_EX : LOCK_SH) | LOCK_NB)) {
    close(fd); la_fail(e, "Another session lifecycle operation is in progress; inspect and retry"); return -1;
  }
  return fd;
}
int la_lifecycle_openable(const char *root, const char *id, la_error *e) {
  char path[LA_PATH_LIMIT]; if (!la_valid_id(id) || la_join(path, root, "index.sqlite", e)) return -1;
  int fd = existing_file(path, e); if (fd < 0) return -1; close(fd);
  sqlite3 *db = NULL;
  if (sqlite3_open_v2(path, &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOFOLLOW, NULL) != SQLITE_OK) {
    sqlite3_close(db); la_fail(e, "Cannot verify session admission in the workspace index"); return -1;
  }
  sqlite3_busy_timeout(db, 100);
  sqlite3_stmt *version = query(db, "PRAGMA user_version", e);
  int schema = version && sqlite3_step(version) == SQLITE_ROW ? sqlite3_column_int(version, 0) : -1; sqlite3_finalize(version);
  if (schema != 1) { sqlite3_close(db); la_fail(e, "Unsupported lifecycle index schema %d", schema); return -1; }
  sqlite3_stmt *q = query(db, "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name='session_removals'", e);
  int jobs = q && sqlite3_step(q) == SQLITE_ROW ? sqlite3_column_int(q, 0) : -1; sqlite3_finalize(q);
  q = jobs >= 0 ? query(db, jobs ? "SELECT 1 FROM sessions WHERE id=? AND NOT EXISTS(SELECT 1 FROM session_removals WHERE session=?)" : "SELECT 1 FROM sessions WHERE id=?", e) : NULL;
  if (q) { bind(q, 1, id); if (jobs) bind(q, 2, id); }
  bool allowed = q && sqlite3_step(q) == SQLITE_ROW; sqlite3_finalize(q); sqlite3_close(db);
  if (!allowed) la_fail(e, "Session is unregistered, removed or being removed; no state was recreated");
  return allowed ? 0 : -1;
}
static json_object *jobs(sqlite3 *db, const char *wid, const char *id, la_error *e) {
  sqlite3_stmt *q = query(db, id ?
    "SELECT session,name,token,pane,device,inode,planned_bytes,started_ms FROM session_removals WHERE workspace=? AND session=?" :
    "SELECT session,name,token,pane,device,inode,planned_bytes,started_ms FROM session_removals WHERE workspace=? ORDER BY started_ms,session", e);
  if (!q) return NULL;
  bind(q, 1, wid); if (id) bind(q, 2, id);
  json_object *a = json_object_new_array(); int status;
  while ((status = sqlite3_step(q)) == SQLITE_ROW) {
    const char *session = (const char *)sqlite3_column_text(q, 0), *token = (const char *)sqlite3_column_text(q, 2);
    if (!la_valid_id(session) || !la_valid_id(token) || json_object_array_length(a) >= LA_RETENTION_SESSION_LIMIT) { status = SQLITE_ERROR; break; }
    json_object *o = json_object_new_object();
    json_object_object_add(o, "id", json_object_new_string(session));
    json_object_object_add(o, "workspace", json_object_new_string(wid));
    json_object_object_add(o, "name", json_object_new_string((const char *)sqlite3_column_text(q, 1)));
    json_object_object_add(o, "token", json_object_new_string(token));
    const char *pane = (const char *)sqlite3_column_text(q, 3);
    json_object_object_add(o, "pane", pane ? json_object_new_string(pane) : NULL);
    json_object_object_add(o, "device", json_object_new_uint64((uint64_t)sqlite3_column_int64(q, 4)));
    json_object_object_add(o, "inode", json_object_new_uint64((uint64_t)sqlite3_column_int64(q, 5)));
    json_object_object_add(o, "planned_logical_bytes", json_object_new_int64(sqlite3_column_int64(q, 6)));
    json_object_object_add(o, "started_ms", json_object_new_int64(sqlite3_column_int64(q, 7)));
    json_object_object_add(o, "removal_pending", json_object_new_boolean(true)); json_object_array_add(a, o);
  }
  sqlite3_finalize(q);
  if (status != SQLITE_DONE) { json_object_put(a); la_fail(e, "Cannot inspect pending session removals"); return NULL; }
  return a;
}
json_object *la_removal_jobs(sqlite3 *db, const char *wid, la_error *e) { return jobs(db, wid, NULL, e); }
json_object *la_removal_targets(sqlite3 *db, const char *wid, la_error *e) {
  json_object *a = jobs(db, wid, NULL, e); if (!a) return NULL;
  sqlite3_stmt *q = query(db, "SELECT id,name FROM sessions WHERE workspace=? UNION ALL SELECT session,'Removed session' FROM removal_receipts WHERE workspace=? UNION ALL SELECT id,'Incomplete session' FROM session_creations WHERE workspace=? ORDER BY 1", e);
  if (!q) { json_object_put(a); return NULL; } bind(q, 1, wid); bind(q, 2, wid); bind(q, 3, wid); int status;
  while ((status = sqlite3_step(q)) == SQLITE_ROW) {
    const char *id = (const char *)sqlite3_column_text(q, 0);
    if (!la_valid_id(id) || json_object_array_length(a) >= 2*LA_RETENTION_SESSION_LIMIT+LA_REMOVAL_RECEIPTS) { status = SQLITE_ERROR; break; }
    json_object *o = json_object_new_object(); json_object_object_add(o, "id", json_object_new_string(id));
    json_object_object_add(o, "name", json_object_new_string((const char *)sqlite3_column_text(q, 1)));
    json_object_object_add(o, "workspace", json_object_new_string(wid)); json_object_array_add(a, o);
  }
  sqlite3_finalize(q);
  if (status != SQLITE_DONE) { json_object_put(a); la_fail(e, "Session removal list exceeds its limit or is invalid"); return NULL; }
  return a;
}
static bool hash_name(const char *name) { return strlen(name) == 64 && strspn(name, "0123456789abcdef") == 64; }
static bool root_name(const char *name) {
  return !strcmp(name, "owner.lock") || !strcmp(name, "journal.sqlite") || !strcmp(name, "journal.sqlite-journal") ||
    !strcmp(name, "journal.sqlite-wal") || !strcmp(name, "journal.sqlite-shm") ||
    (!strncmp(name, "journal.sqlite-mj", 17) && strlen(name+17) > 0 && strlen(name+17) <= 40 &&
      strspn(name+17, "0123456789abcdefABCDEF") == strlen(name+17));
}
static int add_file(json_object *a, int fd, const char *name, bool artifact, uint64_t *bytes, la_error *e) {
  struct stat st;
  if ((!artifact && !root_name(name)) || (artifact && !hash_name(name) && (strncmp(name, ".tmp-", 5) || !la_valid_id(name+5))) ||
      fstatat(fd, name, &st, AT_SYMLINK_NOFOLLOW) || !private_file(&st) ||
      (artifact && (uint64_t)st.st_size > LA_ARTIFACT_MAX_BYTES) ||
      (uint64_t)st.st_size > INT64_MAX-*bytes || json_object_array_length(a) >= LA_ARTIFACT_SESSION_FILES+16) {
    la_fail(e, "Session removal found an unexpected, linked or non-private object"); return -1;
  }
  *bytes += (uint64_t)st.st_size; json_object *o = json_object_new_object();
  json_object_object_add(o, "name", json_object_new_string(name)); json_object_object_add(o, "artifact", json_object_new_boolean(artifact));
  json_object_array_add(a, o); return 0;
}
static int scan_directory(int fd, bool artifact, json_object *files, uint64_t *bytes, la_error *e) {
  int copy = fcntl(fd, F_DUPFD_CLOEXEC, 0); DIR *dir = copy >= 0 ? fdopendir(copy) : NULL;
  if (!dir) { if (copy >= 0) close(copy); la_fail(e, "Cannot inspect session removal contents"); return -1; }
  rewinddir(dir); int rc = 0; struct dirent *entry;
  for (;;) {
    errno = 0; entry = readdir(dir); if (!entry) { if (errno) rc = -1; break; }
    if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..") || (!artifact && !strcmp(entry->d_name, "artifacts"))) continue;
    if (add_file(files, fd, entry->d_name, artifact, bytes, e)) { rc = -1; break; }
  }
  closedir(dir); return rc;
}
static json_object *scan_tree(int fd, uint64_t *bytes, la_error *e) {
  *bytes = 0; json_object *a = json_object_new_array();
  if (scan_directory(fd, false, a, bytes, e)) { json_object_put(a); return NULL; }
  int artifacts = openat(fd, "artifacts", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); struct stat st;
  if (artifacts < 0 && errno == ENOENT) return a;
  if (artifacts < 0 || fstat(artifacts, &st) || !private_dir(&st) || scan_directory(artifacts, true, a, bytes, e)) {
    if (artifacts >= 0) close(artifacts);
    json_object_put(a);
    if (!e->text[0]) la_fail(e, "Cannot inspect private session artifacts for removal");
    return NULL;
  }
  close(artifacts); return a;
}
static int open_directory(const char *path, la_error *e) {
  int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); struct stat st;
  if (fd < 0 || fstat(fd, &st) || !private_dir(&st)) {
    if (fd >= 0) close(fd);
    la_fail(e, "Cannot open private lifecycle directory"); return -1;
  }
  return fd;
}
static void checkpoint(const la_removal_hooks *hooks, const char *phase) {
  if (hooks && hooks->checkpoint) hooks->checkpoint(hooks->context, phase);
}
static int terminal(const la_removal_hooks *hooks, const char *id, const char *pane, bool apply, la_error *e) {
  if (!pane) return 0;
  if (!hooks || !hooks->terminal) { la_fail(e, "Persistent terminal verification is required before session removal"); return -1; }
  return hooks->terminal(hooks->context, id, pane, apply, e);
}
static int remove_tree(int fd, const la_removal_hooks *hooks, la_error *e) {
  uint64_t bytes; json_object *files = scan_tree(fd, &bytes, e); if (!files) return -1;
  int artifacts = openat(fd, "artifacts", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); int rc = 0;
  for (unsigned pass = 0; pass < 3 && !rc; ++pass) {
    for (size_t i = 0; i < json_object_array_length(files); ++i) {
      json_object *o = json_object_array_get_idx(files, i); const char *name = la_string(o, "name");
      bool blob = json_object_get_boolean(field(o, "artifact"));
      if ((pass == 0) != blob || (pass == 1 && !strcmp(name, "owner.lock")) || (pass == 2 && strcmp(name, "owner.lock"))) continue;
      int parent = blob ? artifacts : fd; struct stat st;
      if (parent < 0 || fstatat(parent, name, &st, AT_SYMLINK_NOFOLLOW) || !private_file(&st) || unlinkat(parent, name, 0)) { rc = -1; break; }
      checkpoint(hooks, "file_removed");
    }
    if (pass == 0 && artifacts >= 0 && (fsync(artifacts) || unlinkat(fd, "artifacts", AT_REMOVEDIR))) rc = -1;
  }
  if (!rc && fsync(fd)) rc = -1;
  if (artifacts >= 0) close(artifacts);
  json_object_put(files);
  if (rc) la_fail(e, "Session removal is incomplete; inspect removals and retry the same session ID");
  return rc;
}
static int unresolved(sqlite3 *index, const char *root, const char *id, int64_t *activity, char pane[32], la_error *e) {
  la_store view; if (la_store_readonly(&view, root, id, e)) return -1;
  sqlite3_stmt *q = query(view.db, "SELECT count(*) FROM effects WHERE state!='completed'", e);
  bool blocked = !q || sqlite3_step(q) != SQLITE_ROW || sqlite3_column_int64(q, 0) != 0; sqlite3_finalize(q);
  json_object *snapshot = blocked ? NULL : la_store_snapshot(&view, e);
  if (!snapshot || !la_string(snapshot, "state") || !json_object_is_type(field(snapshot, "updated_ms"), json_type_int)) blocked = true;
  if (!blocked) {
    q = query(view.db, "SELECT COALESCE(max(at_ms),0) FROM events", e);
    if (!q || sqlite3_step(q) != SQLITE_ROW) blocked = true;
    else {
      int64_t at = sqlite3_column_int64(q, 0), saved = json_object_get_int64(field(snapshot, "updated_ms"));
      *activity = at > saved ? at : saved;
    }
    sqlite3_finalize(q);
  }
  json_object_put(snapshot); pane[0] = 0;
  if (!blocked) {
    q = query(view.db, "SELECT value FROM metadata WHERE key='runtime'", e);
    int status = q ? sqlite3_step(q) : SQLITE_ERROR;
    if (status == SQLITE_ROW) {
      const char *raw = (const char *)sqlite3_column_text(q, 0); json_object *runtime = raw ? la_json(raw, (size_t)sqlite3_column_bytes(q, 0), e) : NULL;
      const char *value = la_string(runtime, "pane");
      if (!value || value[0] != '%' || !value[1] || strlen(value) >= 32 || strspn(value+1, "0123456789") != strlen(value+1)) blocked = true;
      else strcpy(pane, value);
      json_object_put(runtime);
    } else if (status != SQLITE_DONE) blocked = true;
    sqlite3_finalize(q);
  }
  la_store_close(&view);
  q = query(index, "SELECT count(*) FROM effect_latches WHERE session=?", e);
  if (q) bind(q, 1, id);
  if (!q || sqlite3_step(q) != SQLITE_ROW || sqlite3_column_int64(q, 0) != 0) blocked = true;
  sqlite3_finalize(q);
  if (blocked) { la_fail(e, "Session has pending/uncertain effects, an unresolved latch or unverifiable history; no data was removed"); return -1; }
  return 0;
}
static int unpublished_contents(sqlite3 *index, const char *root, const char *id, la_error *e) {
  sqlite3_stmt *q = query(index, "SELECT count(*) FROM effect_latches WHERE session=?", e);
  if (q) bind(q, 1, id);
  bool safe = q && sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) == 0; sqlite3_finalize(q);
  if (!safe) { la_fail(e, "Incomplete creation has an unresolved workspace latch"); return -1; }
  char sessions[LA_PATH_LIMIT], dir[LA_PATH_LIMIT], path[LA_PATH_LIMIT]; struct stat st;
  if (la_join(sessions, root, "sessions", e) || la_join(dir, sessions, id, e) || la_join(path, dir, "journal.sqlite", e)) return -1;
  if (lstat(path, &st)) { if (errno == ENOENT) return 0; return -1; }
  if (!private_file(&st)) { la_fail(e, "Incomplete creation journal is not a private owned file"); return -1; }
  /* Namespace and writer leases are held. Read/write open permits SQLite to
   * roll back a hot creation transaction; no new application row is written. */
  sqlite3 *db = NULL;
  if (sqlite3_open_v2(path, &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_NOFOLLOW, NULL) != SQLITE_OK) {
    sqlite3_close(db); la_fail(e, "Cannot verify incomplete creation journal"); return -1;
  }
  sqlite3_busy_timeout(db, 100);
  q = query(db, "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name NOT IN ('events','metadata','effects','effect_edges','effect_callbacks','artifacts','artifact_refs','sqlite_sequence')", e);
  safe = q && sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) == 0; sqlite3_finalize(q);
  const char *tables[] = {"effects","effect_edges","effect_callbacks","artifacts","events","metadata"};
  const char *checks[] = {"SELECT count(*) FROM effects", "SELECT count(*) FROM effect_edges", "SELECT count(*) FROM effect_callbacks", "SELECT count(*) FROM artifacts", "SELECT count(*) FROM events WHERE kind='message'", "SELECT count(*) FROM metadata WHERE key='runtime'"};
  for (size_t i = 0; safe && i < sizeof(tables)/sizeof(tables[0]); ++i) {
    q = query(db, "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name=?", e);
    if (q) bind(q, 1, tables[i]);
    int present = q && sqlite3_step(q) == SQLITE_ROW ? sqlite3_column_int(q, 0) : -1; sqlite3_finalize(q);
    if (present < 0) safe = false;
    else if (present) {
      q = query(db, checks[i], e);
      safe = q && sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) == 0; sqlite3_finalize(q);
    }
  }
  sqlite3_close(db);
  if (!safe) la_fail(e, "Unpublished creation contains history, execution or unrelated data; inspect without deleting it");
  return safe ? 0 : -1;
}
static json_object *receipt(sqlite3 *db, const char *wid, const char *id, la_error *e) {
  sqlite3_stmt *q = query(db, "SELECT data FROM removal_receipts WHERE workspace=? AND session=?", e);
  if (!q) return NULL;
  bind(q, 1, wid); bind(q, 2, id);
  int status = sqlite3_step(q); const char *text = status == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
  json_object *o = text ? la_json(text, (size_t)sqlite3_column_bytes(q, 0), e) : NULL;
  if (status != SQLITE_ROW && status != SQLITE_DONE) la_fail(e, "Cannot inspect the durable removal receipt: %s", sqlite3_errmsg(db));
  else if (status == SQLITE_ROW && !o && !e->text[0]) la_fail(e, "Removal receipt is missing or corrupt");
  sqlite3_finalize(q); return o;
}
typedef struct { bool enabled; int64_t revision, cutoff; unsigned keep; } retention_condition;
static json_object *policy(sqlite3 *, const char *, la_error *);
static int eligible(sqlite3 *db, const char *wid, const char *id, int64_t activity, const retention_condition *condition, la_error *e) {
  if (!condition || !condition->enabled) return 0;
  json_object *p = policy(db, wid, e); if (!p) return -1;
  bool same = json_object_get_int64(field(p, "revision")) == condition->revision; json_object_put(p);
  sqlite3_stmt *q = query(db,
    "SELECT count(*) FROM sessions s WHERE s.workspace=? AND (s.created_ms>(SELECT created_ms FROM sessions WHERE id=?) OR (s.created_ms=(SELECT created_ms FROM sessions WHERE id=?) AND s.id<?))", e);
  if (q) { bind(q, 1, wid); bind(q, 2, id); bind(q, 3, id); bind(q, 4, id); }
  bool kept = !q || sqlite3_step(q) != SQLITE_ROW || (uint64_t)sqlite3_column_int64(q, 0) < condition->keep; sqlite3_finalize(q);
  if (!same || kept || activity > condition->cutoff) { la_fail(e, "Retention policy or session eligibility changed; removal was refused"); return -1; }
  return 0;
}
static json_object *remove_session(const char *root, sqlite3 *index, const char *wid, const char *id,
                                    const la_removal_hooks *hooks, const retention_condition *condition, la_error *e) {
  e->text[0] = 0;
  if (!la_valid_id(wid) || !la_valid_id(id)) { la_fail(e, "Removal requires complete workspace/session identities"); return NULL; }
  int guard = la_lifecycle_guard(root, true, e); if (guard < 0) return NULL;
  int parent = -1, trash = -1, dir = -1, lease = -1; json_object *job_list = NULL, *job = NULL, *answer = NULL;
  char sessions[LA_PATH_LIMIT], trash_path[LA_PATH_LIMIT], path[LA_PATH_LIMIT], target[80];
  if (la_join(sessions, root, "sessions", e) || la_join(trash_path, root, "removing", e)) goto done;
  parent = open_directory(sessions, e); if (parent < 0) goto done;
  job_list = jobs(index, wid, id, e); if (!job_list) goto done;
  job = json_object_array_length(job_list) ? json_object_get(json_object_array_get_idx(job_list, 0)) : NULL;
  if (!job) {
    answer = receipt(index, wid, id, e);
    if (!answer && e->text[0]) goto done;
    if (answer) {
      const char *saved_id = la_string(answer, "session"), *saved_wid = la_string(answer, "workspace"), *saved_token = la_string(answer, "removal");
      if (!json_object_is_type(answer, json_type_object) || json_object_object_length(answer) != 7 ||
          json_object_get_int(field(answer, "schema")) != 1 || !saved_id || strcmp(saved_id, id) ||
          !saved_wid || strcmp(saved_wid, wid) || !la_valid_id(saved_token) ||
          !json_object_is_type(field(answer, "data_removed"), json_type_boolean) || !json_object_get_boolean(field(answer, "data_removed"))) {
        json_object_put(answer); answer = NULL; la_fail(e, "Removal receipt is incompatible or corrupt"); goto done;
      }
      struct stat st;
      if (!fstatat(parent, id, &st, AT_SYMLINK_NOFOLLOW) || errno != ENOENT) { json_object_put(answer); answer = NULL; la_fail(e, "Removed session data reappeared; inspect before retrying"); }
      if (answer) {
        snprintf(target, sizeof(target), "%s-%s", id, saved_token);
        if (la_join(path, trash_path, target, e) || !lstat(path, &st) || errno != ENOENT) {
          json_object_put(answer); answer = NULL; la_fail(e, "Removal staging data reappeared; inspect before retrying");
        }
      }
      goto done;
    }
    json_object *info = la_session_info(index, id, e);
    if (!info) info = la_storage_unpublished(root, index, wid, id, e);
    if (!info || !la_string(info, "workspace") || strcmp(la_string(info, "workspace"), wid)) {
      json_object_put(info); la_fail(e, "Session does not belong to this workspace"); goto done;
    }
    if (la_join(path, sessions, id, e)) { json_object_put(info); goto done; }
    bool incomplete = json_object_get_boolean(field(info, "incomplete")); struct stat identity = {0};
    bool absent = fstatat(parent, id, &identity, AT_SYMLINK_NOFOLLOW) && errno == ENOENT;
    int64_t activity = 0; char pane[32] = {0}; uint64_t bytes = 0;
    if (!absent) {
      dir = open_directory(path, e); if (dir < 0) { json_object_put(info); goto done; }
      json_object *files = scan_tree(dir, &bytes, e); if (!files) { json_object_put(info); goto done; } json_object_put(files);
      char lock_path[LA_PATH_LIMIT];
      if (la_join(lock_path, path, "owner.lock", e)) { json_object_put(info); goto done; }
      lease = incomplete ? la_private_file(lock_path, e) : existing_file(lock_path, e);
      if (lease < 0 || flock(lease, LOCK_EX | LOCK_NB)) { json_object_put(info); la_fail(e, "Session still has an owner or ownership cannot be verified; stop it before removal"); goto done; }
      if ((incomplete ? unpublished_contents(index, root, id, e) : unresolved(index, root, id, &activity, pane, e)) ||
          eligible(index, wid, id, activity, condition, e) || terminal(hooks, id, *pane ? pane : NULL, false, e) || fstat(dir, &identity)) { json_object_put(info); goto done; }
    } else if (!incomplete || unpublished_contents(index, root, id, e)) { json_object_put(info); goto done; }
    char token[LA_ID_BYTES];
    if (la_id(token, e) || sql(index, "BEGIN IMMEDIATE", e)) { json_object_put(info); goto done; }
    sqlite3_stmt *q = query(index, "INSERT INTO session_removals(session,workspace,name,token,pane,device,inode,planned_bytes,started_ms) VALUES(?,?,?,?,?,?,?,?,?)", e);
    int rc = -1;
    if (q) {
      bind(q, 1, id); bind(q, 2, wid); bind(q, 3, la_string(info, "name")); bind(q, 4, token); bind(q, 5, *pane ? pane : NULL);
      sqlite3_bind_int64(q, 6, (sqlite3_int64)(uint64_t)identity.st_dev); sqlite3_bind_int64(q, 7, (sqlite3_int64)(uint64_t)identity.st_ino);
      sqlite3_bind_int64(q, 8, (sqlite3_int64)bytes); sqlite3_bind_int64(q, 9, la_now_ms()); rc = done(index, q, e);
    }
    json_object_put(info);
    q = !rc ? query(index, "DELETE FROM sessions WHERE id=? AND workspace=?", e) : NULL;
    if (q) { bind(q, 1, id); bind(q, 2, wid); rc = done(index, q, e); if (!rc && !incomplete && sqlite3_changes(index) != 1) rc = -1; }
    else rc = -1;
    q = !rc ? query(index, "DELETE FROM session_creations WHERE id=? AND workspace=?", e) : NULL;
    if (q) { bind(q, 1, id); bind(q, 2, wid); rc = done(index, q, e); } else rc = -1;
    if (!rc) rc = sql(index, "COMMIT", e);
    if (rc) { sql(index, "ROLLBACK", NULL); goto done; }
    json_object_put(job_list); job_list = jobs(index, wid, id, e);
    if (!job_list || !json_object_array_length(job_list)) goto done;
    job = json_object_get(json_object_array_get_idx(job_list, 0)); checkpoint(hooks, "marked");
  }
  const char *token = la_string(job, "token"), *pane = la_string(job, "pane");
  if (terminal(hooks, id, pane, true, e) || la_private_dir(trash_path, e)) goto done;
  trash = open_directory(trash_path, e); if (trash < 0) goto done;
  snprintf(target, sizeof(target), "%s-%s", id, token);
  struct stat original, moved; bool at_source = !fstatat(parent, id, &original, AT_SYMLINK_NOFOLLOW);
  if (!at_source && errno != ENOENT) goto done;
  bool at_trash = !fstatat(trash, target, &moved, AT_SYMLINK_NOFOLLOW);
  if (!at_trash && errno != ENOENT) goto done;
  if (at_source && at_trash) { la_fail(e, "Both original and removal directories exist; inspect without deleting either"); goto done; }
  struct stat *identity = at_source ? &original : at_trash ? &moved : NULL;
  if (identity && (!private_dir(identity) || (uint64_t)identity->st_dev != json_object_get_uint64(field(job, "device")) ||
      (uint64_t)identity->st_ino != json_object_get_uint64(field(job, "inode")))) { la_fail(e, "Removal directory identity changed; no replacement directory was deleted"); goto done; }
  if (at_source) {
    if (renameat2(parent, id, trash, target, RENAME_NOREPLACE) || fsync(parent) || fsync(trash)) goto done;
    checkpoint(hooks, "renamed"); at_trash = true;
  }
  if (at_trash) {
    if (dir >= 0) { close(dir); dir = -1; }
    dir = openat(trash, target, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); struct stat st;
    if (dir < 0 || fstat(dir, &st) || (uint64_t)st.st_dev != json_object_get_uint64(field(job, "device")) ||
        (uint64_t)st.st_ino != json_object_get_uint64(field(job, "inode")) || remove_tree(dir, hooks, e) ||
        unlinkat(trash, target, AT_REMOVEDIR) || fsync(trash)) goto done;
  }
  checkpoint(hooks, "data_removed");
  if (la_storage_forget(root, wid, id, e)) goto done;
  checkpoint(hooks, "quota_released");
  answer = json_object_new_object();
  json_object_object_add(answer, "schema", json_object_new_int(1)); json_object_object_add(answer, "session", json_object_new_string(id));
  json_object_object_add(answer, "workspace", json_object_new_string(wid)); json_object_object_add(answer, "removal", json_object_get(field(job, "token")));
  json_object_object_add(answer, "data_removed", json_object_new_boolean(true));
  json_object_object_add(answer, "planned_logical_bytes", json_object_get(field(job, "planned_logical_bytes")));
  json_object_object_add(answer, "at_ms", json_object_new_int64(la_now_ms()));
  if (sql(index, "BEGIN IMMEDIATE", e)) { json_object_put(answer); answer = NULL; goto done; }
  sqlite3_stmt *q = query(index, "INSERT INTO removal_receipts(session,workspace,at_ms,data) VALUES(?,?,?,?)", e); int rc = -1;
  if (q) {
    bind(q, 1, id); bind(q, 2, wid); sqlite3_bind_int64(q, 3, la_now_ms()); bind(q, 4, json_object_to_json_string_ext(answer, JSON_C_TO_STRING_PLAIN)); rc = done(index, q, e);
  }
  q = !rc ? query(index, "DELETE FROM session_removals WHERE session=? AND workspace=? AND token=?", e) : NULL;
  if (q) { bind(q, 1, id); bind(q, 2, wid); bind(q, 3, token); rc = done(index, q, e); if (!rc && sqlite3_changes(index) != 1) rc = -1; }
  else rc = -1;
  q = !rc ? query(index, "DELETE FROM removal_receipts WHERE workspace=? AND session NOT IN (SELECT session FROM removal_receipts WHERE workspace=? ORDER BY at_ms DESC,session LIMIT 128)", e) : NULL;
  if (q) { bind(q, 1, wid); bind(q, 2, wid); rc = done(index, q, e); } else rc = -1;
  if (!rc) rc = sql(index, "COMMIT", e);
  if (rc) { sql(index, "ROLLBACK", NULL); json_object_put(answer); answer = NULL; }
  else checkpoint(hooks, "committed");
done:
  if (!answer && !e->text[0]) la_fail(e, "Session removal is incomplete; inspect removals and retry the same session ID");
  if (dir >= 0) close(dir);
  if (lease >= 0) close(lease);
  if (trash >= 0) close(trash);
  if (parent >= 0) close(parent);
  close(guard);
  json_object_put(job); json_object_put(job_list); return answer;
}
json_object *la_session_remove(const char *root, sqlite3 *index, const char *wid, const char *id, const la_removal_hooks *hooks, la_error *e) {
  return remove_session(root, index, wid, id, hooks, NULL, e);
}
static json_object *policy(sqlite3 *db, const char *wid, la_error *e) {
  sqlite3_stmt *q = query(db, "SELECT days,keep,revision FROM workspace_retention WHERE workspace=?", e); if (!q) return NULL;
  bind(q, 1, wid); int status = sqlite3_step(q);
  int64_t days = status == SQLITE_ROW ? sqlite3_column_int64(q, 0) : 0, keep = status == SQLITE_ROW ? sqlite3_column_int64(q, 1) : 5,
    revision = status == SQLITE_ROW ? sqlite3_column_int64(q, 2) : 0;
  sqlite3_finalize(q);
  if ((status != SQLITE_ROW && status != SQLITE_DONE) || days < 0 || days > 3650 || keep < 0 || keep > LA_RETENTION_SESSION_LIMIT || revision < 0) {
    la_fail(e, "Invalid workspace retention policy"); return NULL;
  }
  json_object *o = json_object_new_object(); json_object_object_add(o, "days", json_object_new_int64(days));
  json_object_object_add(o, "keep", json_object_new_int64(keep)); json_object_object_add(o, "revision", json_object_new_int64(revision)); return o;
}
json_object *la_retention_policy(const char *root, sqlite3 *db, const char *wid, bool update, unsigned days, unsigned keep, la_error *e) {
  if (!update) return policy(db, wid, e);
  if (days > 3650 || keep > LA_RETENTION_SESSION_LIMIT || !la_valid_id(wid)) { la_fail(e, "Invalid retention days/keep policy"); return NULL; }
  int guard = la_lifecycle_guard(root, false, e); if (guard < 0) return NULL;
  sqlite3_stmt *q = query(db, "INSERT INTO workspace_retention(workspace,days,keep,revision) VALUES(?,?,?,1) ON CONFLICT(workspace) DO UPDATE SET days=excluded.days,keep=excluded.keep,revision=revision+1 WHERE revision<9223372036854775807", e);
  if (!q) { close(guard); return NULL; }
  bind(q, 1, wid); sqlite3_bind_int(q, 2, (int)days); sqlite3_bind_int(q, 3, (int)keep); int rc = done(db, q, e);
  if (!rc && sqlite3_changes(db) != 1) { la_fail(e, "Retention policy revision exhausted"); rc = -1; }
  close(guard); return rc ? NULL : policy(db, wid, e);
}
json_object *la_retention(const char *root, sqlite3 *db, const char *wid, bool apply, const la_removal_hooks *hooks, la_error *e) {
  json_object *p = policy(db, wid, e), *list = la_sessions(db, wid, e), *rows = json_object_new_array(), *pending = NULL;
  if (!p || !list || json_object_array_length(list) > LA_RETENTION_SESSION_LIMIT) goto fail;
  int64_t now = la_now_ms(), days = json_object_get_int64(field(p, "days"));
  retention_condition condition = {true, json_object_get_int64(field(p, "revision")), now-days*INT64_C(86400000), (unsigned)json_object_get_int(field(p, "keep"))};
  for (size_t i = 0; i < json_object_array_length(list); ++i) {
    json_object *session = json_object_array_get_idx(list, i), *row = json_object_new_object();
    const char *id = la_string(session, "id"), *reason = !days ? "disabled" : i < condition.keep ? "keep_newest" : NULL;
    json_object_object_add(row, "id", json_object_new_string(id)); json_object_object_add(row, "name", json_object_get(field(session, "name")));
    la_error observed = {{0}}; int owned = la_session_owned(root, id, &observed); int64_t activity = 0; char pane[32];
    if (!reason && owned != 0) reason = owned > 0 ? "owner_present" : "ownership_unverified";
    if (!reason && unresolved(db, root, id, &activity, pane, &observed)) reason = "pending_or_unverifiable";
    if (!reason && activity > condition.cutoff) reason = "recent_activity";
    json_object_object_add(row, "eligible", json_object_new_boolean(reason == NULL));
    json_object_object_add(row, "reason", json_object_new_string(reason ? reason : "expired"));
    if (activity) json_object_object_add(row, "last_activity_ms", json_object_new_int64(activity));
    if (!reason && apply) {
      json_object *removed = remove_session(root, db, wid, id, hooks, &condition, &observed);
      if (removed) json_object_object_add(row, "receipt", removed);
      else json_object_object_add(row, "refused", json_object_new_string(observed.text));
    }
    json_object_array_add(rows, row);
  }
  pending = jobs(db, wid, NULL, e); if (!pending) goto fail;
  json_object *answer = json_object_new_object();
  json_object_object_add(answer, "schema", json_object_new_int(1)); json_object_object_add(answer, "workspace", json_object_new_string(wid));
  json_object_object_add(answer, "policy", p); p = NULL; json_object_object_add(answer, "apply", json_object_new_boolean(apply));
  json_object_object_add(answer, "at_ms", json_object_new_int64(now)); json_object_object_add(answer, "sessions", rows); rows = NULL;
  json_object_object_add(answer, "pending_removals", pending); pending = NULL; json_object_put(list); return answer;
fail:
  json_object_put(p); json_object_put(list); json_object_put(rows); json_object_put(pending);
  if (!e->text[0]) la_fail(e, "Cannot inspect workspace retention within its limits");
  return NULL;
}
