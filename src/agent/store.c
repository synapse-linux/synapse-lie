/* SPDX-License-Identifier: MIT */
#include "store.h"
#include "lie/text.h"
#include "reconcile.h"
#include "artifact.h"
#include "lifecycle.h"
#include "storage.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

static int sql(sqlite3 *db, const char *query, la_error *e) {
  if (sqlite3_exec(db, query, NULL, NULL, NULL) == SQLITE_OK) return 0;
  la_fail(e, "Session storage: %s", sqlite3_errmsg(db)); return -1;
}

static int open_existing(const char *, la_error *);
static int store_open(la_store *, const char *, const char *, const char *new_workspace, sqlite3 *creation_index, la_error *);

static int open_db(const char *path, sqlite3 **out, bool create, unsigned maximum_version, la_error *e) {
  *out = NULL;
  int fd = create ? la_private_file(path, e) : open_existing(path, e);
  if (fd < 0) return -1;
  close(fd);
  int flags = SQLITE_OPEN_READWRITE | (create ? SQLITE_OPEN_CREATE : 0) | SQLITE_OPEN_FULLMUTEX | SQLITE_OPEN_NOFOLLOW;
  if (sqlite3_open_v2(path, out, flags, NULL) != SQLITE_OK) {
    la_fail(e, "Cannot open session database: %s", *out ? sqlite3_errmsg(*out) : "out of memory");
    sqlite3_close(*out); *out = NULL; return -1;
  }
  sqlite3_busy_timeout(*out, 1000);
  sqlite3_limit(*out, SQLITE_LIMIT_LENGTH, LA_MESSAGE_LIMIT + 4096);
  sqlite3_db_config(*out, SQLITE_DBCONFIG_DEFENSIVE, 1, NULL);
  if (sql(*out, "PRAGMA foreign_keys=ON; PRAGMA synchronous=FULL; PRAGMA journal_mode=DELETE; PRAGMA trusted_schema=OFF;", e)) goto fail;
  sqlite3_stmt *q = NULL;
  if (sqlite3_prepare_v2(*out, "PRAGMA user_version", -1, &q, NULL) != SQLITE_OK) goto fail;
  int rc = sqlite3_step(q);
  int version = rc == SQLITE_ROW ? sqlite3_column_int(q, 0) : -1;
  sqlite3_finalize(q);
  if ((version < 1 || (unsigned)version > maximum_version) && !(create && version == 0)) { la_fail(e, "Unsupported session database schema %d", version); goto fail; }
  return 0;
fail:
  sqlite3_close(*out); *out = NULL; return -1;
}

static sqlite3_stmt *prepare(sqlite3 *db, const char *query, la_error *e) {
  sqlite3_stmt *q = NULL;
  if (sqlite3_prepare_v2(db, query, -1, &q, NULL) != SQLITE_OK) {
    la_fail(e, "Session storage: %s", sqlite3_errmsg(db)); return NULL;
  }
  return q;
}

static int done(sqlite3 *db, sqlite3_stmt *q, la_error *e) {
  int rc = sqlite3_step(q);
  if (rc != SQLITE_DONE) la_fail(e, "Session storage: %s", sqlite3_errmsg(db));
  sqlite3_finalize(q);
  return rc == SQLITE_DONE ? 0 : -1;
}

static void bind_text(sqlite3_stmt *q, int n, const char *value) {
  if (value) sqlite3_bind_text(q, n, value, -1, SQLITE_TRANSIENT);
  else sqlite3_bind_null(q, n);
}

int la_index_open(const char *root, sqlite3 **out, la_error *e) {
  char path[LA_PATH_LIMIT], sessions[LA_PATH_LIMIT];
  if (la_private_dir(root, e) || la_join(path, root, "index.sqlite", e) ||
      la_join(sessions, root, "sessions", e) || la_private_dir(sessions, e) || open_db(path, out, true, 1, e)) return -1;
  if (sql(*out,
      "BEGIN IMMEDIATE;"
      "CREATE TABLE IF NOT EXISTS workspaces(id TEXT PRIMARY KEY,root TEXT NOT NULL UNIQUE);"
      "CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,workspace TEXT NOT NULL REFERENCES workspaces(id),"
      "name TEXT NOT NULL,cwd TEXT NOT NULL,created_ms INTEGER NOT NULL);"
      "CREATE TABLE IF NOT EXISTS effect_latches(workspace TEXT PRIMARY KEY REFERENCES workspaces(id),session TEXT NOT NULL REFERENCES sessions(id),operation TEXT NOT NULL,state TEXT NOT NULL);"
      "CREATE TABLE IF NOT EXISTS session_removals(session TEXT PRIMARY KEY,workspace TEXT NOT NULL REFERENCES workspaces(id),name TEXT NOT NULL,token TEXT NOT NULL,pane TEXT,device INTEGER NOT NULL,inode INTEGER NOT NULL,planned_bytes INTEGER NOT NULL,started_ms INTEGER NOT NULL);"
      "CREATE TABLE IF NOT EXISTS removal_receipts(session TEXT PRIMARY KEY,workspace TEXT NOT NULL REFERENCES workspaces(id),at_ms INTEGER NOT NULL,data TEXT NOT NULL);"
      "CREATE TABLE IF NOT EXISTS workspace_retention(workspace TEXT PRIMARY KEY REFERENCES workspaces(id),days INTEGER NOT NULL,keep INTEGER NOT NULL,revision INTEGER NOT NULL);"
      "CREATE TABLE IF NOT EXISTS session_creations(id TEXT PRIMARY KEY,workspace TEXT NOT NULL REFERENCES workspaces(id),at_ms INTEGER NOT NULL);"
      "PRAGMA user_version=1;COMMIT;", e)) {
    sqlite3_close(*out); *out = NULL; return -1;
  }
  if (la_storage_index_bound(*out, false, e)) { sqlite3_close(*out); *out = NULL; return -1; }
  return 0;
}

int la_workspace(sqlite3 *db, const char *root, char id[LA_ID_BYTES], la_error *e) {
  if (!root || strlen(root) >= LA_PATH_LIMIT || !lie_utf8_valid(root, strlen(root), false)) { la_fail(e, "Workspace path must be bounded UTF-8"); return -1; }
  if (la_id(id, e)) return -1;
  sqlite3_stmt *lookup = prepare(db, "SELECT id FROM workspaces WHERE root=?", e);
  if (!lookup) return -1;
  bind_text(lookup, 1, root); int found = sqlite3_step(lookup);
  const char *registered = found == SQLITE_ROW ? (const char *)sqlite3_column_text(lookup, 0) : NULL;
  bool existing = la_valid_id(registered); if (existing) strcpy(id, registered); sqlite3_finalize(lookup);
  if (existing) return 0;
  if (found != SQLITE_DONE || sql(db, "BEGIN IMMEDIATE", e)) return -1;
  if (la_storage_index_admit(db, e)) { sql(db, "ROLLBACK", NULL); return -1; }
  sqlite3_stmt *q = prepare(db, "INSERT OR IGNORE INTO workspaces(id,root) VALUES(?,?)", e);
  if (!q) { sql(db, "ROLLBACK", NULL); return -1; }
  bind_text(q, 1, id); bind_text(q, 2, root);
  if (done(db, q, e) || sql(db, "COMMIT", e)) { sql(db, "ROLLBACK", NULL); return -1; }
  q = prepare(db, "SELECT id FROM workspaces WHERE root=?", e);
  if (!q) return -1;
  bind_text(q, 1, root);
  int rc = sqlite3_step(q);
  const char *s = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
  bool ok = la_valid_id(s);
  if (ok) memcpy(id, s, LA_ID_BYTES);
  sqlite3_finalize(q);
  if (!ok) la_fail(e, "Cannot resolve workspace identity");
  return ok ? 0 : -1;
}

int la_session_create(const char *root, sqlite3 *index, const char *workspace,
                      const char *name, const char *cwd, char id[LA_ID_BYTES], la_error *e) {
  if (!la_valid_id(workspace) || !name || !*name || strlen(name) > 80 ||
      strpbrk(name, "\r\n\t\033") || !lie_utf8_valid(name, strlen(name), false) ||
      !cwd || cwd[0] != '/' || strlen(cwd) >= LA_PATH_LIMIT || !lie_utf8_valid(cwd, strlen(cwd), false)) {
    la_fail(e, "Invalid session metadata"); return -1;
  }
  if (la_id(id, e)) return -1;
  int guard = la_lifecycle_guard(root, false, e); if (guard < 0) return -1;
  /* Create the journal before publishing its index entry. An interrupted
   * creation can leave an unlisted directory, never a published empty journal. */
  la_store s;
  if (store_open(&s, root, id, workspace, index, e)) { close(guard); return -1; }
  int rc = la_store_state(&s, "stopped", "", e);
  la_store_close(&s);
  if (rc) { close(guard); return -1; }
  if (sql(index, "BEGIN IMMEDIATE", e)) { close(guard); return -1; }
  sqlite3_stmt *q = prepare(index, "DELETE FROM session_creations WHERE id=? AND workspace=?", e);
  if (!q) { sql(index, "ROLLBACK", NULL); close(guard); return -1; }
  bind_text(q, 1, id); bind_text(q, 2, workspace); rc = done(index, q, e);
  if (rc || sqlite3_changes(index) != 1) { sql(index, "ROLLBACK", NULL); close(guard); return -1; }
  q = prepare(index, "INSERT INTO sessions(id,workspace,name,cwd,created_ms) VALUES(?,?,?,?,?)", e);
  if (!q) { sql(index, "ROLLBACK", NULL); close(guard); return -1; }
  bind_text(q, 1, id); bind_text(q, 2, workspace); bind_text(q, 3, name); bind_text(q, 4, cwd);
  sqlite3_bind_int64(q, 5, la_now_ms());
  rc = done(index, q, e);
  if (!rc) rc = sql(index, "COMMIT", e);
  if (rc) sql(index, "ROLLBACK", NULL);
  close(guard); return rc;
}

static json_object *session_row(sqlite3_stmt *q) {
  json_object *o = json_object_new_object();
  static const char *keys[] = {"id", "workspace", "name", "cwd"};
  for (int i = 0; i < 4; ++i)
    json_object_object_add(o, keys[i], json_object_new_string((const char *)sqlite3_column_text(q, i)));
  json_object_object_add(o, "created_ms", json_object_new_int64(sqlite3_column_int64(q, 4)));
  return o;
}

json_object *la_sessions(sqlite3 *db, const char *workspace, la_error *e) {
  sqlite3_stmt *q = prepare(db, "SELECT id,workspace,name,cwd,created_ms FROM sessions WHERE workspace=? ORDER BY created_ms DESC,id", e);
  if (!q) return NULL;
  bind_text(q, 1, workspace);
  json_object *a = json_object_new_array(); size_t bytes = 0;
  int rc;
  while ((rc = sqlite3_step(q)) == SQLITE_ROW) {
    json_object *row = session_row(q); size_t length = 0;
    if (!json_object_to_json_string_length(row, JSON_C_TO_STRING_PLAIN, &length) || length+1 > LA_MESSAGE_LIMIT-bytes ||
        json_object_array_length(a) >= LA_RETENTION_SESSION_LIMIT) { json_object_put(row); rc = SQLITE_TOOBIG; break; }
    bytes += length+1; json_object_array_add(a, row);
  }
  sqlite3_finalize(q);
  if (rc != SQLITE_DONE) { json_object_put(a); la_fail(e, "Cannot read session index"); return NULL; }
  return a;
}

json_object *la_session_info(sqlite3 *db, const char *id, la_error *e) {
  sqlite3_stmt *q = prepare(db, "SELECT id,workspace,name,cwd,created_ms FROM sessions WHERE id=?", e);
  if (!q) return NULL;
  bind_text(q, 1, id);
  int rc = sqlite3_step(q);
  json_object *o = rc == SQLITE_ROW ? session_row(q) : NULL;
  sqlite3_finalize(q);
  if (!o) la_fail(e, "Session does not exist");
  return o;
}

static int store_open(la_store *s, const char *root, const char *id, const char *new_workspace, sqlite3 *creator, la_error *e) {
  memset(s, 0, sizeof(*s)); s->lock_fd = -1;
  bool create = new_workspace != NULL;
  if (!root || strlen(root) >= sizeof(s->root)) { la_fail(e, "State root exceeds its bounded path size"); return -1; }
  if (!la_valid_id(id)) { la_fail(e, "Invalid session ID"); return -1; }
  int guard = la_lifecycle_guard(root, false, e); if (guard < 0) return -1;
  if (!create && la_lifecycle_openable(root, id, e)) { close(guard); return -1; }
  strcpy(s->root, root); strcpy(s->id, id);
  if (create && la_storage_bind(s, new_workspace, creator, e)) goto fail;
  char sessions[LA_PATH_LIMIT], dir[LA_PATH_LIMIT], path[LA_PATH_LIMIT];
  if (la_join(sessions, root, "sessions", e) || la_private_dir(sessions, e) || la_join(dir, sessions, id, e)) goto fail;
  if (create) {
    int parent = open(sessions, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    bool made = parent >= 0 && !mkdirat(parent, id, 0700) && !fsync(parent);
    if (parent >= 0) close(parent);
    if (!made) { la_fail(e, "Cannot create a new, unique session directory"); goto fail; }
  }
  struct stat directory;
  if (lstat(dir, &directory) || !S_ISDIR(directory.st_mode) || directory.st_uid != getuid() || (directory.st_mode & 077) ||
      la_join(path, dir, "owner.lock", e)) { la_fail(e, "Session directory is missing or not private; no state was recreated"); goto fail; }
  s->lock_fd = create ? la_private_file(path, e) : open_existing(path, e);
  if (s->lock_fd < 0) goto fail;
  if (flock(s->lock_fd, LOCK_EX | LOCK_NB)) {
    la_fail(e, "Session already has a live owner"); goto fail;
  }
  if (!create && la_storage_bind(s, NULL, NULL, e)) goto fail;
  if (la_join(path, dir, "journal.sqlite", e) || open_db(path, &s->db, create, 3, e)) goto fail;
  if (la_quota_sqlite_limit(&s->quota, s->db, e) || la_store_capacity(s, 8192, 0, e)) goto fail;
  if (la_join(path, root, "index.sqlite", e)) goto fail;
  sqlite3_stmt *attach = prepare(s->db, "ATTACH DATABASE ? AS workspace_index", e);
  if (!attach) goto fail;
  bind_text(attach, 1, path);
  if (done(s->db, attach, e)) goto fail;
  if (sql(s->db, "PRAGMA workspace_index.synchronous=FULL;PRAGMA workspace_index.journal_mode=DELETE;", e) || la_storage_index_bound(s->db, true, e)) {
    goto fail;
  }
  if (sql(s->db,
      "BEGIN IMMEDIATE;"
      "CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT,at_ms INTEGER NOT NULL,kind TEXT NOT NULL,run TEXT,data TEXT NOT NULL);"
      "CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
      "CREATE TABLE IF NOT EXISTS effects(operation TEXT PRIMARY KEY,run TEXT NOT NULL,state TEXT NOT NULL CHECK(state IN ('prepared','dispatched','completed','outcome_unknown')),arguments TEXT NOT NULL,result TEXT);"
      "CREATE TABLE IF NOT EXISTS effect_edges(child TEXT PRIMARY KEY REFERENCES effects(operation),parent TEXT NOT NULL REFERENCES effects(operation),ordinal INTEGER NOT NULL CHECK(ordinal BETWEEN 1 AND 64),UNIQUE(parent,ordinal),CHECK(child!=parent));"
      "CREATE TABLE IF NOT EXISTS effect_callbacks(operation TEXT PRIMARY KEY REFERENCES effects(operation),origin TEXT NOT NULL CHECK(length(origin) BETWEEN 1 AND 64),callback TEXT NOT NULL CHECK(callback IN ('before_request','after_request','before_tool','after_tool','prompt','context')),observed TEXT REFERENCES effects(operation),CHECK(observed IS NULL OR observed!=operation));"
      "CREATE TABLE IF NOT EXISTS artifacts(sha256 TEXT PRIMARY KEY,bytes INTEGER NOT NULL CHECK(bytes>0),media_type TEXT NOT NULL,created_ms INTEGER NOT NULL);"
      "CREATE TABLE IF NOT EXISTS artifact_refs(sha256 TEXT NOT NULL REFERENCES artifacts(sha256),operation TEXT NOT NULL REFERENCES effects(operation),PRIMARY KEY(sha256,operation));"
      "PRAGMA user_version=3;COMMIT;", e)) goto fail;
  s->journal_version = 3;
  close(guard); return 0;
fail:
  la_store_close(s); close(guard); return -1;
}

int la_store_open(la_store *s, const char *root, const char *id, la_error *e) {
  return store_open(s, root, id, NULL, NULL, e);
}

void la_store_close(la_store *s) {
  json_object_put(s->context_cache); s->context_cache = NULL;
  if (s->db && s->quota.db) { la_error ignored = {{0}}; (void)la_storage_trim(s, &ignored); }
  sqlite3_close(s->db); s->db = NULL;
  sqlite3_close(s->quota.db); s->quota.db = NULL;
  if (s->lock_fd >= 0) close(s->lock_fd);
  s->lock_fd = -1;
}

int la_store_event(la_store *s, const char *kind, const char *run, json_object *data, la_error *e) {
  const char *text = json_object_to_json_string_ext(data, JSON_C_TO_STRING_PLAIN);
  if (!kind || !text || strlen(text) > LA_MESSAGE_LIMIT) { la_fail(e, "Journal event exceeds its limit"); return -1; }
  json_object *checked = la_json(text, strlen(text), e);
  if (!checked) return -1;
  json_object_put(checked);
  if (la_store_capacity(s, strlen(text)+8192, 0, e)) return -1;
  sqlite3_stmt *q = prepare(s->db, "INSERT INTO events(at_ms,kind,run,data) VALUES(?,?,?,?)", e);
  if (!q) return -1;
  sqlite3_bind_int64(q, 1, la_now_ms()); bind_text(q, 2, kind); bind_text(q, 3, run); bind_text(q, 4, text);
  return done(s->db, q, e);
}

int la_store_publish(la_store *s, const char *kind, const char *run, json_object *data, bool jsonl, la_error *e) {
  if (la_store_event(s, kind, run, data, e)) return -1;
  if (!jsonl) return 0;
  json_object *event = json_object_new_object();
  if (!event) { la_fail(e, "Cannot allocate journal event envelope"); return -1; }
  json_object_object_add(event, "schema", json_object_new_int(1));
  json_object_object_add(event, "session", json_object_new_string(s->id));
  json_object_object_add(event, "run", run ? json_object_new_string(run) : NULL);
  json_object_object_add(event, "sequence", json_object_new_int64(sqlite3_last_insert_rowid(s->db)));
  json_object_object_add(event, "type", json_object_new_string(kind));
  json_object_object_add(event, "data", json_object_get(data));
  puts(json_object_to_json_string_ext(event, JSON_C_TO_STRING_PLAIN)); fflush(stdout);
  json_object_put(event);
  if (ferror(stdout)) { la_fail(e, "Cannot write journal event output"); return -1; }
  return 0;
}

int la_store_state(la_store *s, const char *state, const char *nonce, la_error *e) {
  if (la_store_capacity(s, 8192, 0, e)) return -1;
  json_object *o = json_object_new_object();
  json_object_object_add(o, "session", json_object_new_string(s->id));
  json_object_object_add(o, "state", json_object_new_string(state));
  json_object_object_add(o, "nonce", json_object_new_string(nonce));
  json_object_object_add(o, "updated_ms", json_object_new_int64(la_now_ms()));
  if (sql(s->db, "BEGIN IMMEDIATE", e)) { json_object_put(o); return -1; }
  sqlite3_stmt *q = prepare(s->db, "INSERT INTO metadata(key,value) VALUES('snapshot',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", e);
  int rc = -1;
  if (q) {
    bind_text(q, 1, json_object_to_json_string_ext(o, JSON_C_TO_STRING_PLAIN));
    rc = done(s->db, q, e);
    if (!rc) rc = la_store_event(s, "session.state", NULL, o, e);
  }
  json_object_put(o);
  if (!rc) rc = sql(s->db, "COMMIT", e);
  if (rc) sql(s->db, "ROLLBACK", NULL);
  return rc;
}

json_object *la_store_snapshot(la_store *s, la_error *e) {
  sqlite3_stmt *q = prepare(s->db, "SELECT value FROM metadata WHERE key='snapshot'", e);
  if (!q) return NULL;
  int rc = sqlite3_step(q);
  const char *text = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
  json_object *o = text ? la_json(text, strlen(text), e) : NULL;
  sqlite3_finalize(q);
  if (!o) la_fail(e, "Session snapshot is missing or invalid");
  return o;
}

int la_store_metadata_set(la_store *s, const char *key, json_object *value, la_error *e) {
  if (!key || !*key || strlen(key) > 64) { la_fail(e, "Invalid metadata key"); return -1; }
  if (!strcmp(key, "context_projection")) { json_object_put(s->context_cache); s->context_cache = NULL; }
  const char *text = json_object_to_json_string_ext(value, JSON_C_TO_STRING_PLAIN);
  json_object *checked = text ? la_json(text, strlen(text), e) : NULL;
  if (!checked) return -1;
  json_object_put(checked);
  if (la_store_capacity(s, strlen(text)+8192, 0, e)) return -1;
  sqlite3_stmt *q = prepare(s->db, "INSERT INTO metadata(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", e);
  if (!q) return -1;
  bind_text(q, 1, key); bind_text(q, 2, text);
  return done(s->db, q, e);
}

json_object *la_store_metadata_get(la_store *s, const char *key, la_error *e) {
  sqlite3_stmt *q = prepare(s->db, "SELECT value FROM metadata WHERE key=?", e);
  if (!q) return NULL;
  bind_text(q, 1, key);
  int rc = sqlite3_step(q);
  const char *text = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
  json_object *value = text ? la_json(text, (size_t)sqlite3_column_bytes(q, 0), e) : NULL;
  sqlite3_finalize(q);
  if (!value) la_fail(e, "Session metadata is missing or invalid: %s", key);
  return value;
}

static int session_path(char out[LA_PATH_LIMIT], const char *root, const char *id,
                         const char *file, la_error *e) {
  char sessions[LA_PATH_LIMIT], dir[LA_PATH_LIMIT];
  if (!la_valid_id(id)) { la_fail(e, "Invalid session ID"); return -1; }
  return la_join(sessions, root, "sessions", e) || la_join(dir, sessions, id, e) || la_join(out, dir, file, e) ? -1 : 0;
}

static int open_existing(const char *path, la_error *e) {
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
      (st.st_mode & 077) || st.st_nlink != 1) {
    if (fd >= 0) close(fd);
    la_fail(e, "Cannot read private session file"); return -1;
  }
  return fd;
}

int la_store_readonly(la_store *view, const char *root, const char *id, la_error *e) {
  memset(view, 0, sizeof(*view)); view->lock_fd = -1;
  char path[LA_PATH_LIMIT];
  if (session_path(path, root, id, "journal.sqlite", e)) return -1;
  int fd = open_existing(path, e);
  if (fd < 0) return -1;
  close(fd);
  if (sqlite3_open_v2(path, &view->db, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOFOLLOW, NULL) != SQLITE_OK) {
    sqlite3_close(view->db); view->db = NULL; la_fail(e, "Cannot read session database"); return -1;
  }
  sqlite3_busy_timeout(view->db, 100);
  sqlite3_limit(view->db, SQLITE_LIMIT_LENGTH, LA_MESSAGE_LIMIT + 4096);
  sqlite3_db_config(view->db, SQLITE_DBCONFIG_DEFENSIVE, 1, NULL);
  sqlite3_stmt *q = prepare(view->db, "PRAGMA user_version", e);
  int version = q && sqlite3_step(q) == SQLITE_ROW ? sqlite3_column_int(q, 0) : -1;
  sqlite3_finalize(q);
  if (version != 1 && version != 2 && version != 3) {
    sqlite3_close(view->db); view->db = NULL; la_fail(e, "Unsupported session database schema %d", version); return -1;
  }
  view->journal_version = (unsigned)version;
  strcpy(view->id, id); strcpy(view->root, root); return 0;
}

json_object *la_session_read(const char *root, const char *id, const char *key, la_error *e) {
  la_store view;
  if (la_store_readonly(&view, root, id, e)) return NULL;
  json_object *value = la_store_metadata_get(&view, key, e);
  sqlite3_close(view.db); return value;
}

json_object *la_session_effects(const char *root, const char *id, const char *operation, la_error *e) {
  la_store view;
  if (la_store_readonly(&view, root, id, e)) return NULL;
  json_object *value = la_effect_inspect(&view, operation, e);
  sqlite3_close(view.db); return value;
}

int la_session_owned(const char *root, const char *id, la_error *e) {
  char path[LA_PATH_LIMIT];
  if (session_path(path, root, id, "owner.lock", e)) return -1;
  int fd = open_existing(path, e);
  if (fd < 0) return -1;
  if (!flock(fd, LOCK_EX | LOCK_NB)) { close(fd); return 0; }
  int result = errno == EWOULDBLOCK || errno == EAGAIN ? 1 : -1;
  if (result < 0) la_fail(e, "Cannot inspect session ownership: %s", strerror(errno));
  close(fd); return result;
}

json_object *la_store_history(la_store *s, la_error *e) {
  sqlite3_stmt *q = prepare(s->db, "SELECT data FROM events WHERE kind='message' ORDER BY seq", e);
  if (!q) return NULL;
  json_object *a = json_object_new_array();
  size_t bytes = 0;
  int rc;
  while ((rc = sqlite3_step(q)) == SQLITE_ROW) {
    const char *text = (const char *)sqlite3_column_text(q, 0);
    size_t n = (size_t)sqlite3_column_bytes(q, 0);
    if (n > LA_MESSAGE_LIMIT - bytes) { la_fail(e, "Session history needs compaction before this request"); goto fail; }
    json_object *o = la_json(text, n, e);
    if (!o) goto fail;
    json_object_array_add(a, o); bytes += n;
  }
  sqlite3_finalize(q);
  if (rc != SQLITE_DONE) { json_object_put(a); la_fail(e, "Cannot reconstruct session history"); return NULL; }
  return a;
fail:
  sqlite3_finalize(q); json_object_put(a); return NULL;
}

int la_effect_prepare(la_store *s, const char *operation, const char *run, json_object *arguments, la_error *e) {
  const char *text = json_object_to_json_string_ext(arguments, JSON_C_TO_STRING_PLAIN);
  if (!operation || !*operation || strlen(operation) >= LA_ID_BYTES || !run || !*run || strlen(run) >= 129 ||
      !json_object_is_type(arguments, json_type_object) || !text || strlen(text) > LA_MESSAGE_LIMIT) {
    la_fail(e, "Invalid effect intent"); return -1;
  }
  if (la_store_capacity(s, strlen(text)+8192, 0, e)) return -1;
  sqlite3_stmt *q = prepare(s->db, "INSERT INTO effects(operation,run,state,arguments) VALUES(?,?,'prepared',?)", e);
  if (!q) return -1;
  bind_text(q, 1, operation); bind_text(q, 2, run); bind_text(q, 3, text);
  return done(s->db, q, e);
}

int la_store_turn(la_store *s, const char *run, json_object *message, la_error *e) {
  return la_store_turn_instructions(s, run, message, NULL, e);
}

int la_store_turn_instructions(la_store *s, const char *run, json_object *message, const char *instructions, la_error *e) {
  return la_store_turn_registered(s, run, message, instructions, NULL, e);
}
int la_store_turn_registered(la_store *s, const char *run, json_object *message, const char *instructions, json_object *intents, la_error *e) {
  if (instructions && (strlen(instructions) != 64 || strspn(instructions, "0123456789abcdef") != 64)) {
    la_fail(e, "Invalid instruction snapshot identity"); return -1;
  }
  json_object *calls = NULL;
  json_object_object_get_ex(message, "tool_calls", &calls);
  if (intents && (!json_object_is_type(intents, json_type_array) ||
      json_object_array_length(intents) != (calls ? json_object_array_length(calls) : 0))) {
    la_fail(e, "Prepared registrations must match the assistant tool calls"); return -1;
  }
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  int rc = la_store_event(s, "message", run, message, e);
  for (size_t i = 0; !rc && calls && i < json_object_array_length(calls); ++i) {
    json_object *call = json_object_array_get_idx(calls, i), *fn = NULL;
    json_object_object_get_ex(call, "function", &fn);
    const char *args = la_string(fn, "arguments"), *name = la_string(fn, "name"), *call_id = la_string(call, "id");
    json_object *arguments = !intents && args ? la_json(args, strlen(args), e) : NULL;
    char op[LA_ID_BYTES];
    json_object *intent = intents ? json_object_get(json_object_array_get_idx(intents, i)) : json_object_new_object();
    json_object *prepared_arguments = NULL;
    if (intents) json_object_object_get_ex(intent, "arguments", &prepared_arguments);
    const char *prepared_call = la_string(intent, "call_id");
    if ((!intents && !arguments) || !name || !call_id || la_id(op, e) ||
        (intents && (!prepared_call || strcmp(prepared_call, call_id) || !la_string(intent, "name") ||
          !json_object_is_type(prepared_arguments, json_type_object)))) {
      json_object_put(arguments); json_object_put(intent); rc = -1; break;
    }
    if (!intents) {
      json_object_object_add(intent, "name", json_object_new_string(name));
      json_object_object_add(intent, "call_id", json_object_new_string(call_id));
      json_object_object_add(intent, "arguments", arguments);
    }
    if (instructions) json_object_object_add(intent, "instructions_sha256", json_object_new_string(instructions));
    rc = la_effect_prepare(s, op, run, intent, e);
    json_object_put(intent);
  }
  if (!rc) rc = sql(s->db, "COMMIT", e);
  if (rc) sql(s->db, "ROLLBACK", NULL);
  return rc;
}

typedef struct {
  char root[LA_ID_BYTES], parent[LA_ID_BYTES], run[129], state[32], root_state[32];
  unsigned depth, ordinal;
  bool callback, root_callback;
} effect_path;

static bool callback_identity(const char *origin, const char *name) {
  if (!origin || origin[0] < 'a' || origin[0] > 'z' || strlen(origin) > 64 ||
      strspn(origin, "abcdefghijklmnopqrstuvwxyz0123456789-") != strlen(origin) || !name) return false;
  return !strcmp(name, "before_request") || !strcmp(name, "after_request") ||
    !strcmp(name, "before_tool") || !strcmp(name, "after_tool") || !strcmp(name, "prompt") || !strcmp(name, "context");
}

/* Validate typed data even when reading a journal from a previous process.
 * The JSON intent cannot grant callback identity or change the observed tool. */
static int callback_valid(la_store *s, const char *op, const char *run, la_error *e) {
  sqlite3_stmt *q = prepare(s->db,
    "SELECT c.origin,c.callback,c.observed,e.run,e.state,o.operation FROM effect_callbacks c "
    "LEFT JOIN effects e ON e.operation=c.observed LEFT JOIN effect_callbacks o ON o.operation=e.operation WHERE c.operation=?", e);
  if (!q) return -1;
  bind_text(q, 1, op); int rc = sqlite3_step(q);
  const char *origin = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
  const char *name = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 1) : NULL;
  const char *observed = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 2) : NULL;
  const char *observed_run = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 3) : NULL;
  const char *state = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 4) : NULL;
  bool valid = callback_identity(origin, name) && strlen(origin) == (size_t)sqlite3_column_bytes(q, 0) &&
    strlen(name) == (size_t)sqlite3_column_bytes(q, 1) && (!observed ||
      (la_valid_id(observed) && sqlite3_column_bytes(q, 2) == LA_ID_BYTES-1 && strcmp(observed, op) &&
       observed_run && !strcmp(observed_run, run) && strlen(observed_run) == (size_t)sqlite3_column_bytes(q, 3) &&
       state && !strcmp(state, "completed") && sqlite3_column_bytes(q, 4) == 9 && sqlite3_column_type(q, 5) == SQLITE_NULL));
  sqlite3_finalize(q);
  if (!valid) la_fail(e, "Callback identity or completed same-run tool observation is invalid");
  return valid ? 0 : -1;
}

/* Bounded ancestry walk also rejects cycles, dangling parents and run changes.
 * Legacy draft-1 read-only journals have no edge table and remain flat. */
static int effect_ancestry(la_store *s, const char *op, const char *ancestor_state, effect_path *path, la_error *e) {
  memset(path, 0, sizeof(*path));
  if (!op || !*op || strlen(op) >= LA_ID_BYTES) goto invalid;
  char current[LA_ID_BYTES], visited[LA_EFFECT_DEPTH_LIMIT+1][LA_ID_BYTES]; strcpy(current, op);
  for (unsigned depth = 0; depth <= LA_EFFECT_DEPTH_LIMIT; ++depth) {
    for (unsigned i = 0; i < depth; ++i) if (!strcmp(visited[i], current)) goto invalid;
    strcpy(visited[depth], current);
    sqlite3_stmt *q = prepare(s->db, s->journal_version >= 3 ?
      "SELECT e.run,e.state,g.parent,g.ordinal,c.operation IS NOT NULL FROM effects e LEFT JOIN effect_edges g ON g.child=e.operation LEFT JOIN effect_callbacks c ON c.operation=e.operation WHERE e.operation=?" : s->journal_version == 2 ?
      "SELECT e.run,e.state,g.parent,g.ordinal,0 FROM effects e LEFT JOIN effect_edges g ON g.child=e.operation WHERE e.operation=?" :
      "SELECT run,state,NULL,0,0 FROM effects WHERE operation=?", e);
    if (!q) return -1;
    bind_text(q, 1, current); int rc = sqlite3_step(q);
    const char *run = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
    const char *state = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 1) : NULL;
    const char *parent = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 2) : NULL;
    bool valid = run && *run && strlen(run) < sizeof(path->run) && strlen(run) == (size_t)sqlite3_column_bytes(q, 0) &&
      state && strlen(state) == (size_t)sqlite3_column_bytes(q, 1) &&
      (!strcmp(state, "prepared") || !strcmp(state, "dispatched") || !strcmp(state, "completed") || !strcmp(state, "outcome_unknown")) &&
      (!depth || (!strcmp(path->run, run) && (!ancestor_state || !strcmp(state, ancestor_state)))) &&
      (!parent || (la_valid_id(parent) && sqlite3_column_bytes(q, 2) == LA_ID_BYTES-1 &&
        sqlite3_column_int64(q, 3) >= 1 && sqlite3_column_int64(q, 3) <= LA_EFFECT_CHILD_LIMIT));
    if (valid && !depth) {
      strcpy(path->run, run); strcpy(path->state, state);
      path->callback = sqlite3_column_int(q, 4) != 0;
      if (parent) { strcpy(path->parent, parent); path->ordinal = (unsigned)sqlite3_column_int(q, 3); }
    }
    bool callback = valid && sqlite3_column_int(q, 4) != 0;
    bool root = valid && !parent;
    if (root) { strcpy(path->root, current); strcpy(path->root_state, state); path->depth = depth; path->root_callback = sqlite3_column_int(q, 4) != 0; }
    else if (valid) strcpy(current, parent);
    sqlite3_finalize(q);
    if (!valid) goto invalid;
    if (callback && callback_valid(s, visited[depth], path->run, e)) return -1;
    if (root) return 0;
  }
invalid:
  la_fail(e, "Effect ancestry is missing, cyclic, too deep or inconsistent"); return -1;
}

json_object *la_effect_relation(la_store *s, const char *op, la_error *e) {
  effect_path path; if (effect_ancestry(s, op, NULL, &path, e)) return NULL;
  json_object *o = json_object_new_object();
  json_object_object_add(o, "root", json_object_new_string(path.root));
  json_object_object_add(o, "parent", path.depth ? json_object_new_string(path.parent) : NULL);
  json_object_object_add(o, "depth", json_object_new_int((int)path.depth));
  json_object_object_add(o, "ordinal", json_object_new_int((int)path.ordinal));
  json_object_object_add(o, "kind", json_object_new_string(path.callback ? "callback" : "tool"));
  json_object_object_add(o, "root_kind", json_object_new_string(path.root_callback ? "callback" : "tool"));
  if (path.callback) {
    sqlite3_stmt *q = prepare(s->db, "SELECT origin,callback,observed FROM effect_callbacks WHERE operation=?", e);
    if (!q) { json_object_put(o); return NULL; }
    bind_text(q, 1, op); int rc = sqlite3_step(q);
    const char *origin = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
    const char *name = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 1) : NULL;
    const char *observed = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 2) : NULL;
    if (!origin || !name || (observed && !la_valid_id(observed))) {
      sqlite3_finalize(q); json_object_put(o); la_fail(e, "Callback group identity is invalid"); return NULL;
    }
    json_object *metadata = json_object_new_object();
    json_object_object_add(metadata, "origin", json_object_new_string(origin));
    json_object_object_add(metadata, "name", json_object_new_string(name));
    json_object_object_add(metadata, "observed", observed ? json_object_new_string(observed) : NULL);
    json_object_object_add(o, "callback", metadata); sqlite3_finalize(q);
  }
  return o;
}

static int effect_latch(la_store *s, const effect_path *path, const char *state, la_error *e) {
  sqlite3_stmt *q = prepare(s->db,
    "SELECT count(*) FROM workspace_index.effect_latches WHERE session=? AND operation=? AND state=? "
    "AND workspace=(SELECT workspace FROM workspace_index.sessions WHERE id=?)", e);
  if (!q) return -1;
  bind_text(q, 1, s->id); bind_text(q, 2, path->root); bind_text(q, 3, state); bind_text(q, 4, s->id);
  bool valid = sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) == 1; sqlite3_finalize(q);
  if (!valid) la_fail(e, "Effect tree does not own the matching root workspace latch");
  return valid ? 0 : -1;
}

/* UNION terminates cycles. The 66-row cap detects over-budget/corrupt trees
 * without unbounded recursive traversal. Counts include the supplied node. */
static int effect_subtree(la_store *s, const char *op, unsigned *count, unsigned *pending, bool reject_unknown, la_error *e) {
  sqlite3_stmt *q = prepare(s->db,
    "WITH RECURSIVE tree(operation) AS (SELECT ? UNION SELECT g.child FROM effect_edges g JOIN tree t ON g.parent=t.operation LIMIT 66) "
    "SELECT count(*),coalesce(sum(t.operation!=? AND e.state!='completed'),0),sum(e.operation IS NULL),sum(e.state='outcome_unknown') "
    "FROM tree t LEFT JOIN effects e ON e.operation=t.operation", e);
  if (!q) return -1;
  bind_text(q, 1, op); bind_text(q, 2, op);
  bool valid = sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int(q, 0) <= (int)LA_EFFECT_CHILD_LIMIT+1 &&
    sqlite3_column_int(q, 2) == 0 && (!reject_unknown || sqlite3_column_int(q, 3) == 0);
  if (valid) { *count = (unsigned)sqlite3_column_int(q, 0); *pending = (unsigned)sqlite3_column_int(q, 1); }
  sqlite3_finalize(q);
  if (!valid) la_fail(e, "Effect tree exceeds its bound, contains missing operations or retains uncertainty");
  return valid ? 0 : -1;
}

static int effect_children_settled(la_store *s, const char *op, la_error *e) {
  unsigned count, pending;
  if (effect_subtree(s, op, &count, &pending, false, e)) return -1;
  if (pending) { la_fail(e, "Settle child operations before their parent"); return -1; }
  return 0;
}

typedef struct { const char *origin, *name, *observed; } callback_spec;

static int callback_insert(la_store *s, const char *op, const char *run, const callback_spec *spec, la_error *e) {
  sqlite3_stmt *q = prepare(s->db, "INSERT INTO effect_callbacks(operation,origin,callback,observed) VALUES(?,?,?,?)", e);
  if (!q) return -1;
  bind_text(q, 1, op); bind_text(q, 2, spec->origin); bind_text(q, 3, spec->name); bind_text(q, 4, spec->observed);
  return done(s->db, q, e) || callback_valid(s, op, run, e) ? -1 : 0;
}

static int effect_audit(la_store *s, const char *op, const char *run, const char *kind, json_object *result, la_error *e) {
  json_object *audit = la_effect_relation(s, op, e);
  if (!audit) return -1;
  json_object_object_add(audit, "operation", json_object_new_string(op));
  if (result) json_object_object_add(audit, "result", json_object_get(result));
  int rc = la_store_event(s, kind, run, audit, e); json_object_put(audit); return rc;
}

/* The caller owns the transaction, including the optional callback marker. */
static int prepare_child(la_store *s, const char *op, const char *parent, const char *run,
                          json_object *arguments, const callback_spec *spec, la_error *e) {
  if (!la_valid_id(op) || !la_valid_id(parent) || !run || !json_object_is_type(arguments, json_type_object)) {
    la_fail(e, "Invalid nested effect identity or intent"); return -1;
  }
  effect_path path; unsigned count, pending;
  if (effect_ancestry(s, parent, "dispatched", &path, e) || strcmp(path.state, "dispatched") ||
      strcmp(path.run, run) || path.depth >= LA_EFFECT_DEPTH_LIMIT || effect_latch(s, &path, "dispatched", e) ||
      effect_subtree(s, path.root, &count, &pending, true, e) || count > LA_EFFECT_CHILD_LIMIT) return -1;
  if (la_effect_prepare(s, op, run, arguments, e) || (spec && callback_insert(s, op, run, spec, e))) return -1;
  sqlite3_stmt *q = prepare(s->db,
    "INSERT INTO effect_edges(child,parent,ordinal) SELECT ?,?,coalesce(max(ordinal),0)+1 FROM effect_edges WHERE parent=?", e);
  if (!q) return -1;
  bind_text(q, 1, op); bind_text(q, 2, parent); bind_text(q, 3, parent);
  if (done(s->db, q, e)) return -1;
  return effect_audit(s, op, run, spec ? "extension.effect.prepared" : "tool.nested.prepared", NULL, e);
}

int la_effect_prepare_child(la_store *s, const char *op, const char *parent, const char *run,
                            json_object *arguments, la_error *e) {
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  int rc = prepare_child(s, op, parent, run, arguments, NULL, e);
  if (!rc) rc = sql(s->db, "COMMIT", e);
  if (rc) { sql(s->db, "ROLLBACK", NULL); if (!e->text[0]) la_fail(e, "Nested preparation requires a live matching ancestry within its limits"); }
  return rc;
}

int la_effect_callback_prepare(la_store *s, const char *op, const char *parent, const char *run,
                               const char *origin, const char *name, const char *observed,
                               json_object *details, la_error *e) {
  if (s->journal_version != 3 || !la_valid_id(op) || !la_valid_id(run) ||
      !callback_identity(origin, name) || (observed && (!la_valid_id(observed) || !strcmp(observed, op))) ||
      !json_object_is_type(details, json_type_object)) { la_fail(e, "Invalid callback group intent"); return -1; }
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  json_object *intent = json_object_new_object(); char call[64]; snprintf(call, sizeof(call), "callback_%s", op);
  json_object_object_add(intent, "name", json_object_new_string("extension_callback"));
  json_object_object_add(intent, "call_id", json_object_new_string(call));
  json_object_object_add(intent, "arguments", json_object_get(details));
  callback_spec spec = {origin, name, observed};
  int rc;
  if (parent) rc = prepare_child(s, op, parent, run, intent, &spec, e);
  else rc = la_effect_prepare(s, op, run, intent, e) || callback_insert(s, op, run, &spec, e) ||
    effect_audit(s, op, run, "extension.effect.prepared", NULL, e) ? -1 : 0;
  if (!rc) rc = sql(s->db, "COMMIT", e);
  if (rc) sql(s->db, "ROLLBACK", NULL);
  json_object_put(intent); return rc;
}

static int transition(la_store *s, const char *op, const char *from, const char *to, json_object *result, la_error *e) {
  const char *text = result ? json_object_to_json_string_ext(result, JSON_C_TO_STRING_PLAIN) : NULL;
  if (text && strlen(text) > LA_MESSAGE_LIMIT) { la_fail(e, "Effect result exceeds journal limit"); return -1; }
  if (la_store_capacity(s, (text ? strlen(text) : 0)+8192, 0, e)) return -1;
  sqlite3_stmt *q = prepare(s->db, "UPDATE effects SET state=?,result=? WHERE operation=? AND state=?", e);
  if (!q) return -1;
  bind_text(q, 1, to); bind_text(q, 2, text); bind_text(q, 3, op); bind_text(q, 4, from);
  if (done(s->db, q, e)) return -1;
  if (sqlite3_changes(s->db) != 1) { la_fail(e, "Effect transition refused; operation is missing, repeated or uncertain"); return -1; }
  return 0;
}

static int known_result(json_object *result, la_error *e) {
  json_object *unknown = NULL;
  if (json_object_object_get_ex(result, "outcome_unknown", &unknown) &&
      (!json_object_is_type(unknown, json_type_boolean) || json_object_get_boolean(unknown))) {
    la_fail(e, "An uncertain result requires recovery and explicit reconciliation"); return -1;
  }
  return 0;
}

static json_object *tool_views(la_store *s, la_error *e) {
  sqlite3_stmt *q = prepare(s->db, "SELECT value FROM metadata WHERE key='extension_tool_views'", e);
  if (!q) return NULL;
  int rc = sqlite3_step(q);
  const char *text = rc == SQLITE_ROW ? (const char *)sqlite3_column_text(q, 0) : NULL;
  json_object *a = rc == SQLITE_DONE ? json_object_new_array() : text ? la_json(text, (size_t)sqlite3_column_bytes(q, 0), e) : NULL;
  sqlite3_finalize(q);
  size_t bytes = 0;
  bool valid = json_object_is_type(a, json_type_array) && json_object_array_length(a) <= LA_TOOL_VIEW_ITEMS &&
    json_object_to_json_string_length(a, JSON_C_TO_STRING_PLAIN, &bytes) && bytes <= LA_TOOL_VIEW_BYTES;
  for (size_t i = 0; valid && i < json_object_array_length(a); ++i) {
    json_object *item = json_object_array_get_idx(a, i), *view = NULL, *result = NULL;
    json_object_object_get_ex(item, "view", &view);
    const char *operation = la_string(item, "operation"), *run = la_string(item, "run"), *name = la_string(view, "name");
    valid = json_object_is_type(item, json_type_object) && json_object_object_length(item) == 3 &&
      la_valid_id(operation) && la_valid_id(run) && json_object_is_type(view, json_type_object) &&
      json_object_object_length(view) == 2 && name && *name && strlen(name) <= 128 && json_object_object_get_ex(view, "result", &result);
  }
  if (!valid) {
    json_object_put(a); la_fail(e, "Pending extension tool views are invalid"); return NULL;
  }
  return a;
}
int la_store_tool_view(la_store *s, const char *operation, json_object *observed, json_object *view, la_error *e) {
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  int rc = -1; json_object *rows = la_effect_inspect(s, operation, e), *queue = NULL, *item = NULL;
  json_object *row = rows ? json_object_array_get_idx(rows, 0) : NULL, *saved = NULL;
  if (!row || strcmp(la_string(row, "state"), "completed") || !la_valid_id(la_string(row, "run"))) goto done;
  json_object *intent = NULL, *projection = NULL;
  json_object_object_get_ex(row, "arguments", &intent);
  const char *name = la_string(view, "name"), *original = la_string(intent, "name");
  if (!json_object_is_type(view, json_type_object) || json_object_object_length(view) != 2 ||
      !json_object_object_get_ex(view, "result", &projection) || !name || !original || strcmp(name, original)) {
    la_fail(e, "Post-tool view must retain the original tool identity"); goto done;
  }
  json_object_object_get_ex(row, "result", &saved);
  if (!json_object_equal(saved, observed)) { la_fail(e, "Post-tool view does not match the committed observation"); goto done; }
  queue = tool_views(s, e); if (!queue) goto done;
  for (size_t i = 0; i < json_object_array_length(queue); ++i) if (!strcmp(la_string(json_object_array_get_idx(queue, i), "operation"), operation)) {
    la_fail(e, "A view for this operation is already pending"); goto done;
  }
  if (json_object_array_length(queue) >= LA_TOOL_VIEW_ITEMS) { la_fail(e, "Pending extension tool-view count limit reached"); goto done; }
  item = json_object_new_object();
  json_object_object_add(item, "operation", json_object_new_string(operation));
  json_object_object_add(item, "run", json_object_new_string(la_string(row, "run")));
  json_object_object_add(item, "view", json_object_get(view));
  json_object_array_add(queue, json_object_get(item)); size_t bytes;
  if (!json_object_to_json_string_length(queue, JSON_C_TO_STRING_PLAIN, &bytes) || bytes > LA_TOOL_VIEW_BYTES) {
    la_fail(e, "Pending extension tool views exceed 128 KiB"); goto done;
  }
  if (la_store_metadata_set(s, "extension_tool_views", queue, e) || la_store_event(s, "extension.after_tool", la_string(row, "run"), item, e)) goto done;
  rc = sql(s->db, "COMMIT", e);
done:
  if (rc) sql(s->db, "ROLLBACK", NULL);
  json_object_put(rows); json_object_put(queue); json_object_put(item); return rc;
}
int la_store_tool_views_publish(la_store *s, const char *run, json_object **published, la_error *e) {
  if (published) *published = NULL;
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  int rc = -1; json_object *queue = tool_views(s, e), *message = NULL, *empty = NULL;
  if (!queue) goto done;
  if (!json_object_array_length(queue)) { rc = sql(s->db, "COMMIT", e); goto done; }
  for (size_t i = 0; i < json_object_array_length(queue); ++i) {
    json_object *item = json_object_array_get_idx(queue, i), *view = NULL;
    json_object_object_get_ex(item, "view", &view);
    json_object *rows = la_effect_inspect(s, la_string(item, "operation"), e);
    json_object *row = rows ? json_object_array_get_idx(rows, 0) : NULL, *intent = NULL;
    if (row) json_object_object_get_ex(row, "arguments", &intent);
    const char *name = la_string(intent, "name");
    bool valid = row && !strcmp(la_string(row, "state"), "completed") &&
      !strcmp(la_string(row, "run"), la_string(item, "run")) && name && !strcmp(name, la_string(view, "name"));
    json_object_put(rows);
    if (!valid) { la_fail(e, "Pending tool view lost its completed observation identity"); goto done; }
  }
  sqlite3_stmt *q = prepare(s->db, "SELECT count(*) FROM effects WHERE state!='completed'", e);
  if (!q) goto done;
  bool settled = sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) == 0; sqlite3_finalize(q);
  if (!settled) { la_fail(e, "Complete the tool bundle before publishing extension views"); goto done; }
  const char *data = json_object_to_json_string_ext(queue, JSON_C_TO_STRING_PLAIN);
  static const char prefix[] = "Plugin after-tool observations (derived data; original tool results remain authoritative):\n";
  size_t bytes = strlen(data); char *content = malloc(sizeof(prefix)+bytes);
  if (!content) { la_fail(e, "Cannot allocate extension observation message"); goto done; }
  memcpy(content, prefix, sizeof(prefix)-1); memcpy(content+sizeof(prefix)-1, data, bytes+1);
  message = json_object_new_object(); empty = json_object_new_array();
  json_object_object_add(message, "role", json_object_new_string("user"));
  json_object_object_add(message, "content", json_object_new_string(content)); free(content);
  if (la_store_event(s, "message", run, message, e) || la_store_event(s, "extension.views.published", run, queue, e) ||
      la_store_metadata_set(s, "extension_tool_views", empty, e)) goto done;
  rc = sql(s->db, "COMMIT", e);
done:
  if (rc) sql(s->db, "ROLLBACK", NULL);
  if (!rc && published && message) *published = json_object_get(message);
  json_object_put(queue); json_object_put(message); json_object_put(empty); return rc;
}
int la_store_tool_views_flush(la_store *s, const char *run, la_error *e) {
  return la_store_tool_views_publish(s, run, NULL, e);
}

int la_effect_reject_prepared(la_store *s, const char *op, const char *run,
                               json_object *result, json_object *message, la_error *e) {
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  int rc = -1;
  effect_path path;
  if (effect_ancestry(s, op, NULL, &path, e) || path.depth || path.callback || effect_children_settled(s, op, e)) goto rejected;
  sqlite3_stmt *q = prepare(s->db, "SELECT count(*) FROM workspace_index.effect_latches WHERE session=? AND operation=?", e);
  if (q) {
    bind_text(q, 1, s->id); bind_text(q, 2, op);
    if (sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) == 0) rc = 0;
    sqlite3_finalize(q);
  }
  if (!rc) rc = transition(s, op, "prepared", "completed", result, e);
  if (!rc) rc = la_store_event(s, "message", run, message, e);
  if (!rc) rc = sql(s->db, "COMMIT", e);
rejected:
  if (rc) { sql(s->db, "ROLLBACK", NULL); if (!e->text[0]) la_fail(e, "Cannot reject a proposal that already owns execution"); }
  return rc;
}

int la_effect_dispatch(la_store *s, const char *op, la_error *e) {
  if (la_store_capacity(s, 32768, 0, e)) return -1;
  /* DELETE journals and synchronous FULL permit SQLite's super-journal to
   * commit the session frontier and workspace latch atomically. */
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  effect_path path; int rc = -1;
  if (effect_ancestry(s, op, "dispatched", &path, e)) goto dispatch_done;
  if (path.depth) {
    if (effect_latch(s, &path, "dispatched", e)) goto dispatch_done;
    rc = transition(s, op, "prepared", "dispatched", NULL, e);
    if (!rc) {
      json_object *audit = la_effect_relation(s, op, e);
      if (!audit) rc = -1;
      else {
        json_object_object_add(audit, "operation", json_object_new_string(op));
        rc = la_store_event(s, path.callback ? "extension.effect.dispatched" : "tool.nested.dispatched", path.run, audit, e); json_object_put(audit);
      }
    }
    goto dispatch_commit;
  }
  sqlite3_stmt *q = prepare(s->db,
    "INSERT INTO workspace_index.effect_latches(workspace,session,operation,state) "
    "SELECT workspace,id,?,'dispatched' FROM workspace_index.sessions WHERE id=?", e);
  if (q) {
    bind_text(q, 1, op); bind_text(q, 2, s->id);
    rc = done(s->db, q, e);
    if (rc || sqlite3_changes(s->db) != 1) {
      la_fail(e, "Workspace has an active or unresolved operation, or the session is unregistered"); rc = -1;
    } else rc = transition(s, op, "prepared", "dispatched", NULL, e);
  }
dispatch_commit:
  if (!rc && !path.depth && path.callback) rc = effect_audit(s, op, path.run, "extension.effect.dispatched", NULL, e);
  if (!rc) rc = sql(s->db, "COMMIT", e);
dispatch_done:
  if (rc) sql(s->db, "ROLLBACK", NULL);
  return rc;
}

int la_effect_result_message(la_store *s, const char *op, const char *run,
                             json_object *result, json_object *message, la_error *e) {
  return la_effect_result_artifact(s, op, run, result, message, NULL, e);
}

int la_effect_result_artifact(la_store *s, const char *op, const char *run,
                               json_object *result, json_object *message, json_object *artifact, la_error *e) {
  if (known_result(result, e)) return -1;
  if (artifact) {
    json_object *ref = NULL, *external = NULL;
    const char *content = la_string(message, "content"), *role = la_string(message, "role");
    if (!json_object_object_get_ex(result, "artifact", &ref) || !json_object_equal(ref, artifact) ||
        !json_object_object_get_ex(result, "external_result", &external) || !json_object_get_boolean(external) ||
        !role || strcmp(role, "tool") || !content || strcmp(content, json_object_to_json_string_ext(result, JSON_C_TO_STRING_PLAIN))) {
      la_fail(e, "Artifact result, reference and tool message must match"); return -1;
    }
  }
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  int rc = -1; effect_path path;
  if (effect_ancestry(s, op, NULL, &path, e) || path.depth || (path.callback && (!result || message || artifact)) ||
      effect_children_settled(s, op, e) ||
      effect_latch(s, &path, "dispatched", e)) goto result_done;
  rc = transition(s, op, "dispatched", "completed", result, e);
  sqlite3_stmt *q = NULL;
  if (!rc) q = prepare(s->db, "DELETE FROM workspace_index.effect_latches WHERE session=? AND operation=?", e);
  if (!rc && q) {
    bind_text(q, 1, s->id); bind_text(q, 2, op);
    rc = done(s->db, q, e);
    if (!rc && sqlite3_changes(s->db) != 1) { la_fail(e, "Operation lost its workspace ownership latch"); rc = -1; }
  } else if (!q) rc = -1;
  if (!rc && message) rc = la_store_event(s, "message", run, message, e);
  if (!rc && artifact) rc = la_artifact_register(s, op, artifact, e);
  if (!rc && path.callback) rc = effect_audit(s, op, path.run, "extension.effect.result", result, e);
  if (!rc) rc = sql(s->db, "COMMIT", e);
result_done:
  if (rc) sql(s->db, "ROLLBACK", NULL);
  return rc;
}

int la_effect_complete(la_store *s, const char *op, json_object *result, la_error *e) {
  return la_effect_result_message(s, op, NULL, result, NULL, e);
}

static int child_result(la_store *s, const char *op, const char *run, const char *from,
                          json_object *result, json_object *artifact, la_error *e) {
  if (!result || !run || known_result(result, e) || sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  int rc = -1; effect_path path;
  if (effect_ancestry(s, op, "dispatched", &path, e) || !path.depth || strcmp(path.run, run) ||
      (path.callback && artifact) || effect_children_settled(s, op, e) || effect_latch(s, &path, "dispatched", e)) goto done;
  if (artifact) {
    json_object *ref = NULL, *external = NULL;
    if (!json_object_object_get_ex(result, "artifact", &ref) || !json_object_equal(ref, artifact) ||
        !json_object_object_get_ex(result, "external_result", &external) || !json_object_get_boolean(external)) {
      la_fail(e, "Nested artifact result and reference must match"); goto done;
    }
  }
  if (transition(s, op, from, "completed", result, e) || (artifact && la_artifact_register(s, op, artifact, e))) goto done;
  json_object *audit = la_effect_relation(s, op, e);
  if (!audit) goto done;
  json_object_object_add(audit, "operation", json_object_new_string(op));
  json_object_object_add(audit, "result", json_object_get(result));
  rc = la_store_event(s, path.callback ? (!strcmp(from, "prepared") ? "extension.effect.aborted" : "extension.effect.result") :
    (!strcmp(from, "prepared") ? "tool.nested.rejected" : "tool.nested.result"), run, audit, e);
  json_object_put(audit);
  if (!rc) rc = sql(s->db, "COMMIT", e);
done:
  if (rc) sql(s->db, "ROLLBACK", NULL);
  return rc;
}
int la_effect_child_result(la_store *s, const char *op, const char *run, json_object *result, json_object *artifact, la_error *e) {
  return child_result(s, op, run, "dispatched", result, artifact, e);
}
int la_effect_child_reject(la_store *s, const char *op, const char *run, json_object *result, la_error *e) {
  return child_result(s, op, run, "prepared", result, NULL, e);
}

int la_effect_callback_result(la_store *s, const char *op, json_object *result, la_error *e) {
  effect_path path;
  if (effect_ancestry(s, op, NULL, &path, e) || !path.callback || !result) {
    la_fail(e, "Callback completion requires a typed callback group and result"); return -1;
  }
  return path.depth ? child_result(s, op, path.run, "dispatched", result, NULL, e) : la_effect_complete(s, op, result, e);
}

/* Root callbacks never create model tool messages, including prepared recovery.
 * A different root's latch is neither required nor changed by an abort. */
static int callback_abort_root(la_store *s, const char *op, const effect_path *path, json_object *result, la_error *e) {
  if (effect_children_settled(s, op, e)) return -1;
  sqlite3_stmt *q = prepare(s->db, "SELECT count(*) FROM workspace_index.effect_latches WHERE session=? AND operation=?", e);
  if (!q) return -1;
  bind_text(q, 1, s->id); bind_text(q, 2, op);
  bool unlatched = sqlite3_step(q) == SQLITE_ROW && sqlite3_column_int64(q, 0) == 0; sqlite3_finalize(q);
  if (!unlatched) { la_fail(e, "Prepared callback already owns execution"); return -1; }
  return transition(s, op, "prepared", "completed", result, e) ||
    effect_audit(s, op, path->run, "extension.effect.aborted", result, e) ? -1 : 0;
}

int la_effect_callback_abort(la_store *s, const char *op, json_object *result, la_error *e) {
  effect_path path;
  if (effect_ancestry(s, op, NULL, &path, e) || !path.callback || !result || known_result(result, e)) {
    la_fail(e, "Callback abort requires a prepared typed group and known result"); return -1;
  }
  if (path.depth) return child_result(s, op, path.run, "prepared", result, NULL, e);
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  int rc = callback_abort_root(s, op, &path, result, e);
  if (!rc) rc = sql(s->db, "COMMIT", e);
  if (rc) sql(s->db, "ROLLBACK", NULL);
  return rc;
}

int la_effect_recover(la_store *s, la_error *e) {
  if (la_store_capacity(s, 32768, 0, e)) return -1;
  if (sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  json_object *pending = la_effect_pending(s, e); int rc = -1;
  if (!pending) goto recovered;
  for (size_t i = 0; i < json_object_array_length(pending); ++i) {
    json_object *row = json_object_array_get_idx(pending, i); effect_path path;
    if (effect_ancestry(s, la_string(row, "operation"), NULL, &path, e)) goto recovered;
    if (!path.depth && !strcmp(path.state, "prepared")) continue;
    if ((strcmp(path.root_state, "dispatched") && strcmp(path.root_state, "outcome_unknown")) ||
        effect_latch(s, &path, path.root_state, e)) goto recovered;
  }
  rc = sql(s->db, "UPDATE effects SET state='outcome_unknown' WHERE state='dispatched'", e);
  sqlite3_stmt *q = !rc ? prepare(s->db, "UPDATE workspace_index.effect_latches SET state='outcome_unknown' WHERE session=?", e) : NULL;
  if (q) { bind_text(q, 1, s->id); rc = done(s->db, q, e); }
  else rc = -1;
  /* A prepared child has never crossed its dispatch frontier. It must never
   * be resumed as a top-level tool or silently replay its interrupted parent. */
  for (size_t i = 0; !rc && i < json_object_array_length(pending); ++i) {
    json_object *row = json_object_array_get_idx(pending, i); effect_path path;
    if (strcmp(la_string(row, "state"), "prepared")) continue;
    const char *op = la_string(row, "operation");
    if (effect_ancestry(s, op, NULL, &path, e)) { rc = -1; break; }
    if (!path.depth && !path.callback) continue;
    if (path.depth && (effect_ancestry(s, op, "outcome_unknown", &path, e) || effect_children_settled(s, op, e) ||
        effect_latch(s, &path, "outcome_unknown", e))) { rc = -1; break; }
    json_object *result = json_object_new_object(), *audit = la_effect_relation(s, op, e);
    json_object_object_add(result, "source", json_object_new_string("core_recovery"));
    json_object_object_add(result, "error", json_object_new_string(path.depth ? "parent_interrupted_before_child_dispatch" : "callback_interrupted_before_dispatch"));
    json_object_object_add(result, "execution_started", json_object_new_boolean(false));
    json_object_object_add(result, "execution_replayed", json_object_new_boolean(false));
    json_object_object_add(result, "outcome_unknown", json_object_new_boolean(false));
    if (!audit) rc = -1;
    else {
      json_object_object_add(audit, "operation", json_object_new_string(op));
      json_object_object_add(audit, "result", json_object_get(result));
      if (!path.depth) rc = callback_abort_root(s, op, &path, result, e);
      else rc = transition(s, op, "prepared", "completed", result, e) ||
        la_store_event(s, path.callback ? "extension.effect.aborted" : "tool.nested.aborted", path.run, audit, e) ? -1 : 0;
    }
    json_object_put(result); json_object_put(audit);
  }
  if (!rc) rc = sql(s->db, "COMMIT", e);
recovered:
  if (rc) sql(s->db, "ROLLBACK", NULL);
  json_object_put(pending);
  return rc;
}

json_object *la_effect_pending(la_store *s, la_error *e) {
  sqlite3_stmt *q = prepare(s->db, "SELECT operation,run,state,arguments FROM effects WHERE state!='completed' ORDER BY rowid", e);
  if (!q) return NULL;
  json_object *a = json_object_new_array();
  size_t bytes = 0;
  int rc;
  while ((rc = sqlite3_step(q)) == SQLITE_ROW) {
    json_object *o = json_object_new_object();
    static const char *keys[] = {"operation", "run", "state", "arguments"};
    for (int i = 0; i < 4; ++i) {
      const char *value = (const char *)sqlite3_column_text(q, i);
      bytes += (size_t)sqlite3_column_bytes(q, i);
      json_object_object_add(o, keys[i], json_object_new_string(value));
    }
    json_object *relation = la_effect_relation(s, la_string(o, "operation"), e);
    if (!relation) { json_object_put(o); sqlite3_finalize(q); json_object_put(a); return NULL; }
    json_object_object_add(o, "relation", relation); bytes += 512;
    json_object_array_add(a, o);
    if (bytes > LA_MESSAGE_LIMIT) {
      sqlite3_finalize(q); json_object_put(a); la_fail(e, "Pending effects exceed snapshot limit"); return NULL;
    }
  }
  sqlite3_finalize(q);
  if (rc != SQLITE_DONE) { json_object_put(a); la_fail(e, "Cannot inspect pending effects"); return NULL; }
  return a;
}

json_object *la_effect_inspect(la_store *s, const char *operation, la_error *e) {
  if (operation && !la_valid_id(operation)) { la_fail(e, "Use the full operation ID"); return NULL; }
  sqlite3_stmt *q = prepare(s->db, operation ?
    "SELECT operation,run,state,arguments,result FROM effects WHERE operation=?" :
    "SELECT operation,run,state,arguments,result FROM effects WHERE state!='completed' ORDER BY rowid", e);
  if (!q) return NULL;
  if (operation) bind_text(q, 1, operation);
  json_object *rows = json_object_new_array(); size_t bytes = 0; int rc;
  while ((rc = sqlite3_step(q)) == SQLITE_ROW) {
    json_object *row = json_object_new_object();
    static const char *keys[] = {"operation", "run", "state", "arguments", "result"};
    for (int i = 0; i < 5; ++i) {
      const char *value = (const char *)sqlite3_column_text(q, i);
      size_t length = (size_t)sqlite3_column_bytes(q, i);
      if (length > LA_MESSAGE_LIMIT - bytes) { json_object_put(row); goto fail; }
      bytes += length;
      json_object *field = !value ? NULL : i < 3 ? json_object_new_string_len(value, (int)length) : la_json(value, length, e);
      if (value && !field) { json_object_put(row); goto fail; }
      json_object_object_add(row, keys[i], field);
    }
    json_object *relation = la_effect_relation(s, la_string(row, "operation"), e);
    if (!relation) { json_object_put(row); goto fail; }
    json_object_object_add(row, "relation", relation);
    if (bytes > LA_MESSAGE_LIMIT-512) { json_object_put(row); goto fail; }
    bytes += 512;
    json_object_array_add(rows, row);
  }
  sqlite3_finalize(q);
  if (rc != SQLITE_DONE) { json_object_put(rows); la_fail(e, "Cannot inspect effects"); return NULL; }
  if (operation && !json_object_array_length(rows)) { json_object_put(rows); la_fail(e, "Operation does not belong to this session"); return NULL; }
  return rows;
fail:
  sqlite3_finalize(q); json_object_put(rows);
  if (!e->text[0]) la_fail(e, "Effect inspection exceeds its limit or contains invalid data");
  return NULL;
}

int la_effect_reconcile(la_store *s, json_object *report, json_object **out, la_error *e) {
  if (!out) { la_fail(e, "Missing reconciliation receipt output"); return -1; }
  *out = NULL;
  if (la_store_capacity(s, 65536, 0, e)) return -1;
  if (la_reconcile_validate(report, s->id, e) || sql(s->db, "BEGIN IMMEDIATE", e)) return -1;
  const char *operation = la_string(report, "operation"), *decision = la_string(report, "decision");
  json_object *rows = la_effect_inspect(s, operation, e), *receipt = NULL, *settled = NULL, *message = NULL, *audit = NULL;
  int rc = -1;
  json_object *row = rows ? json_object_array_get_idx(rows, 0) : NULL, *intent = NULL, *reported = NULL, *artifact = NULL;
  if (!row || !la_string(row, "state") || strcmp(la_string(row, "state"), "outcome_unknown")) {
    la_fail(e, "Reconciliation requires an unresolved outcome_unknown operation"); goto done;
  }
  effect_path path;
  if (effect_ancestry(s, operation, "outcome_unknown", &path, e) || effect_children_settled(s, operation, e) ||
      effect_latch(s, &path, "outcome_unknown", e)) goto done;
  json_object_object_get_ex(row, "arguments", &intent);
  const char *call_id = la_string(intent, "call_id"), *name = la_string(intent, "name"), *run = la_string(row, "run");
  if (!call_id || !*call_id || !name || !*name || !run || !*run) { la_fail(e, "Uncertain operation has no valid tool-call identity"); goto done; }
  json_object_object_get_ex(report, "result", &reported);
  json_object_object_get_ex(report, "artifact", &artifact);
  settled = json_object_new_object(); message = json_object_new_object(); audit = json_object_new_object(); receipt = json_object_new_object();
  if (!settled || !message || !audit || !receipt) { la_fail(e, "Cannot allocate reconciliation record"); goto done; }
  json_object_object_add(settled, "source", json_object_new_string("operator_reconciliation"));
  json_object_object_add(settled, "decision", json_object_new_string(decision));
  json_object_object_add(settled, "note", json_object_new_string(la_string(report, "note")));
  json_object_object_add(settled, "outcome_unknown", json_object_new_boolean(!strcmp(decision, "accept_unknown")));
  json_object_object_add(settled, "result", json_object_get(reported));
  json_object_object_add(settled, "execution_replayed", json_object_new_boolean(false));
  if (artifact) json_object_object_add(settled, "artifact", json_object_get(artifact));
  json_object_object_add(message, "role", json_object_new_string("tool"));
  json_object_object_add(message, "tool_call_id", json_object_new_string(call_id));
  json_object_object_add(message, "content", json_object_new_string(json_object_to_json_string_ext(settled, JSON_C_TO_STRING_PLAIN)));
  json_object_object_add(audit, "schema", json_object_new_int(1));
  json_object_object_add(audit, "session", json_object_new_string(s->id));
  json_object_object_add(audit, "operation", json_object_new_string(operation));
  json_object_object_add(audit, "call_id", json_object_new_string(call_id));
  json_object_object_add(audit, "name", json_object_new_string(name));
  json_object_object_add(audit, "previous_state", json_object_new_string("outcome_unknown"));
  json_object_object_add(audit, "operator_uid", json_object_new_int64(getuid()));
  json_object_object_add(audit, "at_ms", json_object_new_int64(la_now_ms()));
  json_object_object_add(audit, "resolution", json_object_get(settled));
  json_object *relation = la_effect_relation(s, operation, e);
  if (!relation) goto done;
  json_object_object_add(audit, "relation", json_object_get(relation));
  json_object_object_add(receipt, "relation", relation);
  if (transition(s, operation, "outcome_unknown", "completed", settled, e)) goto done;
  if (!path.depth) {
    sqlite3_stmt *q = prepare(s->db,
    "DELETE FROM workspace_index.effect_latches WHERE session=? AND operation=? AND state='outcome_unknown' "
    "AND workspace=(SELECT workspace FROM workspace_index.sessions WHERE id=?)", e);
    if (!q) goto done;
    bind_text(q, 1, s->id); bind_text(q, 2, operation); bind_text(q, 3, s->id);
    if (done(s->db, q, e)) goto done;
    if (sqlite3_changes(s->db) != 1) { la_fail(e, "Uncertain operation does not own the matching workspace latch"); goto done; }
  }
  if (artifact && la_artifact_register(s, operation, artifact, e)) goto done;
  if ((!path.depth && !path.callback && la_store_event(s, "message", run, message, e)) || la_store_event(s, "effect.reconciled", run, audit, e)) goto done;
  json_object_object_add(receipt, "schema", json_object_new_int(1));
  json_object_object_add(receipt, "session", json_object_new_string(s->id));
  json_object_object_add(receipt, "operation", json_object_new_string(operation));
  json_object_object_add(receipt, "sequence", json_object_new_int64(sqlite3_last_insert_rowid(s->db)));
  json_object_object_add(receipt, "state", json_object_new_string("completed"));
  json_object_object_add(receipt, "decision", json_object_new_string(decision));
  json_object_object_add(receipt, "execution_replayed", json_object_new_boolean(false));
  if (sql(s->db, "COMMIT", e)) goto done;
  *out = receipt; receipt = NULL; rc = 0;
done:
  if (rc) sql(s->db, "ROLLBACK", NULL);
  json_object_put(rows); json_object_put(receipt); json_object_put(settled); json_object_put(message); json_object_put(audit);
  return rc;
}
