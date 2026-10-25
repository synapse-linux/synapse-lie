/* SPDX-License-Identifier: MIT */
#include "artifact.h"
#include "storage.h"
#include "lie/text.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static json_object *field(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static bool hash_valid(const char *s) {
  return s && strlen(s) == 64 && strspn(s, "0123456789abcdef") == 64;
}
static void hex_digest(const unsigned char digest[32], char out[65]) {
  static const char hex[] = "0123456789abcdef";
  for (unsigned i = 0; i < 32; ++i) { out[2*i] = hex[digest[i] >> 4]; out[2*i+1] = hex[digest[i] & 15]; }
  out[64] = 0;
}
static sqlite3_stmt *query(la_store *s, const char *sql, la_error *e) {
  sqlite3_stmt *q = NULL;
  if (sqlite3_prepare_v2(s->db, sql, -1, &q, NULL) != SQLITE_OK) la_fail(e, "Cannot inspect artifact registry: %s", sqlite3_errmsg(s->db));
  return q;
}
static int tables(la_store *s, la_error *e) {
  sqlite3_stmt *q = query(s, "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name IN ('artifacts','artifact_refs')", e);
  int n = q && sqlite3_step(q) == SQLITE_ROW ? sqlite3_column_int(q, 0) : -1; sqlite3_finalize(q);
  if (n == 0) return 0;
  if (n == 2) return 1;
  la_fail(e, "Artifact registry is incomplete or unavailable"); return -1;
}
static int directory(la_store *s, bool create, la_error *e) {
  char sessions[LA_PATH_LIMIT], session[LA_PATH_LIMIT], path[LA_PATH_LIMIT];
  if (!la_valid_id(s->id) || la_join(sessions, s->root, "sessions", e) || la_join(session, sessions, s->id, e) ||
      la_join(path, session, "artifacts", e) || (create && la_private_dir(path, e))) return -1;
  int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); struct stat st;
  if (fd < 0 && errno == ENOENT && !create) { la_fail(e, "Artifact directory is missing"); return -2; }
  if (fd < 0 || fstat(fd, &st) || st.st_uid != getuid() || (st.st_mode & 077)) {
    if (fd >= 0) close(fd);
    la_fail(e, "Artifact directory is missing or is not a private owned directory"); return -1;
  }
  return fd;
}
static bool regular(const struct stat *st) {
  return S_ISREG(st->st_mode) && st->st_uid == getuid() && !(st->st_mode & 077) && st->st_nlink == 1 &&
    st->st_size >= 0 && (uint64_t)st->st_size <= LA_ARTIFACT_MAX_BYTES;
}
static bool same_file(const struct stat *a, const struct stat *b) {
  return a->st_dev == b->st_dev && a->st_ino == b->st_ino && a->st_size == b->st_size &&
    a->st_mtim.tv_sec == b->st_mtim.tv_sec && a->st_mtim.tv_nsec == b->st_mtim.tv_nsec &&
    a->st_ctim.tv_sec == b->st_ctim.tv_sec && a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}
/* A verified descriptor is never enough by itself: check the complete object
 * before returning any range, including a tiny range from a damaged suffix. */
static int verified_range(int dir, const char *hash, uint64_t bytes, la_tick tick, void *opaque,
                           unsigned char *page, uint64_t page_offset, size_t page_bytes, la_error *e) {
  if (!hash_valid(hash) || !bytes || bytes > LA_ARTIFACT_MAX_BYTES) { la_fail(e, "Invalid artifact identity or byte count"); return -1; }
  int fd = openat(dir, hash, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC); struct stat before, after;
  EVP_MD_CTX *ctx = NULL; unsigned char digest[32]; unsigned n = 0; char actual[65];
  if (fd < 0 || fstat(fd, &before) || !regular(&before) || (uint64_t)before.st_size != bytes) goto fail;
  ctx = EVP_MD_CTX_new(); if (!ctx || !EVP_DigestInit_ex(ctx, EVP_sha256(), NULL)) goto fail;
  char buffer[65536]; uint64_t offset = 0;
  while (offset < bytes) {
    if (tick && !tick(opaque)) { la_fail(e, "Artifact verification cancelled"); EVP_MD_CTX_free(ctx); close(fd); return -1; }
    size_t want = bytes-offset < sizeof(buffer) ? (size_t)(bytes-offset) : sizeof(buffer);
    ssize_t got = pread(fd, buffer, want, (off_t)offset);
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0 || !EVP_DigestUpdate(ctx, buffer, (size_t)got)) goto fail;
    if (page && offset < page_offset+page_bytes && page_offset < offset+(uint64_t)got) {
      uint64_t first = offset > page_offset ? offset : page_offset;
      uint64_t end = offset+(uint64_t)got < page_offset+page_bytes ? offset+(uint64_t)got : page_offset+page_bytes;
      memcpy(page+(size_t)(first-page_offset), buffer+(size_t)(first-offset), (size_t)(end-first));
    }
    offset += (uint64_t)got;
  }
  if (!EVP_DigestFinal_ex(ctx, digest, &n) || n != 32) goto fail;
  hex_digest(digest, actual);
  if (strcmp(actual, hash) || fstat(fd, &after) || !regular(&after) || !same_file(&before, &after)) goto fail;
  EVP_MD_CTX_free(ctx); return fd;
fail:
  EVP_MD_CTX_free(ctx); if (fd >= 0) close(fd);
  la_fail(e, "Artifact %s is missing, changed or corrupt; original results are not replaced", hash); return -1;
}
static int verified_file(int dir, const char *hash, uint64_t bytes, la_tick tick, void *opaque, la_error *e) {
  return verified_range(dir, hash, bytes, tick, opaque, NULL, 0, 0, e);
}
static int scan(int fd, uint64_t *bytes, unsigned *files, json_object **names, la_error *e) {
  *bytes = 0; *files = 0; if (names) *names = NULL;
  int duplicate = fcntl(fd, F_DUPFD_CLOEXEC, 0);
  DIR *dir = duplicate >= 0 ? fdopendir(duplicate) : NULL;
  if (!dir) { if (duplicate >= 0) close(duplicate); la_fail(e, "Cannot scan artifact directory"); return -1; }
  rewinddir(dir); json_object *all = names ? json_object_new_array() : NULL; int rc = 0; struct dirent *entry;
  for (;;) {
    errno = 0; entry = readdir(dir);
    if (!entry) { if (errno) rc = -1; break; }
    const char *name = entry->d_name;
    if (!strcmp(name, ".") || !strcmp(name, "..")) continue;
    struct stat st;
    if ((!hash_valid(name) && (strncmp(name, ".tmp-", 5) || !la_valid_id(name+5))) ||
        fstatat(fd, name, &st, AT_SYMLINK_NOFOLLOW) || !regular(&st) ||
        *files == LA_ARTIFACT_SESSION_FILES || (uint64_t)st.st_size > LA_ARTIFACT_SESSION_BYTES-*bytes) { rc = -1; break; }
    *bytes += (uint64_t)st.st_size; ++*files;
    if (all) json_object_array_add(all, json_object_new_string(name));
  }
  closedir(dir);
  if (rc) { json_object_put(all); la_fail(e, "Artifact directory is invalid or exceeds its session byte/file ceiling"); return -1; }
  if (names) *names = all;
  return 0;
}
int la_artifact_usage(la_store *s, uint64_t *bytes, unsigned *files, la_error *e) {
  *bytes = 0; *files = 0; int fd = directory(s, false, e);
  if (fd == -2) { e->text[0] = 0; return 0; }
  if (fd < 0) return -1;
  int rc = scan(fd, bytes, files, NULL, e); close(fd); return rc;
}
int la_artifact_admit(la_store *s, la_error *e) {
  int fd = directory(s, true, e); if (fd < 0) return -1;
  uint64_t bytes; unsigned files; int rc = scan(fd, &bytes, &files, NULL, e); close(fd);
  if (!rc && (files >= LA_ARTIFACT_SESSION_FILES || LA_ARTIFACT_MAX_BYTES > LA_ARTIFACT_SESSION_BYTES-bytes)) {
    la_fail(e, "Artifact session ceiling lacks output headroom; stop the owner and inspect/prune unregistered objects"); rc = -1;
  }
  if (!rc) rc = la_store_capacity(s, 65536, bytes+LA_ARTIFACT_MAX_BYTES, e);
  return rc;
}
static int publish(la_store *s, const char *raw, size_t bytes, char hash[65], la_error *e) {
  unsigned char digest[32]; unsigned n = 0;
  if (!bytes || bytes > LA_ARTIFACT_MAX_BYTES || !EVP_Digest(raw, bytes, digest, &n, EVP_sha256(), NULL) || n != 32) {
    la_fail(e, "Artifact payload exceeds its limit or cannot be hashed"); return -1;
  }
  hex_digest(digest, hash); int dir = directory(s, true, e); if (dir < 0) return -1;
  struct stat exists;
  if (!fstatat(dir, hash, &exists, AT_SYMLINK_NOFOLLOW)) {
    int fd = verified_file(dir, hash, bytes, NULL, NULL, e); close(dir);
    if (fd < 0) return -1;
    close(fd); return 0;
  }
  if (errno != ENOENT) { close(dir); la_fail(e, "Cannot inspect artifact destination"); return -1; }
  uint64_t used; unsigned files;
  if (scan(dir, &used, &files, NULL, e) || files >= LA_ARTIFACT_SESSION_FILES || bytes > LA_ARTIFACT_SESSION_BYTES-used) {
    close(dir); la_fail(e, "Artifact session byte/file ceiling exceeded"); return -1;
  }
  if (la_store_capacity(s, 65536, used+bytes, e)) { close(dir); return -1; }
  char id[LA_ID_BYTES], temporary[40];
  if (la_id(id, e)) { close(dir); return -1; }
  snprintf(temporary, sizeof(temporary), ".tmp-%s", id);
  int fd = openat(dir, temporary, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) { close(dir); la_fail(e, "Cannot create artifact staging file: %s", strerror(errno)); return -1; }
  int rc = 0;
  for (size_t offset = 0; offset < bytes;) {
    size_t want = bytes-offset < 65536 ? bytes-offset : 65536;
    ssize_t wrote = write(fd, raw+offset, want);
    if (wrote < 0 && errno == EINTR) continue;
    if (wrote <= 0) { rc = -1; break; }
    offset += (size_t)wrote;
  }
  if (!rc && (fchmod(fd, 0400) || fsync(fd))) rc = -1;
  if (close(fd)) rc = -1;
  if (!rc && renameat2(dir, temporary, dir, hash, RENAME_NOREPLACE)) rc = -1;
  if (!rc && fsync(dir)) rc = -1;
  if (rc) { int saved = errno; unlinkat(dir, temporary, 0); (void)fsync(dir); la_fail(e, "Cannot persist artifact %s: %s", hash, strerror(saved)); }
  close(dir); return rc;
}
static json_object *descriptor(const char *hash, uint64_t bytes) {
  json_object *o = json_object_new_object();
  json_object_object_add(o, "schema", json_object_new_int(1));
  json_object_object_add(o, "sha256", json_object_new_string(hash));
  json_object_object_add(o, "bytes", json_object_new_uint64(bytes));
  json_object_object_add(o, "media_type", json_object_new_string("application/json")); return o;
}
json_object *la_artifact_externalize(la_store *s, json_object *result, json_object **ref, la_error *e) {
  *ref = NULL; size_t bytes = 0;
  const char *wire = json_object_to_json_string_length(result, JSON_C_TO_STRING_PLAIN, &bytes);
  if (!wire) { la_fail(e, "Cannot encode tool result"); return NULL; }
  if (bytes <= LA_ARTIFACT_INLINE_BYTES) return json_object_get(result);
  char hash[65]; if (publish(s, wire, bytes, hash, e)) return NULL;
  *ref = descriptor(hash, bytes); json_object *o = json_object_new_object();
  json_object_object_add(o, "external_result", json_object_new_boolean(true));
  json_object_object_add(o, "artifact", json_object_get(*ref));
  static const char *keys[] = {"path","sha256","exit_code","truncated","timed_out","cancelled","encoding","error","outcome_unknown"};
  for (size_t i = 0; i < sizeof(keys)/sizeof(keys[0]); ++i) {
    json_object *v = field(result, keys[i]); size_t length = 0;
    if (v && json_object_to_json_string_length(v, JSON_C_TO_STRING_PLAIN, &length) && length <= 1024)
      json_object_object_add(o, keys[i], json_object_get(v));
  }
  size_t preview = bytes < 1024 ? bytes : 1024;
  while (preview && preview < bytes && ((unsigned char)wire[preview] & 0xc0) == 0x80) --preview;
  json_object_object_add(o, "preview", json_object_new_string_len(wire, (int)preview));
  json_object_object_add(o, "preview_complete", json_object_new_boolean(false));
  json_object_object_add(o, "retrieval", json_object_new_string("Use read_artifact with sha256, offset and limit; preview is incomplete JSON data, not a full result."));
  return o;
}
int la_artifact_validate(json_object *ref, la_error *e) {
  const char *hash = la_string(ref, "sha256"), *media = la_string(ref, "media_type");
  uint64_t bytes = json_object_get_uint64(field(ref, "bytes"));
  if (!json_object_is_type(ref, json_type_object) || json_object_object_length(ref) != 4 ||
      !json_object_is_type(field(ref, "schema"), json_type_int) || json_object_get_int(field(ref, "schema")) != 1 ||
      !json_object_is_type(field(ref, "bytes"), json_type_int) || !hash_valid(hash) || !media || strcmp(media, "application/json") ||
      !bytes || bytes > LA_ARTIFACT_MAX_BYTES) {
    la_fail(e, "Invalid schema-1 artifact descriptor"); return -1;
  }
  return 0;
}
int la_artifact_register(la_store *s, const char *operation, json_object *ref, la_error *e) {
  if (la_artifact_validate(ref, e)) return -1;
  const char *hash = la_string(ref, "sha256"), *media = la_string(ref, "media_type");
  uint64_t bytes = json_object_get_uint64(field(ref, "bytes"));
  if (!la_valid_id(operation) || sqlite3_get_autocommit(s->db)) {
    la_fail(e, "Artifact reference requires a valid enclosing result transaction"); return -1;
  }
  int dir = directory(s, false, e); if (dir < 0) return -1;
  int fd = verified_file(dir, hash, bytes, NULL, NULL, e); close(dir); if (fd < 0) return -1; close(fd);
  sqlite3_stmt *q = query(s, "INSERT INTO artifacts(sha256,bytes,media_type,created_ms) VALUES(?,?,?,?) ON CONFLICT(sha256) DO NOTHING", e);
  if (!q) return -1;
  sqlite3_bind_text(q, 1, hash, -1, SQLITE_TRANSIENT); sqlite3_bind_int64(q, 2, (sqlite3_int64)bytes);
  sqlite3_bind_text(q, 3, media, -1, SQLITE_TRANSIENT); sqlite3_bind_int64(q, 4, la_now_ms());
  int rc = sqlite3_step(q); sqlite3_finalize(q); if (rc != SQLITE_DONE) goto fail;
  q = query(s, "INSERT INTO artifact_refs(sha256,operation) SELECT sha256,? FROM artifacts WHERE sha256=? AND bytes=? AND media_type=? AND EXISTS(SELECT 1 FROM effects WHERE operation=? AND state='completed')", e);
  if (!q) return -1;
  sqlite3_bind_text(q, 1, operation, -1, SQLITE_TRANSIENT); sqlite3_bind_text(q, 2, hash, -1, SQLITE_TRANSIENT);
  sqlite3_bind_int64(q, 3, (sqlite3_int64)bytes); sqlite3_bind_text(q, 4, media, -1, SQLITE_TRANSIENT);
  sqlite3_bind_text(q, 5, operation, -1, SQLITE_TRANSIENT);
  rc = sqlite3_step(q); sqlite3_finalize(q);
  if (rc == SQLITE_DONE && sqlite3_changes(s->db) == 1) return 0;
fail:
  la_fail(e, "Cannot bind durable artifact to operation: %s", sqlite3_errmsg(s->db)); return -1;
}
int la_artifact_verify_all(la_store *s, la_tick tick, void *opaque, la_error *e) {
  int ready = tables(s, e); if (ready <= 0) return ready;
  sqlite3_stmt *q = query(s, "SELECT a.sha256,a.bytes,a.media_type,EXISTS(SELECT 1 FROM artifact_refs r WHERE r.sha256=a.sha256) FROM artifacts a ORDER BY a.sha256", e); if (!q) return -1;
  int dir = -1, rc, result = 0; unsigned count = 0;
  while ((rc = sqlite3_step(q)) == SQLITE_ROW) {
    if (++count > LA_ARTIFACT_SESSION_FILES) { result = -1; la_fail(e, "Artifact registry exceeds the file ceiling"); break; }
    const char *media = (const char *)sqlite3_column_text(q, 2);
    if (!media || strcmp(media, "application/json") || !sqlite3_column_int(q, 3)) {
      result = -1; la_fail(e, "Artifact registry has an invalid type or unbound object"); break;
    }
    if (dir < 0) dir = directory(s, false, e);
    if (dir < 0) { result = -1; break; }
    int fd = verified_file(dir, (const char *)sqlite3_column_text(q, 0), (uint64_t)sqlite3_column_int64(q, 1), tick, opaque, e);
    if (fd < 0) { result = -1; break; } close(fd);
  }
  if (!result && rc != SQLITE_DONE) { result = -1; la_fail(e, "Cannot verify artifact registry"); }
  if (dir >= 0) close(dir);
  sqlite3_finalize(q); return result;
}
static json_object *read_object(la_store *s, const char *hash, uint64_t offset, unsigned limit,
                                 la_tick tick, void *opaque, bool allow_unregistered, la_error *e) {
  int ready = tables(s, e);
  if (!hash_valid(hash) || !limit || limit > LA_ARTIFACT_PAGE_BYTES || offset > LA_ARTIFACT_MAX_BYTES || ready < 0 || (!ready && !allow_unregistered)) {
    la_fail(e, "Use an existing session artifact SHA256 and a bounded byte range"); return NULL;
  }
  int dir = directory(s, false, e); if (dir < 0) return NULL;
  uint64_t bytes = 0; bool registered = false;
  if (ready) {
    sqlite3_stmt *q = query(s, "SELECT a.bytes FROM artifacts a WHERE a.sha256=? AND EXISTS(SELECT 1 FROM artifact_refs r WHERE r.sha256=a.sha256)", e);
    if (!q) { close(dir); return NULL; }
    sqlite3_bind_text(q, 1, hash, -1, SQLITE_TRANSIENT); int rc = sqlite3_step(q);
    if (rc == SQLITE_ROW) { bytes = (uint64_t)sqlite3_column_int64(q, 0); registered = true; }
    sqlite3_finalize(q);
    if (rc != SQLITE_ROW && rc != SQLITE_DONE) { close(dir); la_fail(e, "Cannot read artifact binding"); return NULL; }
  }
  if (!registered && allow_unregistered) {
    struct stat st;
    if (!fstatat(dir, hash, &st, AT_SYMLINK_NOFOLLOW) && regular(&st)) bytes = (uint64_t)st.st_size;
  }
  if (!bytes || offset > bytes || (!registered && !allow_unregistered)) {
    close(dir); la_fail(e, "Artifact is unregistered in this session or the offset is beyond EOF"); return NULL;
  }
  unsigned char data[LA_ARTIFACT_PAGE_BYTES+1]; size_t used = bytes-offset < limit ? (size_t)(bytes-offset) : limit;
  int fd = verified_range(dir, hash, bytes, tick, opaque, data, offset, used, e); close(dir); if (fd < 0) return NULL;
  close(fd); data[used] = 0; bool utf8 = lie_utf8_valid((const char *)data, used, false);
  json_object *o = json_object_new_object();
  json_object_object_add(o, "schema", json_object_new_int(1));
  json_object_object_add(o, "session", json_object_new_string(s->id));
  json_object_object_add(o, "registered", json_object_new_boolean(registered));
  json_object_object_add(o, "sha256", json_object_new_string(hash)); json_object_object_add(o, "bytes", json_object_new_uint64(bytes));
  json_object_object_add(o, "offset", json_object_new_uint64(offset)); json_object_object_add(o, "next_offset", json_object_new_uint64(offset+used));
  json_object_object_add(o, "eof", json_object_new_boolean(offset+used == bytes));
  json_object_object_add(o, "encoding", json_object_new_string(utf8 ? "utf8" : "base64"));
  if (utf8) json_object_object_add(o, "data", json_object_new_string_len((const char *)data, (int)used));
  else {
    unsigned char encoded[4*((LA_ARTIFACT_PAGE_BYTES+2)/3)+1]; EVP_EncodeBlock(encoded, data, (int)used);
    json_object_object_add(o, "data", json_object_new_string((const char *)encoded));
  }
  return o;
}
json_object *la_artifact_read(la_store *s, const char *hash, uint64_t offset, unsigned limit,
                              la_tick tick, void *opaque, la_error *e) {
  return read_object(s, hash, offset, limit, tick, opaque, false, e);
}
json_object *la_artifact_inspect(la_store *s, const char *hash, uint64_t offset, unsigned limit,
                                 bool allow_unregistered, la_error *e) {
  return read_object(s, hash, offset, limit, NULL, NULL, allow_unregistered, e);
}
json_object *la_artifact_list(la_store *s, la_error *e) {
  int ready = tables(s, e); if (ready < 0) return NULL;
  json_object *all = json_object_new_array(); if (!ready) return all;
  sqlite3_stmt *q = query(s, "SELECT a.sha256,a.bytes,a.media_type,a.created_ms,(SELECT count(*) FROM artifact_refs r WHERE r.sha256=a.sha256) FROM artifacts a ORDER BY a.created_ms,a.sha256", e);
  if (!q) { json_object_put(all); return NULL; }
  int rc;
  while ((rc = sqlite3_step(q)) == SQLITE_ROW) {
    const char *hash = (const char *)sqlite3_column_text(q, 0), *media = (const char *)sqlite3_column_text(q, 2);
    int64_t bytes = sqlite3_column_int64(q, 1);
    if (!hash_valid(hash) || bytes <= 0 || bytes > LA_ARTIFACT_MAX_BYTES || !media || strcmp(media, "application/json") ||
        json_object_array_length(all) >= LA_ARTIFACT_SESSION_FILES) { rc = SQLITE_ERROR; break; }
    json_object *o = descriptor(hash, (uint64_t)bytes);
    json_object_object_add(o, "created_ms", json_object_new_int64(sqlite3_column_int64(q, 3)));
    json_object_object_add(o, "references", json_object_new_int64(sqlite3_column_int64(q, 4))); json_object_array_add(all, o);
  }
  sqlite3_finalize(q);
  if (rc != SQLITE_DONE) { json_object_put(all); la_fail(e, "Artifact registry is invalid or exceeds its ceiling"); return NULL; }
  return all;
}
json_object *la_artifact_inventory(la_store *s, bool include_unregistered, la_error *e) {
  json_object *registered = la_artifact_list(s, e); if (!registered) return NULL;
  json_object *o = json_object_new_object(), *limits = json_object_new_object(), *orphans = json_object_new_array();
  json_object_object_add(o, "schema", json_object_new_int(1));
  json_object_object_add(o, "session", json_object_new_string(s->id));
  json_object_object_add(o, "registered", registered);
  json_object_object_add(o, "integrity", json_object_new_string("not_checked; range reads verify the complete object"));
  json_object_object_add(limits, "inline_result_bytes", json_object_new_int64(LA_ARTIFACT_INLINE_BYTES));
  json_object_object_add(limits, "object_bytes", json_object_new_int64(LA_ARTIFACT_MAX_BYTES));
  json_object_object_add(limits, "range_bytes", json_object_new_int64(LA_ARTIFACT_PAGE_BYTES));
  json_object_object_add(limits, "session_blob_bytes", json_object_new_uint64(LA_ARTIFACT_SESSION_BYTES));
  json_object_object_add(limits, "session_blob_files", json_object_new_int64(LA_ARTIFACT_SESSION_FILES));
  json_object_object_add(limits, "workspace_journal_quota_enforced", json_object_new_boolean(la_storage_recorded(s->root, s->id)));
  json_object_object_add(o, "limits", limits);
  if (include_unregistered) {
    int dir = directory(s, false, e);
    if (dir != -2) {
      uint64_t bytes; unsigned files; json_object *names = NULL;
      if (dir < 0 || scan(dir, &bytes, &files, &names, e)) { if (dir >= 0) close(dir); goto fail; }
      for (size_t i = 0; i < json_object_array_length(names); ++i) {
        const char *name = json_object_get_string(json_object_array_get_idx(names, i)); bool found = false;
        for (size_t j = 0; j < json_object_array_length(registered); ++j)
          if (!strcmp(name, la_string(json_object_array_get_idx(registered, j), "sha256"))) { found = true; break; }
        if (found) continue;
        struct stat st;
        if (fstatat(dir, name, &st, AT_SYMLINK_NOFOLLOW) || !regular(&st)) { json_object_put(names); close(dir); goto fail; }
        json_object *entry = json_object_new_object();
        json_object_object_add(entry, hash_valid(name) ? "sha256" : "staging_file", json_object_new_string(name));
        json_object_object_add(entry, "bytes", json_object_new_int64(st.st_size)); json_object_array_add(orphans, entry);
      }
      json_object_put(names); close(dir);
    } else if (e) e->text[0] = 0;
    json_object_object_add(o, "unregistered", orphans); orphans = NULL;
  }
  json_object_put(orphans); return o;
fail:
  json_object_put(orphans); json_object_put(o);
  if (!e->text[0]) la_fail(e, "Cannot inspect artifact inventory");
  return NULL;
}
json_object *la_artifact_prune(la_store *s, la_error *e) {
  if (s->lock_fd < 0) { la_fail(e, "Artifact pruning requires the exclusive offline session writer"); return NULL; }
  json_object *pending = la_effect_pending(s, e);
  if (!pending) return NULL;
  bool blocked = json_object_array_length(pending) != 0; json_object_put(pending);
  if (blocked) { la_fail(e, "Complete or reconcile pending effects before pruning artifacts"); return NULL; }
  int dir = directory(s, true, e); if (dir < 0) return NULL;
  uint64_t bytes; unsigned files; json_object *names = NULL, *remove = json_object_new_array();
  if (scan(dir, &bytes, &files, &names, e)) goto fail;
  sqlite3_stmt *q = query(s, "SELECT 1 FROM artifacts WHERE sha256=?", e); if (!q) goto fail;
  for (size_t i = 0; i < json_object_array_length(names); ++i) {
    const char *name = json_object_get_string(json_object_array_get_idx(names, i));
    sqlite3_reset(q); sqlite3_clear_bindings(q); sqlite3_bind_text(q, 1, name, -1, SQLITE_TRANSIENT);
    int rc = sqlite3_step(q);
    if (rc == SQLITE_DONE) json_object_array_add(remove, json_object_new_string(name));
    else if (rc != SQLITE_ROW) { sqlite3_finalize(q); goto fail; }
  }
  sqlite3_finalize(q); uint64_t freed = 0;
  for (size_t i = 0; i < json_object_array_length(remove); ++i) {
    const char *name = json_object_get_string(json_object_array_get_idx(remove, i)); struct stat st;
    if (fstatat(dir, name, &st, AT_SYMLINK_NOFOLLOW) || !regular(&st) || unlinkat(dir, name, 0)) goto fail;
    freed += (uint64_t)st.st_size;
  }
  if (fsync(dir)) goto fail;
  if (la_storage_trim(s, e)) goto fail;
  json_object *receipt = json_object_new_object();
  json_object_object_add(receipt, "schema", json_object_new_int(1));
  json_object_object_add(receipt, "session", json_object_new_string(s->id));
  json_object_object_add(receipt, "removed_files", json_object_new_int64((int64_t)json_object_array_length(remove)));
  json_object_object_add(receipt, "removed_bytes", json_object_new_uint64(freed));
  json_object_object_add(receipt, "registered_removed", json_object_new_int(0));
  if (la_store_event(s, "artifact.pruned", NULL, receipt, e)) {
    json_object_put(receipt); la_fail(e, "Artifact orphans may already be removed; cleanup audit failed. Inspect storage before retrying."); goto fail;
  }
  json_object_put(remove); json_object_put(names); close(dir); return receipt;
fail:
  json_object_put(remove); json_object_put(names); close(dir);
  if (!e->text[0]) la_fail(e, "Cannot prune artifact orphans; inspect storage before retrying");
  return NULL;
}
