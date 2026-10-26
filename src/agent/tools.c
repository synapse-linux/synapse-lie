/* SPDX-License-Identifier: MIT */
#include "tools.h"
#include "artifact.h"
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

#define FILE_LIMIT (1024u * 1024u)
#define OUTPUT_LIMIT (64u * 1024u)

typedef struct { const char *name, *description, *schema; bool effect; } native_tool;
static const native_tool natives[] = {
  {"read_file", "Read a UTF-8 file using a workspace-relative path (at most 1 MiB). Success returns {path,content,sha256}; use sha256 as the patch precondition. Errors return {error,...}. No ok flag is returned.",
   "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":4095}},\"required\":[\"path\"],\"additionalProperties\":false}", false},
  {"read_artifact", "Read a byte range of a registered tool-result JSON artifact from this session. The range may be incomplete JSON; use next_offset and encoding.",
   "{\"type\":\"object\",\"properties\":{\"sha256\":{\"type\":\"string\",\"minLength\":64,\"maxLength\":64},\"offset\":{\"type\":\"integer\",\"minimum\":0,\"maximum\":8388608},\"limit\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":4096}},\"required\":[\"sha256\",\"offset\",\"limit\"],\"additionalProperties\":false}", false},
  {"list_files", "List up to 256 direct entries using a workspace-relative directory path.",
   "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":4095}},\"required\":[\"path\"],\"additionalProperties\":false}", false},
  {"apply_patch", "Replace exactly one old_text at a workspace-relative file path after checking expected_sha256. Empty old_text creates a new file only. A successful replacement preserves every other byte. Success returns {path,sha256,bytes}; sha256 and bytes are calculated by C from the resulting UTF-8 file, including line endings. Use these observed metadata directly; manual character counting is unnecessary. Errors return {error,...}. No ok flag is returned.",
   "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":4095},\"expected_sha256\":{\"type\":\"string\",\"minLength\":64,\"maxLength\":64},\"old_text\":{\"type\":\"string\",\"maxLength\":1048576},\"new_text\":{\"type\":\"string\",\"maxLength\":1048576}},\"required\":[\"path\",\"expected_sha256\",\"old_text\",\"new_text\"],\"additionalProperties\":false}", true},
  {"run_command", "Run argv in the workspace, with no interactive input, bounded output and a timeout. Requires command authorization. Returns {output,encoding,exit_code,truncated,timed_out,cancelled}; require exit_code===0 and no timeout/cancellation. Errors return {error,...}.",
   "{\"type\":\"object\",\"properties\":{\"argv\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"maxLength\":65536},\"minItems\":1,\"maxItems\":128},\"timeout_ms\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":600000}},\"required\":[\"argv\",\"timeout_ms\"],\"additionalProperties\":false}", true},
  {"search_files", "Search workspace text with a literal pattern; output is bounded ripgrep JSON.",
   "{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":4096}},\"required\":[\"pattern\"],\"additionalProperties\":false}", false},
  {"git_status", "Read the workspace Git status without optional index locks or fsmonitor.",
   "{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}", false},
  {"git_diff", "Read the current Git diff with external diff and text conversion disabled.",
   "{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}", false}
};

static json_object *value(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}

/* Native-tool schema profile: closed objects, arrays, strings, integers and
 * explicit size/range constraints. External schema registration is a distinct
 * gate; unknown schemas are never passed through this native-only validator. */
static bool accepts(json_object *s, json_object *v, unsigned depth) {
  if (depth > 8) return false;
  const char *type = la_string(s, "type");
  if (!type) return false;
  if (!strcmp(type, "object")) {
    if (!json_object_is_type(v, json_type_object)) return false;
    json_object *props = value(s, "properties"), *required = value(s, "required");
    for (size_t i = 0; required && i < json_object_array_length(required); ++i) {
      const char *key = json_object_get_string(json_object_array_get_idx(required, i));
      json_object *unused = NULL;
      if (!json_object_object_get_ex(v, key, &unused)) return false;
    }
    json_object_object_foreach(v, key, item) {
      json_object *child = NULL;
      if (!json_object_object_get_ex(props, key, &child) || !accepts(child, item, depth+1)) return false;
    }
    return true;
  }
  if (!strcmp(type, "string")) {
    if (!json_object_is_type(v, json_type_string)) return false;
    const char *text = json_object_get_string(v);
    size_t bytes = (size_t)json_object_get_string_len(v), n = 0;
    if (!lie_utf8_valid(text, bytes, false)) return false;
    for (size_t i = 0; i < bytes; ++i) if (((unsigned char)text[i] & 0xc0) != 0x80) ++n;
    json_object *min = value(s, "minLength"), *max = value(s, "maxLength");
    return (!min || n >= (size_t)json_object_get_int64(min)) && (!max || n <= (size_t)json_object_get_int64(max));
  }
  if (!strcmp(type, "integer")) {
    if (!json_object_is_type(v, json_type_int)) return false;
    int64_t n = json_object_get_int64(v);
    return n >= json_object_get_int64(value(s, "minimum")) && n <= json_object_get_int64(value(s, "maximum"));
  }
  if (!strcmp(type, "array")) {
    if (!json_object_is_type(v, json_type_array)) return false;
    size_t n = json_object_array_length(v);
    if (n < (size_t)json_object_get_int64(value(s, "minItems")) || n > (size_t)json_object_get_int64(value(s, "maxItems"))) return false;
    for (size_t i = 0; i < n; ++i) if (!accepts(value(s, "items"), json_object_array_get_idx(v, i), depth+1)) return false;
    return true;
  }
  return false;
}

json_object *la_tool_catalog(la_error *e) {
  json_object *a = json_object_new_array();
  for (size_t i = 0; i < sizeof(natives)/sizeof(natives[0]); ++i) {
    json_object *schema = la_json(natives[i].schema, strlen(natives[i].schema), e);
    if (!schema) { json_object_put(a); return NULL; }
    json_object *tool = json_object_new_object(), *fn = json_object_new_object();
    json_object_object_add(tool, "type", json_object_new_string("function"));
    json_object_object_add(fn, "name", json_object_new_string(natives[i].name));
    json_object_object_add(fn, "description", json_object_new_string(natives[i].description));
    json_object_object_add(fn, "parameters", schema); json_object_object_add(tool, "function", fn);
    json_object_array_add(a, tool);
  }
  return a;
}

int la_tool_validate(const char *name, json_object *args, bool *effect, la_error *e) {
  for (size_t i = 0; i < sizeof(natives)/sizeof(natives[0]); ++i) if (name && !strcmp(name, natives[i].name)) {
    json_object *schema = la_json(natives[i].schema, strlen(natives[i].schema), e);
    if (!schema) return -1;
    bool valid = accepts(schema, args, 0);
    json_object_put(schema);
    if (!valid) { la_fail(e, "Tool arguments do not satisfy the native schema"); return -1; }
    if (!strcmp(name, "run_command")) {
      json_object *argv = value(args, "argv");
      size_t bytes = 0;
      for (size_t j = 0; j < json_object_array_length(argv); ++j) bytes += (size_t)json_object_get_string_len(json_object_array_get_idx(argv, j));
      if (bytes > 128u * 1024u || !*json_object_get_string(json_object_array_get_idx(argv, 0))) {
        la_fail(e, "Command argument vector exceeds its limits"); return -1;
      }
    }
    *effect = natives[i].effect; return 0;
  }
  la_fail(e, "Unknown tool"); return -1;
}

static int parent_fd(const char *root, const char *path, char name[LA_PATH_LIMIT], la_error *e) {
  if (!path || !*path || path[0] == '/' || strlen(path) >= LA_PATH_LIMIT) { la_fail(e, "Use a bounded workspace-relative path"); return -1; }
  char copy[LA_PATH_LIMIT]; strcpy(copy, path);
  int fd = open(root, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) { la_fail(e, "Cannot open workspace: %s", strerror(errno)); return -1; }
  char *save = NULL, *part = strtok_r(copy, "/", &save);
  while (part) {
    char *next = strtok_r(NULL, "/", &save);
    if (!strcmp(part, "..") || !*part) { la_fail(e, "Path leaves the workspace"); close(fd); return -1; }
    if (!next) { strcpy(name, part); return fd; }
    int child = openat(fd, part, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (child < 0) { la_fail(e, "Cannot open workspace directory: %s", strerror(errno)); close(fd); return -1; }
    close(fd); fd = child; part = next;
  }
  close(fd); la_fail(e, "Invalid workspace path"); return -1;
}

static int read_at(int parent, const char *name, char **out, size_t *bytes, mode_t *mode, la_error *e) {
  *out = NULL; *bytes = 0;
  int fd = openat(parent, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  if (fd < 0) { la_fail(e, "Cannot open workspace file: %s", strerror(errno)); return -1; }
  struct stat st;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || st.st_size > FILE_LIMIT) {
    la_fail(e, "Expected a regular workspace file of at most 1 MiB"); close(fd); return -1;
  }
  char *text = malloc(FILE_LIMIT + 1);
  if (!text) { la_fail(e, "Cannot allocate file buffer"); close(fd); return -1; }
  size_t used = 0;
  while (used <= FILE_LIMIT) {
    ssize_t n = read(fd, text + used, FILE_LIMIT + 1 - used);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) { la_fail(e, "Cannot read file: %s", strerror(errno)); free(text); close(fd); return -1; }
    if (!n) break;
    used += (size_t)n;
  }
  close(fd);
  if (used > FILE_LIMIT || !lie_utf8_valid(text, used, false)) { la_fail(e, "Expected a UTF-8 text file within the byte limit"); free(text); return -1; }
  text[used] = 0; *out = text; *bytes = used; *mode = st.st_mode & 0777;
  return 0;
}

static void sha256(const char *text, size_t bytes, char hex[65]) {
  unsigned char digest[EVP_MAX_MD_SIZE]; unsigned int size = 0;
  if (!EVP_Digest(text, bytes, digest, &size, EVP_sha256(), NULL) || size != 32) { hex[0] = 0; return; }
  static const char chars[] = "0123456789abcdef";
  for (size_t i = 0; i < 32; ++i) { hex[2*i] = chars[digest[i] >> 4]; hex[2*i+1] = chars[digest[i] & 15]; }
  hex[64] = 0;
}

static json_object *read_file(const la_tool_context *ctx, json_object *args, la_error *e) {
  const char *path = la_string(args, "path"); char name[LA_PATH_LIMIT];
  int parent = parent_fd(ctx->workspace, path, name, e);
  if (parent < 0) return NULL;
  char *text = NULL; size_t n = 0; mode_t mode = 0;
  int rc = read_at(parent, name, &text, &n, &mode, e); close(parent);
  if (rc) return NULL;
  char hash[65]; sha256(text, n, hash);
  if (!*hash) { free(text); la_fail(e, "Cannot hash workspace file"); return NULL; }
  json_object *o = json_object_new_object();
  json_object_object_add(o, "path", json_object_new_string(path));
  json_object_object_add(o, "content", json_object_new_string_len(text, (int)n));
  json_object_object_add(o, "sha256", json_object_new_string(hash)); free(text);
  return o;
}

static json_object *patch(const la_tool_context *ctx, json_object *args, la_error *e) {
  char name[LA_PATH_LIMIT], temp[64], hash[65], id[LA_ID_BYTES];
  const char *old = la_string(args, "old_text"), *replacement = la_string(args, "new_text");
  const char *expected = la_string(args, "expected_sha256");
  int parent = parent_fd(ctx->workspace, la_string(args, "path"), name, e);
  if (parent < 0) return NULL;
  char *text = NULL, *next = NULL; size_t bytes = 0; mode_t mode = 0600;
  bool exists = true;
  struct stat st;
  if (fstatat(parent, name, &st, AT_SYMLINK_NOFOLLOW) && errno == ENOENT) exists = false;
  if (exists) {
    if (read_at(parent, name, &text, &bytes, &mode, e)) goto fail;
  } else {
    text = strdup("");
    if (!text) { la_fail(e, "Cannot allocate patch buffer"); goto fail; }
  }
  sha256(text, bytes, hash);
  if (!*hash || strcmp(hash, expected)) { la_fail(e, "Patch conflict: file content changed"); goto fail; }
  size_t old_n = strlen(old), new_n = strlen(replacement);
  char *at = old_n ? strstr(text, old) : text;
  if ((!old_n && exists) || !at || (old_n && strstr(at + old_n, old))) {
    la_fail(e, "Patch requires one unique match; empty old_text is reserved for a new file"); goto fail;
  }
  if (new_n > FILE_LIMIT - (bytes - old_n)) { la_fail(e, "Patched file exceeds 1 MiB"); goto fail; }
  size_t total = bytes - old_n + new_n, prefix = (size_t)(at - text);
  next = malloc(total + 1);
  if (!next) { la_fail(e, "Cannot allocate patch buffer"); goto fail; }
  memcpy(next, text, prefix); memcpy(next + prefix, replacement, new_n);
  memcpy(next + prefix + new_n, at + old_n, bytes - prefix - old_n); next[total] = 0;
  if (la_id(id, e)) goto fail;
  snprintf(temp, sizeof(temp), ".lie-agent-%s.tmp", id);
  int fd = openat(parent, temp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, mode);
  if (fd < 0) { la_fail(e, "Cannot create patch file: %s", strerror(errno)); goto fail; }
  size_t used = 0;
  bool failed = false;
  while (used < total) {
    ssize_t n = write(fd, next + used, total - used);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) { failed = true; break; }
    used += (size_t)n;
  }
  if (fchmod(fd, mode) || fsync(fd)) failed = true;
  if (close(fd)) failed = true;
  /* Recheck immediately before publication. Other agent writers share the
   * workspace lease; unrelated editors are detected by this precondition. */
  if (!failed && exists) {
    char *current = NULL; size_t count = 0; mode_t unused = 0; char current_hash[65] = {0};
    if (read_at(parent, name, &current, &count, &unused, e)) failed = true;
    else { sha256(current, count, current_hash); if (strcmp(current_hash, expected)) failed = true; }
    free(current);
  } else if (!failed && !fstatat(parent, name, &st, AT_SYMLINK_NOFOLLOW)) failed = true;
  if (failed) { unlinkat(parent, temp, 0); la_fail(e, "Patch conflict or persistence failure before publication"); goto fail; }
  int published = exists ? renameat(parent, temp, parent, name) : renameat2(parent, temp, parent, name, RENAME_NOREPLACE);
  if (published) { unlinkat(parent, temp, 0); la_fail(e, "Cannot publish patch: %s", strerror(errno)); goto fail; }
  bool uncertain = fsync(parent) != 0;
  sha256(next, total, hash);
  json_object *result = json_object_new_object();
  json_object_object_add(result, "path", json_object_new_string(la_string(args, "path")));
  json_object_object_add(result, "sha256", json_object_new_string(hash));
  json_object_object_add(result, "bytes", json_object_new_int64((int64_t)total));
  if (uncertain) json_object_object_add(result, "outcome_unknown", json_object_new_boolean(true));
  free(text); free(next); close(parent); return result;
fail:
  free(text); free(next); close(parent); return NULL;
}

static json_object *process_result(const la_tool_context *ctx, const char *const argv[], unsigned timeout, la_error *e) {
  la_process_result r;
  if (la_process_owned(argv, ctx->workspace, timeout, OUTPUT_LIMIT, ctx->tick, ctx->tick_context,
      ctx->store ? ctx->store->lock_fd : -1, &r, e)) {
    json_object *error = NULL;
    if (r.started) {
      error = json_object_new_object();
      json_object_object_add(error, "outcome_unknown", json_object_new_boolean(true));
      json_object_object_add(error, "error", json_object_new_string(e->text));
    }
    la_process_free(&r); return error;
  }
  json_object *o = json_object_new_object();
  if (lie_utf8_valid(r.output, r.bytes, false)) {
    json_object_object_add(o, "output", json_object_new_string_len(r.output, (int)r.bytes));
    json_object_object_add(o, "encoding", json_object_new_string("utf8"));
  } else {
    size_t encoded_size = 4 * ((r.bytes + 2)/3);
    unsigned char *encoded = malloc(encoded_size + 1);
    if (!encoded) { json_object_put(o); la_process_free(&r); la_fail(e, "Cannot encode binary command output"); return NULL; }
    EVP_EncodeBlock(encoded, (const unsigned char *)r.output, (int)r.bytes);
    json_object_object_add(o, "output_base64", json_object_new_string((const char *)encoded));
    json_object_object_add(o, "encoding", json_object_new_string("base64")); free(encoded);
  }
  json_object_object_add(o, "exit_code", json_object_new_int(r.exit_code));
  json_object_object_add(o, "truncated", json_object_new_boolean(r.truncated));
  json_object_object_add(o, "timed_out", json_object_new_boolean(r.timed_out));
  json_object_object_add(o, "cancelled", json_object_new_boolean(r.cancelled));
  la_process_free(&r); return o;
}

static json_object *list_files(const la_tool_context *ctx, json_object *args, la_error *e) {
  char name[LA_PATH_LIMIT];
  int parent = parent_fd(ctx->workspace, la_string(args, "path"), name, e);
  if (parent < 0) return NULL;
  int fd = openat(parent, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); close(parent);
  if (fd < 0) { la_fail(e, "Cannot list workspace directory: %s", strerror(errno)); return NULL; }
  DIR *dir = fdopendir(fd);
  if (!dir) { close(fd); la_fail(e, "Cannot create directory iterator"); return NULL; }
  json_object *o = json_object_new_object(), *a = json_object_new_array();
  bool truncated = false;
  struct dirent *entry;
  while ((entry = readdir(dir))) {
    if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
    if (json_object_array_length(a) == 256) { truncated = true; break; }
    json_object_array_add(a, json_object_new_string(entry->d_name));
  }
  closedir(dir);
  json_object_object_add(o, "entries", a); json_object_object_add(o, "truncated", json_object_new_boolean(truncated));
  return o;
}

json_object *la_tool_execute(const la_tool_context *ctx, const char *name, json_object *args, la_error *e) {
  bool effect;
  if (la_tool_validate(name, args, &effect, e)) return NULL;
  if (!strcmp(name, "read_file")) return read_file(ctx, args, e);
  if (!strcmp(name, "read_artifact")) {
    if (!ctx->store) { la_fail(e, "Artifact access requires the current session journal"); return NULL; }
    return la_artifact_read(ctx->store, la_string(args, "sha256"), json_object_get_uint64(value(args, "offset")),
      (unsigned)json_object_get_int(value(args, "limit")), ctx->tick, ctx->tick_context, e);
  }
  if (!strcmp(name, "list_files")) return list_files(ctx, args, e);
  if (!strcmp(name, "apply_patch")) return patch(ctx, args, e);
  if (!strcmp(name, "run_command")) {
    json_object *a = value(args, "argv");
    const char *argv[129] = {0};
    for (size_t i = 0; i < json_object_array_length(a); ++i) argv[i] = json_object_get_string(json_object_array_get_idx(a, i));
    return process_result(ctx, argv, (unsigned)json_object_get_int(value(args, "timeout_ms")), e);
  }
  if (!strcmp(name, "search_files")) {
    const char *argv[] = {"rg", "--no-config", "--json", "--hidden", "--max-count", "100", "--glob", "!.git", "--fixed-strings", "--", la_string(args, "pattern"), ".", NULL};
    return process_result(ctx, argv, 30000, e);
  }
  if (!strcmp(name, "git_status")) {
    const char *argv[] = {"git", "--no-optional-locks", "-c", "core.fsmonitor=false", "--no-pager", "status", "--porcelain=v1", NULL};
    return process_result(ctx, argv, 30000, e);
  }
  if (!strcmp(name, "git_diff")) {
    const char *argv[] = {"git", "--no-optional-locks", "-c", "core.fsmonitor=false", "--no-pager", "diff", "--no-ext-diff", "--no-textconv", NULL};
    return process_result(ctx, argv, 30000, e);
  }
  la_fail(e, "Tool implementation is unavailable"); return NULL;
}
