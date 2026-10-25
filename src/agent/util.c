/* SPDX-License-Identifier: MIT */
#include "agent.h"
#include "lie/json_parse.h"
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

void la_fail(la_error *e, const char *fmt, ...) {
  if (!e) return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(e->text, sizeof(e->text), fmt, ap);
  va_end(ap);
}

int64_t la_now_ms(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_REALTIME, &ts)) return 0;
  return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

int64_t la_monotonic_ms(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts)) return 0;
  return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

int la_id(char out[LA_ID_BYTES], la_error *e) {
  unsigned char bytes[16];
  size_t used = 0;
  while (used < sizeof(bytes)) {
    ssize_t n = getrandom(bytes + used, sizeof(bytes) - used, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) { la_fail(e, "Cannot obtain session entropy: %s", strerror(errno)); return -1; }
    used += (size_t)n;
  }
  static const char hex[] = "0123456789abcdef";
  for (size_t i = 0; i < sizeof(bytes); ++i) {
    out[2*i] = hex[bytes[i] >> 4];
    out[2*i+1] = hex[bytes[i] & 15];
  }
  out[32] = 0;
  return 0;
}

bool la_valid_id(const char *s) {
  if (!s || strlen(s) != 32) return false;
  for (size_t i = 0; i < 32; ++i)
    if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f'))) return false;
  return true;
}

int la_join(char out[LA_PATH_LIMIT], const char *a, const char *b, la_error *e) {
  int n = snprintf(out, LA_PATH_LIMIT, "%s/%s", a, b);
  if (n < 0 || n >= LA_PATH_LIMIT) { la_fail(e, "Path exceeds the supported length"); return -1; }
  return 0;
}

/* Ancestors may be ordinary user directories, but never symbolic links.
 * The final directory is owned by this uid and inaccessible to other users. */
int la_private_dir(const char *path, la_error *e) {
  char copy[LA_PATH_LIMIT];
  if (!path || path[0] != '/' || strlen(path) >= sizeof(copy)) {
    la_fail(e, "State directory must be an absolute bounded path"); return -1;
  }
  strcpy(copy, path);
  int parent = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (parent < 0) { la_fail(e, "Cannot open filesystem root: %s", strerror(errno)); return -1; }
  char *save = NULL, *part = strtok_r(copy, "/", &save);
  int result = -1;
  while (part) {
    if (!strcmp(part, ".") || !strcmp(part, "..")) {
      la_fail(e, "State directory cannot contain dot components"); goto done;
    }
    int created = mkdirat(parent, part, 0700);
    if (created && errno != EEXIST) { la_fail(e, "Cannot create state directory: %s", strerror(errno)); goto done; }
    if (!created && fsync(parent)) { la_fail(e, "Cannot persist state directory: %s", strerror(errno)); goto done; }
    int child = openat(parent, part, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (child < 0) { la_fail(e, "Cannot open state directory: %s", strerror(errno)); goto done; }
    close(parent);
    parent = child;
    part = strtok_r(NULL, "/", &save);
  }
  struct stat st;
  if (fstat(parent, &st) || st.st_uid != getuid() || (st.st_mode & 077)) {
    la_fail(e, "State directory must be owned by this user with mode 0700"); goto done;
  }
  result = 0;
done:
  close(parent);
  return result;
}

int la_private_file(const char *path, la_error *e) {
  int fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) { la_fail(e, "Cannot open private state file: %s", strerror(errno)); return -1; }
  struct stat st;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
      (st.st_mode & 077) || st.st_nlink != 1) {
    la_fail(e, "State file must be a private, owned regular file"); close(fd); return -1;
  }
  return fd;
}

int la_state_root(const char *override, char out[LA_PATH_LIMIT], la_error *e) {
  if (override) {
    if (strlen(override) >= LA_PATH_LIMIT) { la_fail(e, "State directory is too long"); return -1; }
    strcpy(out, override);
  } else {
    const char *xdg = getenv("XDG_STATE_HOME"), *home_dir = getenv("HOME");
    if (xdg && xdg[0] == '/') {
      if (la_join(out, xdg, "synapse/lie-agent", e)) return -1;
    } else if (home_dir && home_dir[0] == '/') {
      if (la_join(out, home_dir, ".local/state/synapse/lie-agent", e)) return -1;
    } else { la_fail(e, "Set an absolute --state-dir or HOME"); return -1; }
  }
  if (la_private_dir(out, e)) return -1;
  char canonical[LA_PATH_LIMIT];
  if (!realpath(out, canonical)) { la_fail(e, "Cannot canonicalize state directory"); return -1; }
  strcpy(out, canonical); return 0;
}

static bool validate_event(void *context, const lie_json_event *event) {
  (void)context;
  /* Keys and strings must survive the C/JSON boundary without truncation. */
  return (event->kind != LIE_JSON_KEY && event->kind != LIE_JSON_STRING) ||
    !memchr(event->text, 0, event->text_bytes);
}

json_object *la_json(const char *text, size_t size, la_error *e) {
  if (!text || !size || size > LA_MESSAGE_LIMIT || memchr(text, 0, size)) {
    la_fail(e, "Invalid or oversized JSON document"); return NULL;
  }
  lie_json_parse_description limits;
  lie_json_parse_description_init(&limits);
  limits.max_input_bytes = LA_MESSAGE_LIMIT;
  limits.max_owned_bytes = 16u * 1024u * 1024u;
  limits.max_work = 64u * 1024u * 1024u;
  limits.max_depth = 64;
  lie_json_sink sink = {NULL, validate_event};
  if (lie_json_parse_events(text, size, &limits, &sink, NULL, NULL) != LIE_JSON_PARSE_OK) {
    la_fail(e, "Invalid JSON syntax, duplicate key or resource limit"); return NULL;
  }
  json_tokener *t = json_tokener_new_ex(64);
  if (!t) { la_fail(e, "Cannot allocate JSON parser"); return NULL; }
  json_tokener_set_flags(t, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
  char *terminated = strndup(text, size);
  if (!terminated) { json_tokener_free(t); la_fail(e, "Cannot allocate JSON document"); return NULL; }
  json_object *o = json_tokener_parse_ex(t, terminated, (int)size + 1);
  enum json_tokener_error error = json_tokener_get_error(t);
  size_t end = json_tokener_get_parse_end(t);
  bool valid = error == json_tokener_success;
  while (end < size && (text[end] == ' ' || text[end] == '\t' || text[end] == '\r' || text[end] == '\n')) ++end;
  if (!valid || (end != size && end != size + 1)) {
    json_object_put(o); o = NULL; la_fail(e, "Malformed JSON document");
  }
  json_tokener_free(t);
  free(terminated);
  return o;
}

const char *la_string(json_object *o, const char *key) {
  json_object *v = NULL;
  if (!o || !json_object_object_get_ex(o, key, &v) || !json_object_is_type(v, json_type_string)) return NULL;
  const char *s = json_object_get_string(v);
  return strlen(s) == (size_t)json_object_get_string_len(v) ? s : NULL;
}
