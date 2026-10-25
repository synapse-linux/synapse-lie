/* SPDX-License-Identifier: MIT */
#include "observer.h"
#include "control.h"
#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <openssl/crypto.h>
#include <openssl/rand.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  int fd;
  char input[LA_OBSERVER_HEADER_BYTES + 1];
  size_t used;
  char *output;
  size_t bytes, sent;
  uint64_t cursor;
  int64_t deadline, progress;
  bool stream, close_after;
} observer_client;
struct la_observer {
  int fd;
  unsigned port;
  char token[65], epoch[LA_ID_BYTES], session[LA_ID_BYTES], header_path[LA_PATH_LIMIT];
  dev_t device; ino_t inode;
  la_observation *source;
  observer_client clients[LA_OBSERVER_CLIENTS];
  uint64_t accepted, unauthorized, malformed, slow, full, resync;
  bool failed;
};
int la_observer_options(json_object *config, bool *enabled, unsigned *port, la_error *e) {
  json_object *flag = NULL, *number = NULL;
  bool has_flag = json_object_object_get_ex(config, "observer_enabled", &flag);
  bool has_port = json_object_object_get_ex(config, "observer_port", &number);
  *enabled = false; *port = 0;
  if (!has_flag && !has_port) return 0;
  if (!has_flag || !has_port || !json_object_is_type(flag, json_type_boolean) ||
      !json_object_is_type(number, json_type_int) || json_object_get_int64(number) < 0 ||
      json_object_get_int64(number) > 65535 ||
      (!json_object_get_boolean(flag) && json_object_get_int64(number))) {
    la_fail(e, "Invalid saved observer options"); return -1;
  }
  *enabled = json_object_get_boolean(flag); *port = (unsigned)json_object_get_int64(number); return 0;
}
static void close_client(observer_client *c) {
  if (c->fd >= 0) close(c->fd);
  free(c->output);
  OPENSSL_cleanse(c, sizeof(*c)); c->fd = -1;
}
static bool queue(observer_client *c, const char *text, size_t bytes) {
  if (c->output || bytes > LA_OBSERVATION_FRAME_BYTES) return false;
  c->output = malloc(bytes + 1);
  if (!c->output) return false;
  memcpy(c->output, text, bytes); c->output[bytes] = 0;
  c->bytes = bytes; c->sent = 0; return true;
}
static void response(observer_client *c, int status, json_object *value) {
  const char *json = json_object_to_json_string_ext(value, JSON_C_TO_STRING_PLAIN);
  const char *reason = status == 200 ? "OK" : status == 401 ? "Unauthorized" :
    status == 403 ? "Forbidden" : status == 404 ? "Not Found" : status == 405 ? "Method Not Allowed" :
    status == 409 ? "Conflict" : status == 431 ? "Request Header Fields Too Large" :
    status == 503 ? "Service Unavailable" : "Bad Request";
  size_t size = strlen(json);
  char *wire = size + 512 <= LA_OBSERVATION_FRAME_BYTES ? malloc(size + 512) : NULL;
  if (!wire) { close_client(c); return; }
  int n = snprintf(wire, size + 512,
      "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nCache-Control: no-store\r\n"
      "X-Content-Type-Options: nosniff\r\nConnection: close\r\nContent-Length: %zu\r\n%s\r\n%s",
      status, reason, size, status == 401 ? "WWW-Authenticate: Bearer realm=\"lie-agent-observer\"\r\n" : "", json);
  if (n < 0 || (size_t)n >= size + 512 || !queue(c, wire, (size_t)n)) close_client(c);
  else c->close_after = true;
  free(wire);
}
static void error_response(observer_client *c, int status, const char *error, const char *reason) {
  json_object *v = json_object_new_object();
  json_object_object_add(v, "schema", json_object_new_int(1));
  json_object_object_add(v, "error", json_object_new_string(error));
  if (reason) {
    json_object_object_add(v, "reason", json_object_new_string(reason));
    json_object_object_add(v, "snapshot", json_object_new_string("/v1/session/snapshot"));
  }
  response(c, status, v); json_object_put(v);
}
static bool unsigned_number(const char *s, uint64_t maximum, uint64_t *out) {
  size_t n = s ? strlen(s) : 0;
  if (!n || n > 16 || strspn(s, "0123456789") != n || (n > 1 && *s == '0')) return false;
  errno = 0; unsigned long long value = strtoull(s, NULL, 10);
  if (errno || value > maximum) return false;
  *out = value; return true;
}
static bool event_path(char *path, uint64_t *sequence, unsigned *offset, unsigned *limit) {
  static const char prefix[] = "/v1/session/event/";
  if (strncmp(path, prefix, sizeof(prefix) - 1)) return false;
  char *query = strchr(path, '?');
  if (query) *query++ = 0;
  if (!unsigned_number(path + sizeof(prefix) - 1, UINT64_C(9007199254740991), sequence) || !*sequence) return false;
  *offset = 0; *limit = 4096; bool got_offset = false, got_limit = false;
  while (query) {
    char *next = strchr(query, '&'); if (next) *next++ = 0;
    char *equal = strchr(query, '='); if (!equal) return false; *equal++ = 0;
    uint64_t value;
    if (!strcmp(query, "offset") && !got_offset && unsigned_number(equal, LA_MESSAGE_LIMIT, &value)) {
      *offset = (unsigned)value; got_offset = true;
    } else if (!strcmp(query, "limit") && !got_limit && unsigned_number(equal, 4096, &value) && value) {
      *limit = (unsigned)value; got_limit = true;
    } else return false;
    query = next;
  }
  return true;
}
static bool begin_stream(la_observer *o, observer_client *c, const char *cursor) {
  const char *failure = NULL;
  json_object *snapshot = NULL;
  if (cursor && *cursor) failure = la_observation_cursor(o->source, cursor, &c->cursor);
  else {
    la_error e = {{0}}; snapshot = la_observation_snapshot(o->source, &e);
    if (!snapshot) { error_response(c, 503, "snapshot_unavailable", NULL); return false; }
    json_object *seq = NULL; json_object_object_get_ex(snapshot, "sequence", &seq);
    c->cursor = json_object_get_uint64(seq);
  }
  if (failure) {
    error_response(c, !strcmp(failure, "invalid_cursor") ? 400 : 409, "resync_required", failure);
    return false;
  }
  static const char headers[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
    "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n";
  char *wire = malloc(LA_OBSERVATION_FRAME_BYTES);
  if (!wire) { json_object_put(snapshot); close_client(c); return false; }
  int n = snapshot ? snprintf(wire, LA_OBSERVATION_FRAME_BYTES, "%sid: %s:%llu\nevent: agent.snapshot\ndata: %s\n\n",
      headers, o->epoch, (unsigned long long)c->cursor,
      json_object_to_json_string_ext(snapshot, JSON_C_TO_STRING_PLAIN)) :
      snprintf(wire, LA_OBSERVATION_FRAME_BYTES, "%s", headers);
  if (n < 0 || n >= (int)LA_OBSERVATION_FRAME_BYTES || !queue(c, wire, (size_t)n)) close_client(c);
  else c->stream = true;
  free(wire); json_object_put(snapshot); return c->fd >= 0;
}
static void request(la_observer *o, observer_client *c) {
  char *end = strstr(c->input, "\r\n\r\n");
  if (!end || (size_t)(end - c->input) + 4 != c->used) goto malformed;
  char *line_end = strstr(c->input, "\r\n");
  if (!line_end) goto malformed;
  *line_end = 0;
  char method[16], path[256], version[16], extra;
  if (sscanf(c->input, "%15s %255s %15s%c", method, path, version, &extra) != 3 ||
      strcmp(version, "HTTP/1.1")) goto malformed;
  char *host = NULL, *auth = NULL, *cursor = NULL; bool content_length = false;
  char *line = line_end + 2;
  while (line < end) {
    line_end = strstr(line, "\r\n"); if (!line_end) goto malformed;
    *line_end = 0;
    char *colon = strchr(line, ':'); if (!colon || colon == line) goto malformed; *colon = 0;
    if (strspn(line, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-") != strlen(line)) goto malformed;
    char *value = colon + 1; while (*value == ' ' || *value == '\t') ++value;
    char *last = value + strlen(value); while (last > value && (last[-1] == ' ' || last[-1] == '\t')) *--last = 0;
    for (const unsigned char *p = (unsigned char *)value; *p; ++p) if (*p < 32 || *p >= 127) goto malformed;
    if (!strcasecmp(line, "Host")) { if (host) goto malformed; host = value; }
    else if (!strcasecmp(line, "Authorization")) { if (auth) goto malformed; auth = value; }
    else if (!strcasecmp(line, "Last-Event-ID")) { if (cursor) goto malformed; cursor = value; }
    else if (!strcasecmp(line, "Content-Length")) {
      if (content_length || strcmp(value, "0")) goto malformed;
      content_length = true;
    } else if (!strcasecmp(line, "Transfer-Encoding")) goto malformed;
    line = line_end + 2;
  }
  if (!auth || strlen(auth) != 71 || strncmp(auth, "Bearer ", 7) ||
      CRYPTO_memcmp(auth + 7, o->token, 64)) {
    ++o->unauthorized; error_response(c, 401, "unauthorized", NULL); goto done;
  }
  char expected_host[64]; snprintf(expected_host, sizeof(expected_host), "127.0.0.1:%u", o->port);
  char local_host[64]; snprintf(local_host, sizeof(local_host), "localhost:%u", o->port);
  if (!host || (strcmp(host, expected_host) && strcmp(host, local_host))) {
    error_response(c, 403, "invalid_host", NULL); goto done;
  }
  if (strcmp(method, "GET")) { error_response(c, 405, "method_not_allowed", NULL); goto done; }
  if (o->failed) { error_response(c, 503, "observer_unavailable", NULL); goto done; }
  if (!strcmp(path, "/v1/session/events")) {
    (void)begin_stream(o, c, cursor); goto done;
  }
  json_object *value = NULL; la_error e = {{0}};
  if (!strcmp(path, "/v1/session/snapshot")) value = la_observation_snapshot(o->source, &e);
  else if (!strncmp(path, "/v1/session/event/", 18)) {
    uint64_t seq; unsigned offset, limit;
    if (!event_path(path, &seq, &offset, &limit)) {
      error_response(c, 400, "invalid_event_range", NULL); goto done;
    }
    value = la_observation_event_range(o->source, seq, offset, limit, &e);
    if (!value) {
      error_response(c, !strcmp(e.text, "event_not_found") ? 404 :
                        !strcmp(e.text, "invalid_event_range") ? 400 : 503, e.text, NULL);
      goto done;
    }
  } else { error_response(c, 404, "not_found", NULL); goto done; }
  if (value) { response(c, 200, value); json_object_put(value); }
  else error_response(c, 503, "snapshot_unavailable", NULL);
  goto done;
malformed:
  ++o->malformed; error_response(c, 400, "invalid_request", NULL);
done:
  OPENSSL_cleanse(c->input, sizeof(c->input)); c->used = 0;
}
static void remove_owned_file(la_observer *o) {
  struct stat st;
  if (o->inode && !lstat(o->header_path, &st) && st.st_dev == o->device && st.st_ino == o->inode)
    unlink(o->header_path);
}
static bool header_file(la_observer *o, const char *root, la_error *e) {
  char control[108];
  if (la_control_path(root, o->session, control, e)) return false;
  char *suffix = strrchr(control, '.'); if (!suffix) return false; *suffix = 0;
  /* The caller holds this session's exclusive writer lease. */
  char directory[108]; strcpy(directory, control);
  char *base = strrchr(directory, '/'); if (!base) return false; *base++ = 0;
  DIR *entries = opendir(directory);
  if (entries) {
    struct dirent *entry; unsigned inspected = 0; size_t prefix = strlen(base);
    while (inspected++ < 4096 && (entry = readdir(entries))) {
      const char *name = entry->d_name;
      static const char ending[] = ".observer.headers";
      size_t length = strlen(name);
      if (length != prefix + 1 + 32 + sizeof(ending) - 1 || strncmp(name, base, prefix) ||
          name[prefix] != '-' || strcmp(name + prefix + 1 + 32, ending)) continue;
      char old_epoch[33]; memcpy(old_epoch, name + prefix + 1, 32); old_epoch[32] = 0;
      if (!la_valid_id(old_epoch) || !strcmp(old_epoch, o->epoch)) continue;
      struct stat old;
      if (!fstatat(dirfd(entries), name, &old, AT_SYMLINK_NOFOLLOW) && S_ISREG(old.st_mode) &&
          old.st_uid == getuid() && !(old.st_mode & 077) && old.st_nlink == 1)
        (void)unlinkat(dirfd(entries), name, 0);
    }
    closedir(entries);
  }
  int n = snprintf(o->header_path, sizeof(o->header_path), "%s-%s.observer.headers", control, o->epoch);
  if (n < 0 || n >= (int)sizeof(o->header_path)) return false;
  int fd = open(o->header_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) { la_fail(e, "Cannot create private observer authorization file"); return false; }
  struct stat st; bool ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
      !(st.st_mode & 077) && st.st_nlink == 1;
  if (ok) { o->device = st.st_dev; o->inode = st.st_ino; }
  char line[89]; n = snprintf(line, sizeof(line), "Authorization: Bearer %s\n", o->token);
  ssize_t written = ok ? write(fd, line, (size_t)n) : -1;
  ok = ok && written == n && !fsync(fd);
  OPENSSL_cleanse(line, sizeof(line)); close(fd);
  if (!ok) { la_fail(e, "Cannot persist private observer authorization"); remove_owned_file(o); }
  return ok;
}
la_observer *la_observer_open(la_store *store, const char *epoch, unsigned port, la_error *e) {
  if (!store || store->lock_fd < 0 || !la_valid_id(epoch) || port > 65535) {
    la_fail(e, "Invalid observer options or missing writer lease"); return NULL;
  }
  la_observer *o = calloc(1, sizeof(*o));
  if (!o) { la_fail(e, "Cannot allocate local observer"); return NULL; }
  o->fd = -1; strcpy(o->session, store->id); strcpy(o->epoch, epoch);
  for (unsigned i = 0; i < LA_OBSERVER_CLIENTS; ++i) o->clients[i].fd = -1;
  unsigned char random[32];
  if (RAND_bytes(random, sizeof(random)) != 1) { la_fail(e, "Cannot generate observer authorization"); goto fail; }
  for (unsigned i = 0; i < sizeof(random); ++i) snprintf(o->token + 2 * i, 3, "%02x", random[i]);
  OPENSSL_cleanse(random, sizeof(random));
  o->source = la_observation_open(store, epoch, e);
  if (!o->source) goto fail;
  o->fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  struct sockaddr_in local = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port),
                              .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  socklen_t bytes = sizeof(local);
  if (o->fd < 0 || bind(o->fd, (struct sockaddr *)&local, sizeof(local)) ||
      listen(o->fd, LA_OBSERVER_CLIENTS) || getsockname(o->fd, (struct sockaddr *)&local, &bytes)) {
    la_fail(e, "Cannot bind local observer listener"); goto fail;
  }
  o->port = ntohs(local.sin_port);
  if (!header_file(o, store->root, e)) goto fail;
  return o;
fail:
  la_observer_close(&o); return NULL;
}
void la_observer_close(la_observer **out) {
  if (!out || !*out) return;
  la_observer *o = *out; *out = NULL;
  for (unsigned i = 0; i < LA_OBSERVER_CLIENTS; ++i) close_client(&o->clients[i]);
  if (o->fd >= 0) close(o->fd);
  remove_owned_file(o); la_observation_close(&o->source);
  OPENSSL_cleanse(o, sizeof(*o)); free(o);
}
void la_observer_poll(la_observer *o) {
  if (!o) return;
  la_error ignored = {{0}};
  if (!o->failed && la_observation_poll(o->source, &ignored)) o->failed = true;
  int64_t now = la_monotonic_ms();
  for (unsigned i = 0; i < LA_OBSERVER_CLIENTS; ++i) {
    int fd = accept4(o->fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (fd < 0) break;
    unsigned slot = 0; while (slot < LA_OBSERVER_CLIENTS && o->clients[slot].fd >= 0) ++slot;
    if (slot == LA_OBSERVER_CLIENTS) { close(fd); ++o->full; continue; }
    int send_buffer = 16384; (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &send_buffer, sizeof(send_buffer));
    o->clients[slot].fd = fd; o->clients[slot].deadline = now + LA_OBSERVER_STALL_MS;
    o->clients[slot].progress = now; ++o->accepted;
  }
  for (unsigned i = 0; i < LA_OBSERVER_CLIENTS; ++i) {
    observer_client *c = &o->clients[i];
    if (c->fd < 0) continue;
    if (c->stream) {
      char byte; ssize_t n = recv(c->fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
      if (n >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
        close_client(c); continue;
      }
    }
    if ((!c->stream && !c->output && now >= c->deadline) ||
        (c->output && now - c->progress >= LA_OBSERVER_STALL_MS)) {
      ++o->slow; close_client(c); continue;
    }
    if (!c->stream && !c->output) {
      ssize_t n = recv(c->fd, c->input + c->used, LA_OBSERVER_HEADER_BYTES - c->used, 0);
      if (n == 0) { close_client(c); continue; }
      if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) { close_client(c); continue; }
      if (n > 0) {
        c->used += (size_t)n; c->input[c->used] = 0;
        if (memchr(c->input, 0, c->used)) error_response(c, 400, "invalid_request", NULL);
        else if (strstr(c->input, "\r\n\r\n")) request(o, c);
        else if (c->used == LA_OBSERVER_HEADER_BYTES) error_response(c, 431, "headers_too_large", NULL);
      }
    }
    size_t budget = LA_OBSERVATION_FRAME_BYTES;
    for (unsigned pass = 0; pass < LA_OBSERVATION_BATCH && c->fd >= 0 && budget; ++pass) {
      if (!c->output && c->stream) {
        if (o->failed) { close_client(c); break; }
        if (la_observation_expired(o->source, c->cursor)) {
          ++o->resync;
          static const char resync[] = "event: agent.resync\ndata: {\"schema\":1,\"error\":\"resync_required\",\"reason\":\"cursor_expired\",\"snapshot\":\"/v1/session/snapshot\"}\n\n";
          if (!queue(c, resync, sizeof(resync) - 1)) { close_client(c); break; }
          c->close_after = true;
        } else {
          size_t bytes; uint64_t seq;
          const char *wire = la_observation_next(o->source, c->cursor, &bytes, &seq);
          if (wire) {
            if (!queue(c, wire, bytes)) { close_client(c); break; }
            c->cursor = seq;
          } else if (now - c->progress >= LA_OBSERVER_HEARTBEAT_MS) {
            static const char heartbeat[] = ": heartbeat\n\n";
            if (!queue(c, heartbeat, sizeof(heartbeat) - 1)) { close_client(c); break; }
          } else break;
        }
      }
      if (!c->output) break;
      size_t bytes = c->bytes - c->sent; if (bytes > budget) bytes = budget;
      ssize_t n = send(c->fd, c->output + c->sent, bytes, MSG_NOSIGNAL);
      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) break;
      if (n <= 0) { close_client(c); break; }
      c->sent += (size_t)n; budget -= (size_t)n; c->progress = now;
      if (c->sent != c->bytes) continue;
      free(c->output); c->output = NULL; c->bytes = c->sent = 0;
      if (c->close_after) { close_client(c); break; }
    }
  }
}
json_object *la_observer_info(const la_observer *o) {
  if (!o) return NULL;
  json_object *v = json_object_new_object();
  char url[128];
  json_object_object_add(v, "schema", json_object_new_int(1));
  json_object_object_add(v, "session", json_object_new_string(o->session));
  json_object_object_add(v, "epoch", json_object_new_string(o->epoch));
  snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1/session/events", o->port);
  json_object_object_add(v, "events_url", json_object_new_string(url));
  snprintf(url, sizeof(url), "http://127.0.0.1:%u/v1/session/snapshot", o->port);
  json_object_object_add(v, "snapshot_url", json_object_new_string(url));
  json_object_object_add(v, "headers_file", json_object_new_string(o->header_path));
  json_object_object_add(v, "source_available", json_object_new_boolean(!o->failed));
  unsigned clients = 0; size_t pending = 0;
  for (unsigned i = 0; i < LA_OBSERVER_CLIENTS; ++i) {
    if (o->clients[i].fd >= 0) ++clients;
    pending += o->clients[i].bytes - o->clients[i].sent;
  }
  json_object_object_add(v, "clients", json_object_new_int((int)clients));
  json_object_object_add(v, "client_limit", json_object_new_int(LA_OBSERVER_CLIENTS));
  json_object_object_add(v, "pending_bytes", json_object_new_uint64(pending));
  json_object_object_add(v, "slow_disconnects", json_object_new_uint64(o->slow));
  json_object_object_add(v, "resync_disconnects", json_object_new_uint64(o->resync));
  json_object_object_add(v, "unauthorized", json_object_new_uint64(o->unauthorized));
  json_object_object_add(v, "full_disconnects", json_object_new_uint64(o->full));
  json_object_object_add(v, "replay", la_observation_stats(o->source));
  return v;
}
