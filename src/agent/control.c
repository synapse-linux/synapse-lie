/* SPDX-License-Identifier: MIT */
#include "control.h"
#include <errno.h>
#include <fcntl.h>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#define CLIENTS 8
#define REQUEST_LIMIT 65536u
#define RESPONSE_LIMIT LA_CONTROL_RESPONSE_LIMIT
typedef struct {
  int fd;
  int64_t deadline;
  char input[REQUEST_LIMIT+1], output[RESPONSE_LIMIT+1];
  size_t used, bytes, sent;
} client;
struct la_control {
  int fd;
  char path[108];
  ino_t inode;
  dev_t device;
  la_control_handler handle;
  void *context;
  client clients[CLIENTS];
};

int la_control_path(const char *root, const char *id, char out[108], la_error *e) {
  if (!root || !la_valid_id(id)) { la_fail(e, "Invalid control endpoint identity"); return -1; }
  unsigned char digest[EVP_MAX_MD_SIZE]; unsigned int n = 0;
  if (!EVP_Digest(root, strlen(root), digest, &n, EVP_sha256(), NULL) || n != 32) {
    la_fail(e, "Cannot identify control namespace"); return -1;
  }
  char tag[17], base[64];
  for (size_t i = 0; i < 8; ++i) snprintf(tag+2*i, 3, "%02x", digest[i]);
  snprintf(base, sizeof(base), "/tmp/lie-agent-%lu", (unsigned long)getuid());
  if (la_private_dir(base, e)) return -1;
  int length = snprintf(out, 108, "%s/%s-%s.sock", base, tag, id);
  if (length < 0 || length >= 108) { la_fail(e, "Control socket path exceeds its limit"); return -1; }
  return 0;
}

static bool same_user(int fd) {
  struct ucred peer; socklen_t bytes = sizeof(peer);
  return !getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &bytes) && peer.uid == getuid();
}

static void close_client(client *c) {
  if (c->fd >= 0) close(c->fd);
  OPENSSL_cleanse(c, sizeof(*c)); c->fd = -1;
}
static void request_free(json_object *o) {
  const char *op = la_string(o, "op");
  if (op && !strcmp(op, "credentials")) {
    json_object *key = NULL, *mcp = NULL;
    json_object_object_get_ex(o, "api_key", &key);
    if (json_object_is_type(key, json_type_string)) OPENSSL_cleanse((char *)json_object_get_string(key), (size_t)json_object_get_string_len(key));
    json_object_object_get_ex(o, "mcp_credentials", &mcp);
    if (json_object_is_type(mcp, json_type_object)) {
      json_object_object_foreach(mcp, name, value) {
        (void)name;
        if (json_object_is_type(value, json_type_string)) OPENSSL_cleanse((char *)json_object_get_string(value), (size_t)json_object_get_string_len(value));
      }
    }
  }
  json_object_put(o);
}

la_control *la_control_open(const char *root, const char *id, la_control_handler handler,
                             void *context, la_error *e) {
  la_control *s = calloc(1, sizeof(*s));
  if (!s) { la_fail(e, "Cannot allocate control server"); return NULL; }
  s->fd = -1;
  for (size_t i = 0; i < CLIENTS; ++i) s->clients[i].fd = -1;
  if (!handler) { la_fail(e, "A control handler is required"); goto fail; }
  if (la_control_path(root, id, s->path, e)) goto fail;
  s->fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (s->fd < 0) { la_fail(e, "Cannot create control socket: %s", strerror(errno)); goto fail; }
  struct sockaddr_un address = {.sun_family = AF_UNIX}; strcpy(address.sun_path, s->path);
  struct stat old;
  if (!lstat(s->path, &old)) {
    if (!S_ISSOCK(old.st_mode) || old.st_uid != getuid()) { la_fail(e, "Control path is occupied by an unrelated file"); goto fail; }
    int probe = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (probe < 0) { la_fail(e, "Cannot inspect old control endpoint"); goto fail; }
    int rc = connect(probe, (struct sockaddr *)&address, sizeof(address));
    int error = errno; close(probe);
    if (!rc || (error != ECONNREFUSED && error != ENOENT)) { la_fail(e, "A control endpoint already exists"); goto fail; }
    if (unlink(s->path)) { la_fail(e, "Cannot retire stale control socket"); goto fail; }
  }
  if (bind(s->fd, (struct sockaddr *)&address, sizeof(address))) { la_fail(e, "Cannot bind control endpoint: %s", strerror(errno)); goto fail; }
  if (lstat(s->path, &old)) { la_fail(e, "Cannot inspect owned control socket"); goto fail; }
  s->inode = old.st_ino; s->device = old.st_dev;
  if (chmod(s->path, 0600) || listen(s->fd, CLIENTS)) { la_fail(e, "Cannot listen on control endpoint"); goto fail; }
  s->handle = handler; s->context = context;
  return s;
fail:
  la_control_close(s); return NULL;
}

void la_control_close(la_control *s) {
  if (!s) return;
  for (size_t i = 0; i < CLIENTS; ++i) close_client(&s->clients[i]);
  if (s->fd >= 0) close(s->fd);
  struct stat st;
  if (s->inode && !lstat(s->path, &st) && st.st_ino == s->inode && st.st_dev == s->device) unlink(s->path);
  OPENSSL_cleanse(s, sizeof(*s)); free(s);
}

void la_control_poll(la_control *s) {
  if (!s) return;
  int64_t now = la_monotonic_ms();
  for (unsigned accepted = 0; accepted < CLIENTS; ++accepted) {
    int fd = accept4(s->fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (fd < 0) break;
    size_t slot = 0;
    while (slot < CLIENTS && s->clients[slot].fd >= 0) ++slot;
    if (slot == CLIENTS || !same_user(fd)) { close(fd); continue; }
    s->clients[slot].fd = fd; s->clients[slot].deadline = now + 5000;
  }
  for (size_t i = 0; i < CLIENTS; ++i) {
    client *c = &s->clients[i];
    if (c->fd < 0) continue;
    if (now >= c->deadline) { close_client(c); continue; }
    if (!c->bytes) {
      ssize_t n = recv(c->fd, c->input+c->used, REQUEST_LIMIT-c->used, MSG_DONTWAIT);
      if (!n || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) { close_client(c); continue; }
      if (n > 0) c->used += (size_t)n;
      char *end = memchr(c->input, '\n', c->used);
      if (!end) { if (c->used == REQUEST_LIMIT) close_client(c); continue; }
      la_error ignored = {{0}};
      size_t length = (size_t)(end-c->input);
      json_object *request = la_json(c->input, length, &ignored), *response = NULL;
      if (request && json_object_is_type(request, json_type_object) && length+1 == c->used)
        response = s->handle(s->context, request);
      if (!response) {
        response = json_object_new_object();
        json_object_object_add(response, "error", json_object_new_string("invalid_request"));
      }
      const char *text = json_object_to_json_string_ext(response, JSON_C_TO_STRING_PLAIN);
      size_t bytes = strlen(text);
      if (bytes >= RESPONSE_LIMIT) { json_object_put(response); request_free(request); close_client(c); continue; }
      memcpy(c->output, text, bytes); c->output[bytes] = '\n'; c->bytes = bytes + 1;
      json_object_put(response); request_free(request);
      OPENSSL_cleanse(c->input, sizeof(c->input));
    }
    ssize_t n = send(c->fd, c->output+c->sent, c->bytes-c->sent, MSG_DONTWAIT | MSG_NOSIGNAL);
    if (n > 0) c->sent += (size_t)n;
    else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) { close_client(c); continue; }
    if (c->sent == c->bytes) close_client(c);
  }
}

static int wait_fd(int fd, short events, int64_t deadline) {
  for (;;) {
    int64_t left = deadline - la_monotonic_ms();
    if (left <= 0) return -1;
    struct pollfd p = {fd, events, 0};
    int rc = poll(&p, 1, (int)left);
    if (rc < 0 && errno == EINTR) continue;
    return rc > 0 ? 0 : -1;
  }
}

json_object *la_control_call(const char *root, const char *id, json_object *request,
                             unsigned timeout_ms, la_error *e) {
  char path[108];
  if (!timeout_ms || timeout_ms > 5000 || la_control_path(root, id, path, e)) return NULL;
  const char *raw = json_object_to_json_string_ext(request, JSON_C_TO_STRING_PLAIN);
  size_t bytes = strlen(raw);
  if (bytes+1 > REQUEST_LIMIT) { la_fail(e, "Control request exceeds its limit"); return NULL; }
  char *wire = malloc(bytes+1);
  if (!wire) { la_fail(e, "Cannot allocate control request"); return NULL; }
  memcpy(wire, raw, bytes); wire[bytes++] = '\n';
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  json_object *response = NULL;
  if (fd < 0) goto done;
  int64_t deadline = la_monotonic_ms() + timeout_ms;
  struct sockaddr_un address = {.sun_family = AF_UNIX}; strcpy(address.sun_path, path);
  if (connect(fd, (struct sockaddr *)&address, sizeof(address))) {
    if (errno != EINPROGRESS || wait_fd(fd, POLLOUT, deadline)) goto done;
    int error = 0; socklen_t size = sizeof(error);
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &size) || error) goto done;
  }
  if (!same_user(fd)) goto done;
  size_t sent = 0;
  while (sent < bytes) {
    ssize_t n = send(fd, wire+sent, bytes-sent, MSG_NOSIGNAL);
    if (n > 0) sent += (size_t)n;
    else if ((errno != EAGAIN && errno != EINTR && errno != EWOULDBLOCK) || wait_fd(fd, POLLOUT, deadline)) goto done;
  }
  char buffer[RESPONSE_LIMIT+1]; size_t used = 0;
  while (used < RESPONSE_LIMIT) {
    ssize_t n = recv(fd, buffer+used, RESPONSE_LIMIT-used, 0);
    if (n > 0) {
      used += (size_t)n;
      char *end = memchr(buffer, '\n', used);
      if (end) { response = la_json(buffer, (size_t)(end-buffer), e); break; }
    } else if (!n) break;
    else if ((errno != EAGAIN && errno != EINTR && errno != EWOULDBLOCK) || wait_fd(fd, POLLIN, deadline)) break;
  }
done:
  if (fd >= 0) close(fd);
  OPENSSL_cleanse(wire, bytes); free(wire);
  if (!response) la_fail(e, "Session control endpoint is unavailable or unresponsive");
  return response;
}
