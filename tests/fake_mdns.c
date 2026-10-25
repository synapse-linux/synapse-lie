/* SPDX-License-Identifier: MIT */
#include <synapse/mdns.h>
#include <arpa/inet.h>
#include <stdbool.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <uv.h>

struct synapse_mdns_publisher {
  bool committed;
  uint32_t retries;
  char reason[SYNAPSE_MDNS_REASON_CAP];
};
static struct synapse_mdns_publisher publisher;
static unsigned iterate_calls;

/* Only the test binary substitutes wildcard binding with IPv6 loopback.
 * The product's dual-stack/LAN behavior requires separate physical qualification. */
int __real_uv_tcp_bind(uv_tcp_t *, const struct sockaddr *, unsigned);
int __wrap_uv_tcp_bind(uv_tcp_t *tcp, const struct sockaddr *address, unsigned flags) {
  if (address->sa_family == AF_INET6 &&
      IN6_IS_ADDR_UNSPECIFIED(&((const struct sockaddr_in6 *)address)->sin6_addr)) {
    struct sockaddr_in6 local = *(const struct sockaddr_in6 *)address;
    local.sin6_addr = in6addr_loopback;
    return __real_uv_tcp_bind(tcp, (const struct sockaddr *)&local,
                               flags | UV_TCP_IPV6ONLY);
  }
  return __real_uv_tcp_bind(tcp, address, flags);
}
int __real_uv_timer_init(uv_loop_t *, uv_timer_t *);
int __wrap_uv_timer_init(uv_loop_t *loop, uv_timer_t *timer) {
  if (getenv("LIE_TEST_MDNS_FAIL_TIMER_INIT") && publisher.committed)
    return UV_ENOMEM;
  return __real_uv_timer_init(loop, timer);
}
int __real_uv_timer_start(uv_timer_t *, uv_timer_cb, uint64_t, uint64_t);
int __wrap_uv_timer_start(uv_timer_t *timer, uv_timer_cb callback,
                           uint64_t timeout, uint64_t repeat) {
  if (getenv("LIE_TEST_MDNS_FAIL_TIMER_START") && timeout == 100 && repeat == 100)
    return UV_EINVAL;
  return __real_uv_timer_start(timer, callback, timeout, repeat);
}

static void mark(const char *format, ...) {
  const char *path = getenv("LIE_TEST_MDNS_MARKER");
  if (!path || !*path)
    return;
  FILE *file = fopen(path, "a");
  if (!file)
    return;
  va_list args;
  va_start(args, format);
  vfprintf(file, format, args);
  va_end(args);
  fputc('\n', file);
  fclose(file);
}

static bool api_listener_accepts(uint16_t port) {
  int fd = socket(AF_INET6, SOCK_STREAM, 0);
  if (fd < 0)
    return false;
  struct sockaddr_in6 address = {.sin6_family = AF_INET6,
                                 .sin6_port = htons(port),
                                 .sin6_addr = IN6ADDR_LOOPBACK_INIT};
  bool ready = connect(fd, (const struct sockaddr *)&address,
                       sizeof(address)) == 0;
  close(fd);
  return ready;
}

uint32_t __wrap_synapse_mdns_api_major(void) {
  const char *value = getenv("LIE_TEST_MDNS_MAJOR");
  return value ? (uint32_t)strtoul(value, NULL, 10) : SYNAPSE_MDNS_API_MAJOR;
}

int __wrap_synapse_mdns_publish_start(
    synapse_mdns_publisher **out,
    const synapse_mdns_publication *publication, unsigned wait_ms, bool recover,
    char *reason, size_t reason_cap) {
  bool listener = publication && api_listener_accepts(publication->port);
  if (!out || *out || !publication || !listener) {
    if (reason && reason_cap)
      snprintf(reason, reason_cap, "%s", "api-listener-unavailable");
    mark("start listener=%s type=%s instance=%s port=%u wait=%u recover=%s",
         listener ? "true" : "false",
         publication ? publication->type : "", publication ? publication->instance : "",
         publication ? publication->port : 0, wait_ms, recover ? "true" : "false");
    return -1;
  }
  const char *fail_start = getenv("LIE_TEST_MDNS_FAIL_START");
  if (fail_start && !strcmp(fail_start, "1")) {
    if (reason && reason_cap)
      snprintf(reason, reason_cap, "%s", "service-unavailable");
    mark("start listener=true type=%s instance=%s port=%u failure=service-unavailable",
         publication->type, publication->instance, publication->port);
    return -1;
  }
  const char *configured = getenv("LIE_TEST_MDNS_REASON");
  snprintf(publisher.reason, sizeof(publisher.reason), "%s",
           configured && *configured ? configured : "none");
  publisher.committed = !configured || !strcmp(configured, "none");
  publisher.retries = 0;
  iterate_calls = 0;
  *out = &publisher;
  if (getenv("LIE_TEST_MDNS_START_HANDLE_FAILURE")) {
    mark("start handle-before-failure");
    return -1;
  }
  if (reason && reason_cap)
    snprintf(reason, reason_cap, "%s", publisher.reason);
  mark("start listener=true type=%s instance=%s port=%u wait=%u recover=%s committed=%s reason=%s txt0=%.*s txt1=%.*s",
       publication->type, publication->instance, publication->port, wait_ms,
       recover ? "true" : "false", publisher.committed ? "true" : "false",
       publisher.reason, (int)publication->txt[0].length,
       (const char *)publication->txt[0].bytes,
       (int)publication->txt[1].length,
       (const char *)publication->txt[1].bytes);
  return 0;
}

int __wrap_synapse_mdns_publish_iterate(synapse_mdns_publisher *handle) {
  if (handle != &publisher)
    return -1;
  ++iterate_calls;
  if (getenv("LIE_TEST_MDNS_FAIL_ITERATE"))
    return -1;
  const char *recover = getenv("LIE_TEST_MDNS_RECOVER_ON_ITERATE");
  if (!publisher.committed && iterate_calls >= 2 && recover &&
      !strcmp(recover, "1")) {
    publisher.committed = true;
    publisher.retries = 1;
    snprintf(publisher.reason, sizeof(publisher.reason), "%s", "none");
  }
  return 0;
}

bool __wrap_synapse_mdns_publish_state(const synapse_mdns_publisher *handle,
                                       bool *committed, uint32_t *retries,
                                       char *reason, size_t reason_cap) {
  if (handle != &publisher || !committed || !retries || !reason || !reason_cap)
    return false;
  const char *failure = getenv("LIE_TEST_MDNS_FAIL_STATE");
  if (failure && (!strcmp(failure, "start") || iterate_calls))
    return false;
  *committed = publisher.committed;
  *retries = publisher.retries;
  snprintf(reason, reason_cap, "%s", publisher.reason);
  if (getenv("LIE_TEST_MDNS_UNTERMINATED_REASON"))
    memset(reason, 'x', reason_cap);
  return true;
}

void __wrap_synapse_mdns_publish_stop(synapse_mdns_publisher **handle) {
  if (!handle || !*handle)
    return;
  mark("stop");
  *handle = NULL;
}
