/* SPDX-License-Identifier: MIT */
/* Real llhttp fragmentation and C17 provenance; NOT-INFERENCE. */
#include "../src/http/request_headers.h"
#include <assert.h>
#include <llhttp.h>
#include <stdio.h>
#include <string.h>
static int field(llhttp_t *p, const char *s, size_t n) {
  if (!(p->flags & F_TRAILING))
    lie_http_headers_field(p->data, s, n);
  return 0;
}
static int value(llhttp_t *p, const char *s, size_t n) {
  if (!(p->flags & F_TRAILING))
    lie_http_headers_value(p->data, s, n);
  return 0;
}
static int done(llhttp_t *p) {
  if (!(p->flags & F_TRAILING))
    lie_http_headers_complete_value(p->data);
  return 0;
}
static lie_cache_metadata parse(const char *headers) {
  char wire[8192];
  int n = snprintf(wire, sizeof(wire),
                   "POST /v1/chat/completions HTTP/1.1\r\nHost: "
                   "localhost\r\n%sContent-Length: 2\r\n\r\n{}",
                   headers);
  assert(n > 0 && (size_t)n < sizeof(wire));
  lie_http_request_headers h = {0};
  llhttp_settings_t settings;
  llhttp_settings_init(&settings);
  settings.on_header_field = field;
  settings.on_header_value = value;
  settings.on_header_value_complete = done;
  llhttp_t p;
  llhttp_init(&p, HTTP_REQUEST, &settings);
  p.data = &h;
  /* Split names, values, OWS and CRLF at every byte boundary. */
  for (int i = 0; i < n; ++i)
    assert(llhttp_execute(&p, wire + i, 1) == HPE_OK);
  lie_cache_metadata m = {0};
  assert(lie_http_headers_cache(&h, &m));
  assert(lie_cache_metadata_valid(&m));
  return m;
}
int main(void) {
  const char *sha = "a9993e364706816aba3e25717850c26c9cd0d89d";
  lie_cache_metadata m = parse("");
  assert(m.retention == LIE_CACHE_RETENTION_FOREGROUND && !m.session_sha[0]);
  m = parse("x-ds4-message-origin: \tSuBaGeNt\t \r\nx-session-affinity: "
            "\tabc\t \r\n");
  assert(m.retention == LIE_CACHE_RETENTION_BACKGROUND &&
         !strcmp(m.session_sha, sha));
  m = parse("X-DS4-Session-ID: abc\r\nX-Session-Affinity: "
            "abc\r\nX-DS4-Message-Origin: main\r\n");
  assert(m.retention == LIE_CACHE_RETENTION_FOREGROUND &&
         !strcmp(m.session_sha, sha));
  const char *invalid[] = {
      "X-Session-Affinity: abc\r\nX-DS4-Session-ID: abC\r\n",
      "X-Session-Affinity: abc\r\nx-session-affinity: abc\r\n",
      "X-DS4-Session-ID: abc\r\nX-DS4-Session-ID: abc\r\n",
      "X-DS4-Session-ID: \r\nX-Session-Affinity: abc\r\n",
      "X-DS4-Session-ID: a bc\r\n",
      "X-DS4-Session-ID: a\tbc\r\n",
      "X-DS4-Session-ID: \xc3\xa8\r\n"};
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
    m = parse(invalid[i]);
    assert(!m.session_sha[0]);
  }
  m = parse(
      "X-DS4-Message-Origin: unknown\r\nX-DS4-Message-Origin: subagent\r\n");
  assert(m.retention ==
         LIE_CACHE_RETENTION_FOREGROUND); /* First origin wins. */
  char limit[1600];
  memset(limit, ' ', sizeof(limit));
  memcpy(limit, "X-DS4-Session-ID: ", 18);
  memset(limit + 18, 'a', 256);
  memcpy(limit + sizeof(limit) - 3, "\r\n", 3);
  m = parse(limit);
  assert(m.session_sha[0]);
  limit[18 + 256] = 'a';
  m = parse(limit);
  assert(!m.session_sha[0]);
  m = parse("Unknown-Header-Name-Longer-Than-Our-Recognized-Fields: "
            "anything\r\nX-Session-Affinity: abc\r\n");
  assert(!strcmp(m.session_sha, sha));
  /* A trailer cannot install or replace provenance. */
  lie_http_request_headers h = {0};
  llhttp_settings_t s;
  llhttp_settings_init(&s);
  s.on_header_field = field;
  s.on_header_value = value;
  s.on_header_value_complete = done;
  llhttp_t p;
  llhttp_init(&p, HTTP_REQUEST, &s);
  p.data = &h;
  const char *wire =
      "POST / HTTP/1.1\r\nHost: localhost\r\nX-Session-Affinity: "
      "abc\r\nTransfer-Encoding: "
      "chunked\r\n\r\n2\r\n{}\r\n0\r\nX-Session-Affinity: other\r\n\r\n";
  assert(llhttp_execute(&p, wire, strlen(wire)) == HPE_OK);
  assert(lie_http_headers_cache(&h, &m) && !strcmp(m.session_sha, sha));
  puts("Fragmented DS4 headers, aliases, bounds and trailer isolation: PASS "
       "(NOT-INFERENCE)");
}
