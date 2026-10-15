/* SPDX-License-Identifier: MIT */
#include "request_headers.h"
#include <openssl/evp.h>
#include <string.h>
static unsigned char lower(unsigned char c) {
  return c >= 'A' && c <= 'Z' ? (unsigned char)(c + 'a' - 'A') : c;
}
static bool equal(const char *a, size_t n, const char *b) {
  if (n != strlen(b))
    return false;
  for (size_t i = 0; i < n; ++i)
    if (lower((unsigned char)a[i]) != (unsigned char)b[i])
      return false;
  return true;
}
void lie_http_headers_field(lie_http_request_headers *h, const char *p,
                            size_t n) {
  if (h->field_overflow)
    return;
  if (n > sizeof(h->field) - h->field_bytes) {
    h->field_overflow = true;
    return;
  }
  memcpy(h->field + h->field_bytes, p, n);
  h->field_bytes += n;
}
void lie_http_headers_value(lie_http_request_headers *h, const char *p,
                            size_t n) {
  if (h->field_overflow || h->value_invalid)
    return;
  for (size_t i = 0; i < n; ++i) {
    unsigned char c = (unsigned char)p[i];
    if (c == ' ' || c == '\t') {
      if (h->value_bytes)
        ++h->whitespace;
      continue;
    }
    if (c < 0x21 || c > 0x7e || h->whitespace ||
        h->value_bytes == sizeof(h->value)) {
      h->value_invalid = true;
      return;
    }
    h->value[h->value_bytes++] = (char)c;
  }
}
void lie_http_headers_complete_value(lie_http_request_headers *h) {
  bool valid = !h->value_invalid && h->value_bytes > 0;
  if (!h->field_overflow) {
    char *target = NULL;
    if (equal(h->field, h->field_bytes, "x-ds4-session-id")) {
      if (h->session_count++)
        h->provenance_invalid = true;
      target = h->session_id;
    } else if (equal(h->field, h->field_bytes, "x-session-affinity")) {
      if (h->affinity_count++)
        h->provenance_invalid = true;
      target = h->affinity;
    } else if (equal(h->field, h->field_bytes, "x-ds4-message-origin") &&
               !h->origin_seen) {
      h->origin_seen = true;
      h->retention = valid && equal(h->value, h->value_bytes, "subagent")
                         ? LIE_CACHE_RETENTION_BACKGROUND
                         : LIE_CACHE_RETENTION_FOREGROUND;
    }
    if (target) {
      if (!valid)
        h->provenance_invalid = true;
      else {
        memcpy(target, h->value, h->value_bytes);
        target[h->value_bytes] = 0;
      }
    }
  }
  h->field_bytes = h->value_bytes = h->whitespace = 0;
  h->field_overflow = h->value_invalid = false;
}
bool lie_http_headers_cache(const lie_http_request_headers *h,
                            lie_cache_metadata *out) {
  out->retention =
      h->origin_seen ? h->retention : LIE_CACHE_RETENTION_FOREGROUND;
  memset(out->session_sha, 0, sizeof(out->session_sha));
  if (h->provenance_invalid || (!h->session_count && !h->affinity_count) ||
      (h->session_count && h->affinity_count &&
       strcmp(h->session_id, h->affinity)))
    return true;
  const char *id = h->session_count ? h->session_id : h->affinity;
  unsigned char digest[20];
  unsigned bytes = 0;
  if (EVP_Digest(id, strlen(id), digest, &bytes, EVP_sha1(), NULL) != 1 ||
      bytes != 20)
    return false;
  static const char hex[] = "0123456789abcdef";
  for (unsigned i = 0; i < 20; ++i) {
    out->session_sha[2 * i] = hex[digest[i] >> 4];
    out->session_sha[2 * i + 1] = hex[digest[i] & 15];
  }
  return true;
}
