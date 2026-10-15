/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_REQUEST_HEADERS_H
#define LIE_HTTP_REQUEST_HEADERS_H
#include "lie/cache_policy.h"
/* One bounded, connection-owned header accumulator. Unknown fields are skipped.
 * llhttp still owns HTTP syntax, framing, Content-Length and transfer coding.
 * No raw session identifier crosses admission or reaches cache persistence. */
typedef struct {
  char field[32], value[256], session_id[257], affinity[257];
  size_t field_bytes, value_bytes, whitespace;
  unsigned session_count, affinity_count;
  bool field_overflow, value_invalid, provenance_invalid, origin_seen;
  uint32_t retention;
} lie_http_request_headers;
void lie_http_headers_field(lie_http_request_headers *, const char *, size_t);
void lie_http_headers_value(lie_http_request_headers *, const char *, size_t);
void lie_http_headers_complete_value(lie_http_request_headers *);
/* False only on digest failure. Invalid/ambiguous provenance deliberately
 * disables session metadata, without rejecting an otherwise valid request. */
bool lie_http_headers_cache(const lie_http_request_headers *,
                            lie_cache_metadata *);
#endif
