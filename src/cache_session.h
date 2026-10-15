/* SPDX-License-Identifier: MIT */
#ifndef LIE_CACHE_SESSION_H
#define LIE_CACHE_SESSION_H
#include "lie/cache_policy.h"
#include <string.h>
/* DS4-compatible provenance section, before protocol-specific trailers. */
#define LIE_CACHE_SESSION_SECTION_BYTES 44u
static inline void lie_cache_session_encode(unsigned char b[44],
                                            const char sha[41]) {
  memcpy(b, "KSI\1", 4);
  memcpy(b + 4, sha, LIE_CACHE_SESSION_SHA_BYTES);
}
static inline bool lie_cache_session_decode(const unsigned char b[44],
                                            char sha[41]) {
  if (memcmp(b, "KSI\1", 4))
    return false;
  memcpy(sha, b + 4, LIE_CACHE_SESSION_SHA_BYTES);
  sha[LIE_CACHE_SESSION_SHA_BYTES] = 0;
  return lie_cache_session_valid(sha);
}
#endif
