/* SPDX-License-Identifier: MIT */
#ifndef LIE_TOKENIZER_DECODE_INTERNAL_H
#define LIE_TOKENIZER_DECODE_INTERNAL_H
#include <stddef.h>
/* Validated counted UTF8 token; whole-token literal fallback, no allocation.
 * NULL output counts its decoded raw bytes. Caller supplies that full extent. */
size_t lie_bytelevel_token_bytes(const char *,size_t,unsigned char *);
#endif
