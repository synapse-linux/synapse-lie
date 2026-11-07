/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_WEIGHT_CACHE_HINT_LOADS_H
#define LIE_QUALIFY_Q8_WEIGHT_CACHE_HINT_LOADS_H
#include <stdint.h>

#if !defined(__clang__) || !__has_builtin(__builtin_nontemporal_load)
#error "The private Q8 cache-hint probe requires Clang non-temporal loads"
#endif
#if !defined(LIE_Q8_WEIGHT_CACHE_HINT_ENABLED) || \
    (LIE_Q8_WEIGHT_CACHE_HINT_ENABLED != 0 && LIE_Q8_WEIGHT_CACHE_HINT_ENABLED != 1)
#error "Bind the private cache-hint comparison explicitly to 0 or 1"
#endif
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The original packed Q8 code transport is little endian"
#endif

/* Native Q8_0 blocks have two-byte alignment and 34-byte stride. Explicit
 * may_alias types permit representation reads; alignment must not be raised
 * to four bytes when accessing the original codes at block offset two. */
typedef uint16_t lie_q8_hint_u16_alias
    __attribute__((__may_alias__, __aligned__(2)));
typedef uint32_t lie_q8_hint_u32_alias
    __attribute__((__may_alias__, __aligned__(2)));
#ifdef __cplusplus
static_assert(sizeof(lie_q8_hint_u32_alias)==4 &&
              alignof(lie_q8_hint_u32_alias)==2);
#else
_Static_assert(sizeof(lie_q8_hint_u32_alias)==4 &&
               _Alignof(lie_q8_hint_u32_alias)==2, "Original two-byte code alignment");
#endif

#ifndef LIE_Q8_HINT_DEVICE
#define LIE_Q8_HINT_DEVICE
#define LIE_Q8_HINT_DEVICE_LOCAL 1
#endif

LIE_Q8_HINT_DEVICE static inline __attribute__((always_inline))
uint16_t lie_q8_hint_scale_bits(const void *address) {
    const lie_q8_hint_u16_alias *p=(const lie_q8_hint_u16_alias *)address;
#if LIE_Q8_WEIGHT_CACHE_HINT_ENABLED
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

LIE_Q8_HINT_DEVICE static inline __attribute__((always_inline))
uint32_t lie_q8_hint_word_bits(const void *codes, unsigned word) {
    const unsigned char *bytes=(const unsigned char *)codes+4u*word;
    const lie_q8_hint_u32_alias *p=(const lie_q8_hint_u32_alias *)bytes;
#if LIE_Q8_WEIGHT_CACHE_HINT_ENABLED
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

#ifdef LIE_Q8_HINT_DEVICE_LOCAL
#undef LIE_Q8_HINT_DEVICE
#undef LIE_Q8_HINT_DEVICE_LOCAL
#endif
#endif
