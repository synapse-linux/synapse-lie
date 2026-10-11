/* SPDX-License-Identifier: MIT */
#ifndef LIE_MODEL_METADATA_H
#define LIE_MODEL_METADATA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Borrowed, model-neutral metadata. A reader owns decoding/storage; family
 * validators own semantic admission. No file, provider or device type crosses
 * this boundary. The source and returned spans stay alive and immutable until
 * the completed validator call returns. Lookup must not throw or mutate the
 * reader, and must return ABSENT only for a missing key. */
#define LIE_MODEL_METADATA_ABI 1u
typedef enum {
    LIE_METADATA_ABSENT, LIE_METADATA_U64, LIE_METADATA_I64,
    LIE_METADATA_F64, LIE_METADATA_STRING, LIE_METADATA_U64_ARRAY,
    LIE_METADATA_I64_ARRAY, LIE_METADATA_OTHER
} lie_metadata_kind;

typedef struct {
    lie_metadata_kind kind;
    size_t count; /* String bytes (not NUL-terminated), or array elements. */
    union {
        uint64_t u64;
        int64_t i64;
        double f64;
        const char *string;
        const uint64_t *unsigned_array;
        const int64_t *signed_array;
    } value;
} lie_metadata_value;

typedef struct {
    uint32_t abi_version, struct_bytes;
    const void *context;
    lie_metadata_value (*find)(const void *, const char *key, size_t key_bytes);
} lie_model_metadata;

#ifdef __cplusplus
}
#endif
#endif
