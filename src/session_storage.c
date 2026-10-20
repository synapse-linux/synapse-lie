/* SPDX-License-Identifier: MIT */
#include "lie/session_storage.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
_Static_assert(sizeof(int32_t) == 4 && sizeof(float) == 4 && CHAR_BIT == 8,
    "Session storage requires original 32-bit elements");
static bool valid(const lie_session_buffer *b) {
    return b && (b->type == LIE_SESSION_STORAGE_I32 || b->type == LIE_SESSION_STORAGE_F32) &&
        b->count <= b->capacity && b->capacity <= (size_t)PTRDIFF_MAX / 4 &&
        ((b->data != NULL) == (b->capacity != 0));
}
size_t lie_session_buffer_max_count(const lie_session_buffer *b) {
    return valid(b) ? (size_t)PTRDIFF_MAX / 4 : 0;
}
lie_status lie_session_buffer_reserve(lie_session_buffer *b, size_t count) {
    if (!valid(b) || count > (size_t)PTRDIFF_MAX / 4) return LIE_INVALID;
    if (count <= b->capacity) return LIE_OK;
    void *data = malloc(count * 4);
    if (!data) return LIE_RESOURCE_LIMIT;
    if (b->count) memcpy(data, b->data, b->count * 4);
    free(b->data);
    b->data = data;
    b->capacity = count;
    return LIE_OK;
}
static lie_status grow(lie_session_buffer *b, size_t count) {
    if (!valid(b) || count > (size_t)PTRDIFF_MAX / 4) return LIE_INVALID;
    if (count <= b->capacity) return LIE_OK;
    const size_t extra = count - b->count;
    const size_t delta = b->count > extra ? b->count : extra;
    const size_t limit = (size_t)PTRDIFF_MAX / 4;
    const size_t capacity = delta > limit - b->count ? limit : b->count + delta;
    return lie_session_buffer_reserve(b, capacity);
}
lie_status lie_session_buffer_resize(lie_session_buffer *b, size_t count) {
    lie_status status = grow(b, count);
    if (status != LIE_OK) return status;
    if (count > b->count)
        memset((unsigned char *)b->data + b->count * 4, 0, (count - b->count) * 4);
    b->count = count;
    return LIE_OK;
}
/* Preserve a live self-source across growth. Inputs must describe complete
 * live elements or a disjoint readable caller range, never unused capacity. */
static bool source_offset(const lie_session_buffer *b, const void *source,
    size_t count, bool *alias, size_t *offset) {
    *alias = false;
    if (!count) return true;
    if (!source) return false;
    uintptr_t p = (uintptr_t)source, base = (uintptr_t)b->data;
    if (b->data && p >= base && p - base <= b->capacity * 4) {
        *alias = true;
        *offset = (size_t)(p - base);
        if (*offset % 4 || *offset > b->count * 4 || count > b->count - *offset / 4)
            return false;
    }
    return true;
}
lie_status lie_session_buffer_append(lie_session_buffer *b, const void *source,
    size_t count) {
    if (!valid(b) || count > (size_t)PTRDIFF_MAX / 4 - b->count) return LIE_INVALID;
    bool alias;
    size_t offset = 0;
    if (!source_offset(b, source, count, &alias, &offset)) return LIE_INVALID;
    lie_status status = grow(b, b->count + count);
    if (status != LIE_OK) return status;
    if (count) {
        if (alias) source = (const unsigned char *)b->data + offset;
        memmove((unsigned char *)b->data + b->count * 4, source, count * 4);
    }
    b->count += count;
    return LIE_OK;
}
lie_status lie_session_buffer_assign(lie_session_buffer *b, const void *source,
    size_t count) {
    if (!valid(b) || count > (size_t)PTRDIFF_MAX / 4) return LIE_INVALID;
    bool alias;
    size_t offset = 0;
    if (!source_offset(b, source, count, &alias, &offset)) return LIE_INVALID;
    lie_status status = lie_session_buffer_reserve(b, count);
    if (status != LIE_OK) return status;
    if (count) {
        if (alias) source = (const unsigned char *)b->data + offset;
        memmove(b->data, source, count * 4);
    }
    b->count = count;
    return LIE_OK;
}
void lie_session_buffer_clear(lie_session_buffer *b) {
    if (b) b->count = 0;
}
void lie_session_buffer_release(lie_session_buffer *b) {
    if (!b) return;
    free(b->data);
    b->data = NULL;
    b->count = b->capacity = 0;
}
lie_status lie_session_buffer_move(lie_session_buffer *to, lie_session_buffer *from) {
    if (!valid(to) || !valid(from) || to->type != from->type) return LIE_INVALID;
    if (to == from) return LIE_OK;
    if (to->data && to->data == from->data) return LIE_INVALID;
    uintptr_t a = (uintptr_t)to, b = (uintptr_t)from;
    if (a > b ? a - b < sizeof(*to) : b - a < sizeof(*to)) return LIE_INVALID;
    lie_session_buffer_release(to);
    *to = *from;
    from->data = NULL;
    from->count = from->capacity = 0;
    return LIE_OK;
}
void lie_qwen_session_host_init(lie_qwen_session_host *host) {
    memset(host, 0, sizeof(*host));
    host->tokens.type = LIE_SESSION_STORAGE_I32;
    host->logits.type = host->verify_logits.type = LIE_SESSION_STORAGE_F32;
    host->valid = true;
}
void lie_qwen_session_host_release(lie_qwen_session_host *host) {
    if (!host) return;
    host->valid = false;
    lie_qwen_prompt_lookup_close(&host->prompt_lookup);
    lie_qwen_mtp_vocab_close(&host->mtp_vocab);
    lie_session_buffer_release(&host->verify_logits);
    lie_session_buffer_release(&host->logits);
    lie_session_buffer_release(&host->tokens);
    host->draft_token = 0;
    host->hidden_base = 0;
    memset(&host->statistics, 0, sizeof(host->statistics));
}
size_t lie_qwen_session_host_owned_bytes(const lie_qwen_session_host *host) {
    if (!host) return 0;
    size_t elements = host->tokens.capacity;
    if (elements > SIZE_MAX / 4 - host->logits.capacity) return SIZE_MAX;
    elements += host->logits.capacity;
    if (elements > SIZE_MAX / 4 - host->verify_logits.capacity) return SIZE_MAX;
    size_t bytes = (elements + host->verify_logits.capacity) * 4;
    size_t vocabulary = lie_qwen_mtp_vocab_owned_bytes(host->mtp_vocab);
    if (bytes > SIZE_MAX - vocabulary) return SIZE_MAX;
    bytes += vocabulary;
    size_t lookup = lie_qwen_prompt_lookup_owned_bytes(host->prompt_lookup);
    return bytes > SIZE_MAX - lookup ? SIZE_MAX : bytes + lookup;
}
