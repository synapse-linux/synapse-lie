/* SPDX-License-Identifier: MIT */
#ifndef LIE_HOST_ALLOCATOR_H
#define LIE_HOST_ALLOCATOR_H
#include <stddef.h>
/* Borrowed synchronous metadata hooks. Both hooks are present or both absent
 * (malloc/free). Storage has malloc/max_align_t alignment. Hooks do not throw
 * or reenter the owning resource operation. */
typedef struct {
    void *context;
    void *(*allocate)(void *, size_t);
    void (*release)(void *, void *);
} lie_host_allocator;
#endif
