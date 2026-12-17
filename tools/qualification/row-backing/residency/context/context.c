// SPDX-License-Identifier: MIT
// Private C17 experiment linked in place of gpu_resources.c in a diagnostic only.
#define _POSIX_C_SOURCE 200809L
#include "context.h"
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdint.h>
#include <time.h>

typedef struct {
    hipMemGenericAllocationHandle_t backing[G01_SEGMENTS];
    size_t first, reservation, created, mapped;
} context_span;

static size_t visible(const context_span *s, size_t logical) {
    size_t bytes = s->mapped * s->first;
    return s->first && bytes < logical ? bytes : logical;
}

static lie_status hip_error(lie_error *e, const char *stage, hipError_t error) {
    if (e) snprintf(e->message, sizeof e->message, "HIP context %s failed (%d)", stage, (int)error);
    return LIE_BACKEND_FAILED;
}

#define HIP(call) do { hipError_t err_ = (call); \
    if (err_ != hipSuccess) return hip_error(e, #call, err_); } while (0)

static size_t segment_bytes(const context_span *s, size_t i) {
    size_t left = s->reservation - i * s->first;
    return left < s->first ? left : s->first;
}

static lie_status bind_segment(context_span *s, void *address,
                               hipStream_t stream, lie_error *e) {
    size_t i = s->created;
    if (i != s->mapped || i >= G01_SEGMENTS || i * s->first >= s->reservation)
        return hip_error(e, "invalid segment", hipErrorInvalidValue);
    hipMemAllocationProp prop = {.type = hipMemAllocationTypePinned,
                                 .location = {.type = hipMemLocationTypeDevice, .id = 0}};
    hipMemAccessDesc access = {.location = prop.location, .flags = hipMemAccessFlagsProtReadWrite};
    size_t n = segment_bytes(s, i);
    void *start = (unsigned char *)address + i * s->first;
    HIP(hipMemCreate(&s->backing[i], n, &prop, 0));
    ++s->created;
    HIP(hipMemMap(start, n, 0, s->backing[i], 0));
    ++s->mapped;
    HIP(hipMemSetAccess(start, n, &access, 1));
    HIP(hipMemsetAsync(start, 0, n, stream));
    return LIE_OK;
}

static lie_status reserve_context(context_span *s, size_t first, size_t logical,
                                  hipStream_t stream, void **out, lie_error *e) {
    hipMemAllocationProp prop = {.type = hipMemAllocationTypePinned,
                                 .location = {.type = hipMemLocationTypeDevice, .id = 0}};
    size_t grain = 0;
    int device = -1;
    HIP(hipGetDevice(&device));
    HIP(hipMemGetAllocationGranularity(&grain, &prop, hipMemAllocationGranularityMinimum));
    if (device || grain != 4096 || first % grain || first >= logical)
        return hip_error(e, "unqualified device or granularity", hipErrorInvalidValue);
    s->first = first;
    s->reservation = (logical + grain - 1) / grain * grain;
    HIP(hipMemAddressReserve(out, s->reservation, 0, NULL, 0));
    // Once an address exists, even a failed operation remains registered
    // by take(). The drained root retries only unfinished retirement steps.
    return bind_segment(s, *out, stream, e);
}

static lie_status retire_context(context_span *s, void *address, lie_error *e) {
    // A failed map leaves one extra handle. A failed release must not
    // unmap its segment twice when the owner retries retirement.
    while (s->created) {
        size_t i = s->created - 1;
        if (s->mapped > i) {
            HIP(hipMemUnmap((unsigned char *)address + i * s->first, segment_bytes(s, i)));
            --s->mapped;
        }
        HIP(hipMemRelease(s->backing[i]));
        --s->created;
    }
    HIP(hipMemAddressFree(address, s->reservation));
    return LIE_OK;
}
#undef HIP

// Generated from the unmodified C17 root. No global session map.
#include "owner.inc"

lie_status g01_context_take(lie_gpu_resources *r, size_t row_bytes, size_t bytes,
                            void **out, lie_error *e) {
    lie_status rc = enter(r, e);
    if (rc) return rc;
    if (r->high_water || r->info.device != 0 ||
        !((row_bytes == G01_KV && bytes == G01_KV * G01_CAPACITY) ||
          (row_bytes == G01_INDEX && bytes == G01_INDEX * 524288))) {
        rc = fail(e, LIE_INVALID, "Unexpected context page shape");
    } else {
        const lie_gpu_resource_request q = {.kind = LIE_GPU_DEVICE, .bytes = bytes, .release_order = 100};
        rc = take(r, &q, out, e, row_bytes * G01_FIRST_ROWS);
        if (!rc) {
            r->segments = 1;
            ++r->page_arrays;
            r->page_bytes += bytes;
            r->first_bytes += row_bytes * G01_FIRST_ROWS;
        }
    }
    if (rc) refused(r);
    r->busy = false;
    return rc;
}

static uint64_t stamp(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}

lie_status g01_context_cover(lie_gpu_resources *r, size_t end, lie_error *e) {
    lie_status rc = enter(r, e);
    if (rc) return rc;
    rc = active(r, e);
    if (rc || !r->page_arrays) goto done;
    if (end > G01_CAPACITY) {
        rc = fail(e, LIE_INVALID, "Context frontier exceeds reservation");
        goto done;
    }
    size_t previous = r->high_water;
    if (end > previous) r->high_water = end;
    size_t target = (end + G01_GUARD + G01_FIRST_ROWS - 1) / G01_FIRST_ROWS;
    if (target <= r->segments) goto done;
    // Keep every existing pointer and its old bytes. No unmap on rewind.
    // Extend only outside capture and after the owner's earlier queue drains.
    uint64_t start = stamp();
    size_t added = 0;
    rc = drain(r, e);
    if (rc) goto done;
    for (resource_group *g = r->groups; g; g = g->next) {
        for (resource_node *n = g->head; n; n = n->next) {
            context_span *s = &n->pages;
            if (!s->first) continue;
            while (s->mapped < target) {
                rc = bind_segment(s, n->address, r->info.stream, e);
                if (rc) {
                    r->info.failed = true;
                    goto done;
                }
                added += segment_bytes(s, s->mapped - 1);
            }
        }
    }
    rc = drain(r, e);
    if (!rc) {
        r->segments = target;
        fprintf(stderr, "G01_GROW previous=%zu end=%zu segments=%zu added=%zu start=%llu stop=%llu\n",
                previous, end, target, added, (unsigned long long)start, (unsigned long long)stamp());
    }
done:
    r->busy = false;
    return rc;
}
