// SPDX-License-Identifier: MIT
// Private C17 experiment linked in place of gpu_resources.c in a diagnostic only.
#include "context.h"
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdint.h>

typedef struct {
    hipMemGenericAllocationHandle_t backing[2];
    bool mapped[2];
    size_t first, reservation;
} context_span;

static size_t visible(const context_span *s, size_t logical) {
    return s->first && !s->mapped[1] ? s->first : logical;
}

static lie_status hip_error(lie_error *e, const char *stage, hipError_t error) {
    if (e) snprintf(e->message, sizeof e->message, "HIP context %s failed (%d)", stage, (int)error);
    return LIE_BACKEND_FAILED;
}

#define HIP(call) do { hipError_t err_ = (call); \
    if (err_ != hipSuccess) return hip_error(e, #call, err_); } while (0)

static size_t segment_bytes(const context_span *s, int i) {
    return i ? s->reservation - s->first : s->first;
}

static lie_status bind_segment(context_span *s, void *address, int i,
                               hipStream_t stream, lie_error *e) {
    hipMemAllocationProp prop = {.type = hipMemAllocationTypePinned,
                                 .location = {.type = hipMemLocationTypeDevice, .id = 0}};
    hipMemAccessDesc access = {.location = prop.location, .flags = hipMemAccessFlagsProtReadWrite};
    size_t n = segment_bytes(s, i);
    void *start = (unsigned char *)address + (i ? s->first : 0);
    HIP(hipMemCreate(&s->backing[i], n, &prop, 0));
    HIP(hipMemMap(start, n, 0, s->backing[i], 0));
    s->mapped[i] = true;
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
    return bind_segment(s, *out, 0, stream, e);
}

static lie_status retire_context(context_span *s, void *address, lie_error *e) {
    for (int i = 1; i >= 0; --i) {
        if (s->mapped[i]) {
            HIP(hipMemUnmap((unsigned char *)address + (i ? s->first : 0), segment_bytes(s, i)));
            s->mapped[i] = false;
        }
        if (s->backing[i]) {
            HIP(hipMemRelease(s->backing[i]));
            s->backing[i] = NULL;
        }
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
    if (r->info.device != 0 ||
        !((row_bytes == G01_KV && bytes == G01_KV * G01_CAPACITY) ||
          (row_bytes == G01_INDEX && bytes == G01_INDEX * 524288))) {
        rc = fail(e, LIE_INVALID, "Unexpected context page shape");
    } else {
        const lie_gpu_resource_request q = {.kind = LIE_GPU_DEVICE, .bytes = bytes, .release_order = 100};
        rc = take(r, &q, out, e, row_bytes * G01_FIRST_ROWS);
        if (!rc) {
            r->pending_growth = true;
            ++r->page_arrays;
            r->page_bytes += bytes;
            r->first_bytes += row_bytes * G01_FIRST_ROWS;
        }
    }
    if (rc) refused(r);
    r->busy = false;
    return rc;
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
    if (end > r->high_water) r->high_water = end;
    if (!r->pending_growth || end <= G01_LIMIT) goto done;
    // Keep every existing pointer and its old bytes. No unmap on rewind.
    // Extend only outside capture and after the owner's earlier queue drains.
    rc = drain(r, e);
    if (rc) goto done;
    for (resource_group *g = r->groups; g; g = g->next) {
        for (resource_node *n = g->head; n; n = n->next) {
            if (!n->pages.first || n->pages.mapped[1]) continue;
            rc = bind_segment(&n->pages, n->address, 1, r->info.stream, e);
            if (rc) {
                r->info.failed = true;
                goto done;
            }
        }
    }
    rc = drain(r, e);
    if (!rc) r->pending_growth = false;
done:
    r->busy = false;
    return rc;
}
