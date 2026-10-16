/* SPDX-License-Identifier: MIT */
#include "lie/gpu_scratch.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { void *address; size_t bytes; } scratch_loan;
struct lie_gpu_scratch {
    lie_gpu_scratch_operations ops;
    lie_gpu_scratch_options options;
    lie_gpu_scratch_info info;
    pthread_t creator;
    scratch_loan *loans;
    void *base;
    bool busy;
};
static lie_status fail(lie_error *e, lie_status status, const char *text) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", text);
    return status;
}
static void *host_take(const lie_gpu_scratch_allocator *a, size_t bytes) {
    return a->allocate ? a->allocate(a->context, bytes) : malloc(bytes);
}
static void host_drop(const lie_gpu_scratch_allocator *a, void *p) {
    if (!p) return;
    if (a->release) a->release(a->context, p); else free(p);
}
static lie_status enter(lie_gpu_scratch *p, lie_error *e) {
    if (!p) return fail(e, LIE_INVALID, "Invalid GPU scratch owner");
    if (!pthread_equal(p->creator, pthread_self()))
        return fail(e, LIE_WRONG_OWNER, "GPU scratch belongs to another owner");
    if (p->busy) return fail(e, LIE_BACKEND_FAILED, "GPU scratch callback reentry");
    p->busy = true;
    return LIE_OK;
}
lie_status lie_gpu_scratch_open(uint32_t device, void *stream,
    const lie_gpu_scratch_operations *ops, const lie_gpu_scratch_options *options,
    lie_gpu_scratch **out, lie_error *e) {
    if (!ops || !options || !out || !ops->select_device || !ops->drain ||
        !ops->allocate || !ops->release || options->abi_version != LIE_GPU_SCRATCH_ABI ||
        options->struct_bytes != sizeof(*options) ||
        !!options->allocator.allocate != !!options->allocator.release)
        return fail(e, LIE_INVALID, "Invalid GPU scratch operations/options");
    if (options->metadata_budget && options->metadata_budget < sizeof(lie_gpu_scratch))
        return fail(e, LIE_RESOURCE_LIMIT, "GPU scratch metadata budget exceeded");
    lie_gpu_scratch *p = host_take(&options->allocator, sizeof(*p));
    if (!p) return fail(e, LIE_RESOURCE_LIMIT, "GPU scratch owner allocation failed");
    memset(p, 0, sizeof(*p));
    p->ops = *ops; p->options = *options; p->creator = pthread_self();
    p->info.device = device; p->info.stream = stream;
    p->info.metadata_bytes = sizeof(*p);
    *out = p;
    return LIE_OK;
}
lie_status lie_gpu_scratch_bind(lie_gpu_scratch *p, uint32_t device, void *stream,
    lie_error *e) {
    lie_status rc = enter(p, e);
    if (rc) return rc;
    if (p->info.closing || p->info.device != device || p->info.stream != stream)
        rc = fail(e, LIE_INVALID, "GPU scratch device/stream binding differs");
    p->busy = false;
    return rc;
}
static lie_status reserve_loans(lie_gpu_scratch *p, lie_error *e) {
    if (p->info.loans < p->info.loan_capacity) return LIE_OK;
    size_t next = p->info.loan_capacity ? p->info.loan_capacity * 2 : 1;
    if (next < p->info.loan_capacity || next > SIZE_MAX / sizeof(scratch_loan))
        return fail(e, LIE_RESOURCE_LIMIT, "GPU scratch loan metadata overflow");
    size_t bytes = next * sizeof(scratch_loan);
    size_t old = p->info.loan_capacity * sizeof(scratch_loan);
    size_t metadata = p->info.metadata_bytes - old;
    if (bytes > SIZE_MAX - metadata || (p->options.metadata_budget &&
        bytes > p->options.metadata_budget - metadata))
        return fail(e, LIE_RESOURCE_LIMIT, "GPU scratch loan metadata budget exceeded");
    scratch_loan *loans = host_take(&p->options.allocator, bytes);
    if (!loans) return fail(e, LIE_RESOURCE_LIMIT, "GPU scratch loan allocation failed");
    if (p->info.loans) memcpy(loans, p->loans, p->info.loans * sizeof(*loans));
    host_drop(&p->options.allocator, p->loans);
    p->loans = loans; p->info.loan_capacity = next;
    p->info.metadata_bytes = metadata + bytes;
    return LIE_OK;
}
static lie_status reserve_arena(lie_gpu_scratch *p, size_t bytes, lie_error *e) {
    if (bytes <= p->info.capacity) return LIE_OK;
    if (p->info.used || p->info.loans)
        return fail(e, LIE_RESOURCE_LIMIT, "GPU scratch arena exhausted with live loans");
    size_t next = p->info.capacity ? p->info.capacity : LIE_GPU_SCRATCH_INITIAL_BYTES;
    while (next < bytes) {
        if (next > SIZE_MAX / 2)
            return fail(e, LIE_RESOURCE_LIMIT, "GPU scratch arena growth overflow");
        next *= 2;
    }
    lie_status rc = p->ops.drain(p->ops.context, p->info.device, e);
    if (rc) return rc;
    if (p->base) {
        rc = p->ops.release(p->ops.context, p->base, e);
        if (rc) return rc;
        p->base = NULL; p->info.capacity = 0;
    }
    void *base = NULL;
    rc = p->ops.allocate(p->ops.context, next, &base, e);
    if (rc) return rc;
    if (!base) return fail(e, LIE_BACKEND_FAILED, "GPU scratch allocation returned no address");
    p->base = base; p->info.capacity = next; ++p->info.growths;
    return LIE_OK;
}
lie_status lie_gpu_scratch_take(lie_gpu_scratch *p, size_t bytes, void **out,
    size_t *actual, lie_error *e) {
    lie_status rc = enter(p, e);
    if (rc) return rc;
    if (p->info.closing || !bytes || !out || bytes > SIZE_MAX - 255) {
        rc = fail(e, LIE_INVALID, "Invalid GPU scratch allocation"); goto done;
    }
    size_t aligned = (bytes + 255) & ~(size_t)255;
    if (aligned > SIZE_MAX - p->info.used) {
        rc = fail(e, LIE_RESOURCE_LIMIT, "GPU scratch allocation size overflow"); goto done;
    }
    rc = reserve_loans(p, e);
    if (rc) goto done;
    rc = p->ops.select_device(p->ops.context, p->info.device, e);
    if (rc) goto done;
    rc = reserve_arena(p, p->info.used + aligned, e);
    if (rc) goto done;
    if (p->info.used > UINTPTR_MAX - (uintptr_t)p->base) {
        rc = fail(e, LIE_RESOURCE_LIMIT, "GPU scratch address overflow"); goto done;
    }
    void *address = (void *)((uintptr_t)p->base + p->info.used);
    p->loans[p->info.loans++] = (scratch_loan){address, aligned};
    p->info.used += aligned; ++p->info.allocations;
    *out = address; if (actual) *actual = aligned;
done:
    p->busy = false;
    return rc;
}
lie_status lie_gpu_scratch_release(lie_gpu_scratch *p, void *address, lie_error *e) {
    lie_status rc = enter(p, e);
    if (rc) return rc;
    if (address) {
        if (!p->info.loans || p->loans[p->info.loans - 1].address != address)
            rc = fail(e, LIE_INVALID, "GPU scratch non-LIFO release");
        else { p->info.used -= p->loans[--p->info.loans].bytes; }
    }
    p->busy = false;
    return rc;
}
lie_status lie_gpu_scratch_inspect(lie_gpu_scratch *p, lie_gpu_scratch_info *out,
    lie_error *e) {
    lie_status rc = enter(p, e);
    if (rc) return rc;
    if (!out) rc = fail(e, LIE_INVALID, "Invalid GPU scratch status destination");
    else *out = p->info;
    p->busy = false;
    return rc;
}
lie_status lie_gpu_scratch_close(lie_gpu_scratch **slot, lie_error *e) {
    if (!slot || !*slot) return fail(e, LIE_INVALID, "Invalid GPU scratch close");
    lie_gpu_scratch *p = *slot;
    lie_status rc = enter(p, e);
    if (rc) return rc;
    p->info.closing = true;
    if (p->info.loans) {
        rc = fail(e, LIE_BACKEND_FAILED, "GPU scratch still has live loans"); goto done;
    }
    if (p->base) {
        rc = p->ops.select_device(p->ops.context, p->info.device, e);
        if (!rc) rc = p->ops.drain(p->ops.context, p->info.device, e);
        if (!rc) rc = p->ops.release(p->ops.context, p->base, e);
        if (rc) goto done;
        p->base = NULL;
    }
    lie_gpu_scratch_allocator allocator = p->options.allocator;
    host_drop(&allocator, p->loans); host_drop(&allocator, p);
    *slot = NULL;
    return LIE_OK;
done:
    p->busy = false;
    return rc;
}
