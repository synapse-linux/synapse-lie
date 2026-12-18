/* SPDX-License-Identifier: MIT */
/* Diagnostic link only. Record successful host submissions between the
 * scheduler's eight-row begin/end events. Never read a kernel argument,
 * synchronize a stream or expose a process address. One owner per probe. */
#include <hip/hip_runtime_api.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern const char __executable_start[], _end[];
extern hipError_t __real_hipLaunchKernel(const void *, dim3, dim3, void **,
                                          size_t, hipStream_t);

enum { SHAPES = 512, SUBMISSIONS = 8192 };
typedef struct {
    uintptr_t offset;
    size_t dynamic_bytes;
    dim3 grid, block;
} launch_shape;

static _Thread_local struct {
    launch_shape shapes[SHAPES];
    unsigned count, printed, used;
    uint64_t serial;
    char ids[4 * SUBMISSIONS + 1];
    int invalid;
} batch;

void lie_probe_batch_begin(uint64_t serial) {
    if (batch.serial || !serial) batch.invalid = 1;
    batch.serial = serial;
    batch.used = 0;
}

static void record_launch(const void *fn, dim3 grid, dim3 block, size_t bytes) {
    uintptr_t addr = (uintptr_t)fn, start = (uintptr_t)__executable_start;
    if (addr < start || addr >= (uintptr_t)_end || batch.used == SUBMISSIONS) {
        batch.invalid = 1;
        return;
    }
    const launch_shape item = {addr - start, bytes, grid, block};
    unsigned id = 0;
    for (; id < batch.count; ++id) {
        const launch_shape *p = &batch.shapes[id];
        if (p->offset == item.offset && p->dynamic_bytes == bytes &&
            p->grid.x == grid.x && p->grid.y == grid.y && p->grid.z == grid.z &&
            p->block.x == block.x && p->block.y == block.y && p->block.z == block.z)
            break;
    }
    if (id == SHAPES) {
        batch.invalid = 1;
        return;
    }
    if (id == batch.count) batch.shapes[batch.count++] = item;
    static const char digits[] = "0123456789abcdef";
    for (unsigned i = 0; i < 4; ++i)
        batch.ids[4 * batch.used + i] = digits[(id >> (12 - 4*i)) & 15u];
    ++batch.used;
}

hipError_t __wrap_hipLaunchKernel(const void *fn, dim3 grid, dim3 block,
                                  void **args, size_t bytes, hipStream_t stream) {
    hipError_t rc = __real_hipLaunchKernel(fn, grid, block, args, bytes, stream);
    if (batch.serial) {
        if (rc == hipSuccess) record_launch(fn, grid, block, bytes);
        else batch.invalid = 1;
    }
    return rc;
}

void lie_probe_batch_end(void) {
    if (batch.invalid || !batch.used || !batch.serial) {
        fputs("HOST_ERROR incomplete launch trace\n", stderr);
    } else {
        for (; batch.printed < batch.count; ++batch.printed) {
            const launch_shape *s = &batch.shapes[batch.printed];
            fprintf(stderr, "HOST_SHAPE %u %" PRIuPTR " %u %u %u %u %u %u %zu\n",
                    batch.printed, s->offset, s->grid.x, s->grid.y, s->grid.z,
                    s->block.x, s->block.y, s->block.z, s->dynamic_bytes);
        }
        batch.ids[4 * batch.used] = '\0';
        fprintf(stderr, "HOST_CALL %" PRIu64 " %u %s\n", batch.serial, batch.used, batch.ids);
    }
    batch.serial = 0;
}
