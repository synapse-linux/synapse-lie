/* SPDX-License-Identifier: MIT */
/* Link only into the isolated Spark Q2 route qualification executable. */
#include "lie/cuda_experts.h"
#include "lie/cuda_qwen4exp_embedding.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

enum { capture_layers = 48, capture_slots = 11, capture_experts = 513,
       capture_pairs = 8 * capture_slots, capture_limit = 128 };

lie_status __real_lie_cuda_experts_route_enqueue(const lie_cuda_expert_plan *, lie_error *);
lie_status __real_lie_cuda_qwen4exp_embedding_enqueue(
    const lie_cuda_qwen4exp_embedding_args *, lie_error *);

/* Accessed only by the benchmark's sole model owner. */
static struct {
    unsigned forward, width, layers;
} capture;

static lie_status fail(lie_error *e, const char *reason) {
    if (e)
        snprintf(e->message, sizeof(e->message), "Spark Q2 route capture: %s", reason);
    return LIE_BACKEND_FAILED;
}

lie_status __wrap_lie_cuda_qwen4exp_embedding_enqueue(
    const lie_cuda_qwen4exp_embedding_args *a, lie_error *e) {
    lie_status status = __real_lie_cuda_qwen4exp_embedding_enqueue(a, e);
    if (status != LIE_OK || !getenv("LIE_DIAG_SPARK_ROUTE_CAPTURE"))
        return status;
    if (capture.width && capture.layers != capture_layers)
        return fail(e, "previous grouped forward missed a route plan");
    capture.layers = 0;
    capture.width = 0;
    if (a->rows < 2 || a->rows > 8)
        return LIE_OK;
    if (capture.forward == capture_limit)
        return fail(e, "too many grouped forwards");
    capture.width = a->rows;
    ++capture.forward;
    return LIE_OK;
}

static bool integers(FILE *out, const int32_t *values, unsigned count) {
    if (fputc('[', out) == EOF)
        return false;
    for (unsigned i = 0; i < count; ++i)
        if (fprintf(out, "%s%d", i ? "," : "", values[i]) < 0)
            return false;
    return fputc(']', out) != EOF;
}

lie_status __wrap_lie_cuda_experts_route_enqueue(const lie_cuda_expert_plan *p, lie_error *e) {
    lie_status status = __real_lie_cuda_experts_route_enqueue(p, e);
    if (status != LIE_OK || p->prefill || p->rows < 2)
        return status;
    const char *path = getenv("LIE_DIAG_SPARK_ROUTE_CAPTURE");
    if (!path)
        return LIE_OK;
    if (p->rows != capture.width || p->slots != capture_slots ||
        p->experts != capture_experts || capture.layers >= capture_layers)
        return fail(e, "route geometry does not match the grouped embedding");
    const unsigned pairs = capture.width * capture_slots;
    int32_t counts[3], picks[capture_pairs], items[3 * capture_pairs], members[capture_pairs];
    if (p->counts.bytes < sizeof counts || p->picks.bytes < pairs * sizeof *picks ||
        p->items.bytes < 3 * pairs * sizeof *items || p->members.bytes < pairs * sizeof *members)
        return fail(e, "route scratch is too small");

    cudaStream_t stream = p->stream;
    enum cudaStreamCaptureStatus mode;
    cudaError_t result = cudaStreamIsCapturing(stream, &mode);
    if (result != cudaSuccess)
        return fail(e, cudaGetErrorString(result));
    if (mode != cudaStreamCaptureStatusNone)
        return fail(e, "grouped route capture requires direct submission");
    /* A deliberate diagnostic fence. This binary's elapsed times are excluded
     * from the throughput comparison. The production route code is untouched. */
    result = cudaStreamSynchronize(stream);
    if (result == cudaSuccess)
        result = cudaMemcpy(counts, p->counts.data, sizeof counts, cudaMemcpyDeviceToHost);
    if (result != cudaSuccess)
        return fail(e, cudaGetErrorString(result));
    if (counts[2] || counts[0] <= 0 || counts[0] > (int32_t)pairs ||
        counts[1] <= 0 || counts[1] > counts[0])
        return fail(e, "route planner fault or invalid item count");
    const unsigned item_values = 3u * (unsigned)counts[0];
    result = cudaMemcpy(picks, p->picks.data, pairs * sizeof *picks, cudaMemcpyDeviceToHost);
    if (result == cudaSuccess)
        result = cudaMemcpy(items, p->items.data, item_values * sizeof *items, cudaMemcpyDeviceToHost);
    if (result == cudaSuccess)
        result = cudaMemcpy(members, p->members.data, pairs * sizeof *members, cudaMemcpyDeviceToHost);
    if (result != cudaSuccess)
        return fail(e, cudaGetErrorString(result));

    const char *access = capture.forward == 1 && capture.layers == 0 ? "wx" : "a";
    FILE *out = fopen(path, access);
    if (!out)
        return fail(e, "could not open route evidence");
    bool written = fprintf(out, "{\"forward\":%u,\"layer\":%u,\"rows\":%u,\"experts\":%d,\"picks\":",
                           capture.forward, capture.layers, capture.width, counts[1]) >= 0 &&
        integers(out, picks, pairs) && fputs(",\"items\":", out) >= 0 &&
        integers(out, items, item_values) && fputs(",\"members\":", out) >= 0 &&
        integers(out, members, pairs) && fputs("}\n", out) >= 0;
    if (fclose(out) || !written)
        return fail(e, "could not write complete route evidence");
    ++capture.layers;
    return LIE_OK;
}
