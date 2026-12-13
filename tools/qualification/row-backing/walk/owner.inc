/* SPDX-License-Identifier: MIT */
/* Linked only into the private four-increment benchmark. Record each actual
 * decode graph on its own stream. Do not insert waits or events on capture.
 * Device intervals overlap the host counters and cannot be added to them. */
#include "lie/inference.h"
#include "lie/row_backing.h"
#include "lie/row_reader.h"
#include <math.h>

typedef struct {
    uint32_t position, emitted;
    uint64_t reserved, drafted, accepted, graph_ns;
    unsigned timed, skipped, streams;
} result;
static result executions[512];
static _Thread_local struct {
    hipEvent_t begin[16], end[16];
    hipStream_t stream;
    unsigned count;
} window;

lie_backing_status __real_lie_backing_open(const lie_backing_options *, lie_backing_result *);
lie_backing_status __wrap_lie_backing_open(const lie_backing_options *o, lie_backing_result *out) {
    lie_backing_options request = *o;
    request.allow_create = false;
    return __real_lie_backing_open(&request, out);
}

lie_row_status __real_lie_row_reader_wait(lie_row_reader *, lie_row_ticket, lie_row_completion *);
lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *r, lie_row_ticket id, lie_row_completion *c) {
    uint64_t t = g01_reader_begin();
    lie_row_status s = __real_lie_row_reader_wait(r, id, c);
    g01_reader_end(t);
    return s;
}

static void event_ok(hipError_t code) {
    if (code != hipSuccess) {
        fprintf(stderr, "G01_EVENT_ERROR %d\n", (int)code);
        abort();
    }
}

hipError_t __real_hipGraphLaunch(hipGraphExec_t, hipStream_t);
hipError_t __wrap_hipGraphLaunch(hipGraphExec_t graph, hipStream_t stream) {
    if (!current || depth) return __real_hipGraphLaunch(graph, stream);
    uint64_t t = enter();
    result *r = &executions[used-1];
    unsigned i = window.count;
    hipStreamCaptureStatus capture;
    event_ok(hipStreamIsCapturing(stream, &capture));
    bool record = i < 16 && capture == hipStreamCaptureStatusNone;
    if (record) {
        if (!i) { window.stream = stream; r->streams = 1; }
        if (window.stream != stream) r->streams = 2;
        event_ok(hipEventCreate(&window.begin[i]));
        event_ok(hipEventCreate(&window.end[i]));
        event_ok(hipEventRecord(window.begin[i], stream));
    } else ++r->skipped;
    hipError_t rc = __real_hipGraphLaunch(graph, stream);
    if (record) {
        event_ok(hipEventRecord(window.end[i], stream));
        ++window.count;
    }
    leave(GRAPH_LAUNCH, t);
    return rc;
}

lie_status __real_lie_inference_run(lie_inference_batch *, lie_error *);
lie_status __wrap_lie_inference_run(lie_inference_batch *batch, lie_error *error) {
    if (batch->selected != 1 || window.count) abort();
    lie_inference_row *row = NULL;
    for (size_t j=0; j<batch->count; ++j)
        if (batch->rows[j].selected) row = batch->rows+j;
    if (!row) abort();
    uint32_t before = row->position;
    uint64_t reserved = row->reservation.tokens;
    g01_decode_start(1);
    lie_status status = __real_lie_inference_run(batch, error);
    g01_decode_end();
    result *r = &executions[used-1];
    r->position = before;
    r->reserved = reserved;
    r->emitted = row->burst.emitted;
    r->drafted = row->burst.drafted;
    r->accepted = row->burst.accepted;
    for (unsigned i=0; i<window.count; ++i) {
        hipError_t query = hipEventQuery(window.end[i]);
        if (query == hipErrorNotReady) ++r->skipped;
        else {
            float ms = 0;
            event_ok(query);
            event_ok(hipEventElapsedTime(&ms, window.begin[i], window.end[i]));
            if (!isfinite(ms) || ms < 0 || ms > 150000) abort();
            r->graph_ns += (uint64_t)((double)ms * 1000000.0 + 0.5);
            ++r->timed;
        }
        event_ok(hipEventDestroy(window.end[i]));
        event_ok(hipEventDestroy(window.begin[i]));
    }
    window.count = 0;
    return status;
}

int __real_main(int, char **);
int __wrap_main(int argc, char **argv) {
    int code = __real_main(argc, argv);
    g01_decode_report();
    for (size_t i=0; i<used; ++i) {
        const result *r = executions+i;
        fprintf(stderr, "G01_GRAPH [%zu,%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%u,%u,%u,%" PRIu64 "]\n", i, r->position, r->emitted, r->reserved,
                r->drafted, r->accepted, r->timed, r->skipped, r->streams, r->graph_ns);
    }
    return code;
}
