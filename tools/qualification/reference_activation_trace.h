/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_REFERENCE_ACTIVATION_TRACE_H
#define LIE_QUAL_REFERENCE_ACTIVATION_TRACE_H
#include "activation_frontier_trace.h"
#include "ggml-backend.h"
#ifdef LIE_QUAL_GDN_BOUNDARY
#include "reference_gdn_boundary.h"
#endif

/* Bound to the independently fetched qwen4exp graph at 3691444dfbfe3e18.
 * Selected endpoints: ordinary projected attention and completed HC residual.
 * This adapter reads completed device bytes; it never evaluates a CPU graph. */
typedef struct {
    uint32_t layer;
    enum lie_qual_activation_component component;
    size_t offset, bytes;
} lie_qual_reference_slice;
enum lie_qual_reference_selection { LIE_QUAL_IGNORE, LIE_QUAL_SELECT, LIE_QUAL_INVALID };
enum lie_qual_reference_selection lie_qual_reference_activation_slice(
    const struct ggml_tensor *, const lie_qual_activation_geometry *, uint64_t batch_rows,
    lie_qual_reference_slice *);
typedef struct {
    uint32_t reason, endpoint, dtype;
    int64_t shape[4];
    uint64_t strides[4];
    bool canonical_name;
} lie_qual_reference_trace_failure;
enum {
    LIE_QUAL_TRACE_BAD_SLICE=1, LIE_QUAL_TRACE_BAD_BUFFER, LIE_QUAL_TRACE_WRITE_FAILED
};
typedef struct {
    lie_qual_activation_trace *sink;
    float *row;
    size_t row_bytes;
    uint64_t batch_rows;
    bool active, failed;
    lie_qual_reference_trace_failure failure;
#ifdef LIE_QUAL_GDN_BOUNDARY
    lie_qual_gdn_boundary boundary;
#endif
} lie_qual_reference_trace;
bool lie_qual_reference_trace_init(lie_qual_reference_trace *, lie_qual_activation_trace *);
/* Absolute token position and current graph row count are separate. The
 * selected token must be the batch tail; never index by total prefix length. */
bool lie_qual_reference_trace_batch(lie_qual_reference_trace *, uint64_t start, uint64_t count);
void lie_qual_reference_trace_destroy(lie_qual_reference_trace *);
bool lie_qual_reference_trace_callback(struct ggml_tensor *, bool ask, void *);
#endif
