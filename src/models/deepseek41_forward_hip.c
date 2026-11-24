/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_forward.h"
#include <hip/hip_runtime_api.h>
#include <stdio.h>

static lie_status hip_failure(lie_error *e, const char *step, hipError_t rc) {
    if (e)
        snprintf(e->message, sizeof(e->message), "DeepSeek V4.1 %s failed with HIP error %d", step, (int)rc);
    return LIE_BACKEND_FAILED;
}

static void notify(void *owner) {
    lie_wake_signal(owner);
}

static bool input(const lie_deepseek41_forward_launch *l, hipStream_t stream) {
    const lie_deepseek41_embed_request r = {.rows = l->request.rows};
    return hipMemcpyAsync(l->embed.tokens.data, l->tokens, (size_t)r.rows * sizeof(*l->tokens),
                          hipMemcpyHostToDevice, stream) == hipSuccess &&
           lie_hip_deepseek41_embed(l->catalog, &r, &l->embed, stream);
}

static bool prepare(const lie_deepseek41_forward_launch *l, const lie_deepseek41_forward_hip *h) {
    const hipStream_t stream = h->stream;
    const lie_deepseek41_session_layer_buffers *b = l->layer;
    if (b->add_engram) {
        const size_t bytes = (size_t)l->request.rows * LIE_DEEPSEEK41_ENGRAM_INPUT * sizeof(float);
        if (hipMemcpyAsync(b->engram.field[LIE_ENGRAM_EMBEDDINGS].data, l->engram_rows, bytes,
                hipMemcpyHostToDevice, stream) != hipSuccess ||
            !lie_hip_deepseek41_engram_stage(&b->engram, l->request.rows, LIE_DEEPSEEK41_RMS_EPSILON,
                h->rocblas, stream))
            return false;
    }
    const lie_deepseek41_router_request r = {l->request.layer, l->request.rows, false};
    const size_t selected = (size_t)r.rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN * sizeof(*l->selected);
    return lie_hip_deepseek41_hc_attention(l->catalog, &l->request, &b->attention, stream) &&
           lie_hip_deepseek41_ffn_prepare(l->catalog, &r, &b->ffn, stream) &&
           lie_hip_deepseek41_ffn_shared(l->catalog, &r, &b->ffn, stream) &&
           hipMemcpyAsync(l->selected, b->ffn.router.selected.data, selected, hipMemcpyDeviceToHost, stream) == hipSuccess;
}

static bool experts(const lie_deepseek41_forward_launch *l, hipStream_t stream) {
    const lie_deepseek41_router_request r = {l->request.layer, l->request.rows, false};
    const lie_deepseek41_ffn_buffers *b = &l->layer->ffn;
    return hipMemcpyAsync(b->routed.slots.data, l->slots, (size_t)l->count * sizeof(*l->slots),
                          hipMemcpyHostToDevice, stream) == hipSuccess &&
           lie_hip_deepseek41_ffn_routed_window(l->catalog, &r, b, l->start, l->count, stream);
}

static bool expand(const lie_deepseek41_forward_launch *l, hipStream_t stream) {
    const lie_deepseek41_router_request r = {l->request.layer, l->request.rows, false};
    return lie_hip_deepseek41_ffn_expand(l->catalog, &r, &l->layer->ffn, stream);
}

static bool readout(const lie_deepseek41_forward_launch *l, hipStream_t stream) {
    const lie_deepseek41_readout_request r = {1u, LIE_DEEPSEEK41_HC_SPLIT};
    return lie_hip_deepseek41_readout(l->catalog, &r, &l->readout, stream) &&
           hipMemcpyAsync(l->logits, l->readout.logits.data, LIE_DEEPSEEK41_VOCABULARY * sizeof(float),
                          hipMemcpyDeviceToHost, stream) == hipSuccess;
}

static lie_status submit(void *context, const lie_deepseek41_forward_launch *l, lie_error *e) {
    const lie_deepseek41_forward_hip *h = context;
    bool ok = false;
    switch (l->stage) {
    case LIE_DS41_INPUT: ok = input(l, h->stream); break;
    case LIE_DS41_LAYER_PREPARE: ok = prepare(l, h); break;
    case LIE_DS41_ROUTED: ok = experts(l, h->stream); break;
    case LIE_DS41_LAYER_EXPAND: ok = expand(l, h->stream); break;
    case LIE_DS41_READOUT: ok = readout(l, h->stream); break;
    }
    if (!ok) {
        if (e)
            snprintf(e->message, sizeof(e->message), "DeepSeek V4.1 enqueue failed at stage %u layer %u",
                     (unsigned)l->stage, l->request.layer);
        return LIE_BACKEND_FAILED;
    }
    hipError_t rc = hipEventRecord(h->event, h->stream);
    if (rc != hipSuccess)
        return hip_failure(e, "event record", rc);
    if (h->notice) {
        rc = hipLaunchHostFunc(h->stream, notify, h->notice);
        if (rc != hipSuccess)
            return hip_failure(e, "completion notification", rc);
    }
    return LIE_OK;
}

static lie_status poll(void *context, bool *done, lie_error *e) {
    const lie_deepseek41_forward_hip *h = context;
    const hipError_t rc = hipEventQuery(h->event);
    if (rc != hipSuccess && rc != hipErrorNotReady)
        return hip_failure(e, "event query", rc);
    *done = rc == hipSuccess;
    return LIE_OK;
}

static lie_status drain(void *context, lie_error *e) {
    const lie_deepseek41_forward_hip *h = context;
    const hipError_t rc = hipStreamSynchronize(h->stream);
    return rc == hipSuccess ? LIE_OK : hip_failure(e, "stream retirement", rc);
}

bool lie_hip_deepseek41_forward_device(lie_deepseek41_forward_hip *h, lie_deepseek41_forward_device *out) {
    if (!h || !h->stream || !h->event || !out)
        return false;
    *out = (lie_deepseek41_forward_device){h, (uintptr_t)h->stream, submit, poll, drain};
    return true;
}
