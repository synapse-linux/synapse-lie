/* SPDX-License-Identifier: MIT */
#include "sqlite_native_indexer.h"
#include "lie/hip_qwen_attention.h"
#include <hip/hip_runtime_api.h>
#include <stdlib.h>

enum { position = 5367, blocks = (position + 1) / 4, words = (blocks + 31) / 32 };
struct captured {
    float query[4 * 128], scores[blocks];
    uint16_t pooled_keys[blocks * 128];
    uint32_t mask[words];
};
static _Thread_local const lie_qual_activation_trace *active;
static _Thread_local lie_qual_indexer_writer publish;
static _Thread_local void *writer_context;
static _Thread_local bool observed, failed;

bool lie_qual_sqlite_indexer_begin(const lie_qual_activation_trace *trace,
                                  lie_qual_indexer_writer writer, void *context) {
    if (active || !writer || !trace || !trace->initialized || trace->rows ||
        trace->failed || trace->sealed || trace->geometry.layers != 48 ||
        trace->geometry.position != position) return false;
    active = trace;
    publish = writer;
    writer_context = context;
    failed = observed = false;
    return true;
}

bool lie_qual_sqlite_indexer_end(void) {
    bool ok = active && observed && !failed && !active->failed &&
              active->sealed && active->rows == 96;
    active = NULL;
    publish = NULL;
    writer_context = NULL;
    return ok;
}

extern __typeof__(lie_hip_qwen_attention_select) __real_lie_hip_qwen_attention_select;
bool __wrap_lie_hip_qwen_attention_select(const float *q, const void *keys,
        uint32_t *mask, float *scores, uint32_t rows, const uint32_t *start,
        uint32_t offset, uint32_t heads, uint32_t dim, uint32_t ratio,
        uint32_t budget, uint32_t mask_words, uint32_t max_blocks, void *stream) {
    bool native = __real_lie_hip_qwen_attention_select(q, keys, mask, scores, rows,
            start, offset, heads, dim, ratio, budget, mask_words, max_blocks, stream);
    if (!active || active->rows != 94 || failed) return native;

    /* Stage records anchor the layer independently of kernel call counts. */
    if (observed || !native || active->failed || active->sealed ||
        active->seen[46] != (LIE_QUAL_ATTN | LIE_QUAL_FFN) || active->seen[47] ||
        !q || !keys || !mask || !scores || !start || rows != 1 || offset != 0 ||
        heads != 4 || dim != 128 || ratio != 4 || budget != 512 ||
        mask_words < words || max_blocks < blocks) {
        failed = true;
        return native;
    }
    observed = true;
    hipStreamCaptureStatus capture;
    uint32_t actual_pos;
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess ||
        capture != hipStreamCaptureStatusNone || hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpyDtoH(&actual_pos, (void *)start, sizeof(actual_pos)) != hipSuccess ||
        actual_pos != position) {
        failed = true;
        return native;
    }
    struct captured *host = malloc(sizeof(*host));
    /* Synchronous, bounded readbacks. Padding of device allocations is excluded. */
    if (!host ||
        hipMemcpyDtoH(host->query, (void *)q, sizeof(host->query)) != hipSuccess ||
        hipMemcpyDtoH(host->pooled_keys, (void *)keys, sizeof(host->pooled_keys)) != hipSuccess ||
        hipMemcpyDtoH(host->scores, scores, sizeof(host->scores)) != hipSuccess ||
        hipMemcpyDtoH(host->mask, mask, sizeof(host->mask)) != hipSuccess ||
        !publish(writer_context, "qsa-query.f32", host->query, sizeof(host->query)) ||
        !publish(writer_context, "qsa-pooled-keys.f16", host->pooled_keys, sizeof(host->pooled_keys)) ||
        !publish(writer_context, "qsa-block-scores.f32", host->scores, sizeof(host->scores)) ||
        !publish(writer_context, "qsa-block-mask.u32", host->mask, sizeof(host->mask)))
        failed = true;
    free(host);
    return native;
}
