/* SPDX-License-Identifier: MIT */
/* One diagnostic owner. CUPTI worker callbacks are independent of the owner.
 * The decoded row after 133120 is the first actual AR forward at that depth.
 * No benchmark rates from this process are eligible for publication. */
#include "lie/cuda_qwen4exp_runtime.h"
#include "qwen4exp_workspace_bind_internal.h"
#include <cuda_runtime_api.h>
#include <cupti.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static atomic_uint frontier;
static atomic_uint activity_count;
static atomic_uint errors;
static int registered;

static void observe(CUptiResult rc, const char *what) {
    if (rc == CUPTI_SUCCESS) return;
    atomic_fetch_add(&errors, 1);
    fprintf(stderr, "QSA_ERROR %s %d\n", what, (int)rc);
}

static void CUPTIAPI allocate_buffer(uint8_t **buffer, size_t *size, size_t *limit) {
    *limit = 0;
    *size = 4u * 1024u * 1024u;
    *buffer = malloc(*size);
    if (!*buffer) abort();
}

static void CUPTIAPI consume_buffer(CUcontext context, uint32_t stream, uint8_t *buffer,
                                     size_t size, size_t valid) {
    (void)size;
    CUpti_Activity *record = NULL;
    while (valid) {
        CUptiResult rc = cuptiActivityGetNextRecord(buffer, valid, &record);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (rc != CUPTI_SUCCESS) { observe(rc, "read"); break; }
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        const CUpti_ActivityKernel10 *k = (const CUpti_ActivityKernel10 *)record;
        unsigned position = atomic_load(&frontier);
        if (!position || !k->name || !k->start || k->end <= k->start) {
            atomic_fetch_add(&errors, 1);
            continue;
        }
        atomic_fetch_add(&activity_count, 1);
        if (strstr(k->name, "scores") || strstr(k->name, "score_query_fullwarp") ||
            strstr(k->name, "small") || strstr(k->name, "tiled") ||
            strstr(k->name, "refine_select") || strstr(k->name, "compact_candidates") ||
            strstr(k->name, "rescore_candidates"))
            fprintf(stderr, "QSA_KERNEL %u %u %u %u %u %" PRIu64 " %" PRIu64 " %s\n",
                    position, (unsigned)k->deviceId, (unsigned)k->gridX, (unsigned)k->gridY,
                    (unsigned)k->blockX, (uint64_t)k->start, (uint64_t)k->end, k->name);
    }
    size_t dropped = 0;
    observe(cuptiActivityGetNumDroppedRecords(context, stream, &dropped), "dropped");
    if (dropped) {
        atomic_fetch_add(&errors, 1);
        fprintf(stderr, "QSA_ERROR dropped %zu\n", dropped);
    }
    free(buffer);
}

lie_status __real_lie_qwen4exp_workspace_decoder_bind_staged(
    const lie_cuda_qwen4exp_decoder_args *, lie_cuda_qwen4exp_hc_readout_args *,
    lie_cuda_qwen4exp_ple_args *, const lie_cuda_qwen4exp_workspace *,
    const lie_cuda_qwen4exp_workspace_layout *, lie_qwen4exp_workspace_bind_stage *,
    uint32_t, lie_error *);
lie_status __wrap_lie_qwen4exp_workspace_decoder_bind_staged(
    const lie_cuda_qwen4exp_decoder_args *decoder, lie_cuda_qwen4exp_hc_readout_args *head,
    lie_cuda_qwen4exp_ple_args *ple, const lie_cuda_qwen4exp_workspace *workspace,
    const lie_cuda_qwen4exp_workspace_layout *layout, lie_qwen4exp_workspace_bind_stage *stage,
    uint32_t count, lie_error *error) {
    lie_status status = __real_lie_qwen4exp_workspace_decoder_bind_staged(
        decoder, head, ple, workspace, layout, stage, count, error);
    if (status != LIE_OK) return status;
    unsigned first = 0, layers = 0;
    uint64_t score_bytes = 0;
    for (unsigned i = 0; i < decoder->layer_count; ++i) {
        const lie_cuda_qwen4exp_decoder_layer *l = &decoder->layers[i];
        if (l->kind != LIE_QWEN4EXP_QSA_ATTENTION) continue;
        const lie_cuda_qwen4exp_attention_args *a = &l->operation.attention->attention;
        if (layers && (first != a->qsa_prefill_variants || score_bytes != a->index.scores.bytes))
            atomic_fetch_add(&errors, 1);
        first = a->qsa_prefill_variants;
        score_bytes = a->index.scores.bytes;
        ++layers;
    }
    fprintf(stderr, "QSA_BIND %u %s %u %u %u %" PRIu64 " %" PRIu64 "\n",
            atomic_load(&frontier), decoder->mode == LIE_CUDA_QMM_PREFILL ? "pp" : "tg",
            decoder->rows, layers, first, score_bytes, layout->total_bytes);
    return status;
}

lie_status __real_lie_cuda_qwen4exp_runtime_begin_slot_window(lie_cuda_qwen4exp_runtime *,
    uint32_t, const int32_t *, uint32_t, uint32_t, uint32_t, lie_error *);
lie_status __wrap_lie_cuda_qwen4exp_runtime_begin_slot_window(lie_cuda_qwen4exp_runtime *r,
    uint32_t slot, const int32_t *ids, uint32_t rows, uint32_t mode, uint32_t logits, lie_error *e) {
    lie_cuda_qwen_state_status state = {0};
    lie_cuda_qwen_cache_status cache = {0};
    if (lie_cuda_qwen4exp_runtime_slot_snapshot(r, slot, &state, &cache, e) != LIE_OK ||
        atomic_load(&frontier)) abort();
    unsigned end = state.position + rows;
    if ((mode == LIE_CUDA_QMM_PREFILL && (end == 65536 || end == 131072 || end == 133120)) ||
        (mode == LIE_CUDA_QMM_DECODE && end == 133121)) {
        if (!registered) {
            observe(cuptiActivityRegisterCallbacks(allocate_buffer, consume_buffer), "register");
            registered = 1;
        }
        atomic_store(&activity_count, 0);
        atomic_store(&frontier, end);
        observe(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "enable");
    }
    return __real_lie_cuda_qwen4exp_runtime_begin_slot_window(r, slot, ids, rows, mode, logits, e);
}

lie_status __real_lie_cuda_qwen4exp_runtime_advance(lie_cuda_qwen4exp_runtime *, uint32_t *, lie_error *);
lie_status __wrap_lie_cuda_qwen4exp_runtime_advance(lie_cuda_qwen4exp_runtime *r, uint32_t *ready, lie_error *e) {
    lie_status status = __real_lie_cuda_qwen4exp_runtime_advance(r, ready, e);
    unsigned end = atomic_load(&frontier);
    if (status == LIE_OK && *ready && end) {
        observe(cuptiActivityFlushAll(0), "flush");
        observe(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "disable");
        observe(cuptiActivityFlushAll(0), "drain");
        lie_cuda_qwen4exp_runtime_status view = {0};
        size_t available = 0, total = 0;
        if (lie_cuda_qwen4exp_runtime_snapshot(r, &view, e) != LIE_OK ||
            cudaMemGetInfo(&available, &total) != cudaSuccess) abort();
        fprintf(stderr, "QSA_DONE %u %u %u %u %u %u %" PRIu64 " %" PRIu64 " %zu %zu\n",
                end, view.state.position, view.state_slots, view.active_slot,
                atomic_load(&activity_count), atomic_load(&errors),
                view.workspace_bytes, view.ple_scratch_bytes, available, total);
        atomic_store(&frontier, 0);
    }
    return status;
}
