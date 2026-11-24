/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_FORWARD_H
#define LIE_DEEPSEEK41_FORWARD_H
#include "lie/deepseek41_session_layout.h"
#include "lie/wake.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lie_deepseek41_forward lie_deepseek41_forward;
typedef struct {
    uint32_t position;
    lie_deepseek41_engram_history history;
    bool usable, busy;
} lie_deepseek41_frontier;
void lie_deepseek41_frontier_init(lie_deepseek41_frontier *);

typedef enum {
    LIE_DS41_INPUT, LIE_DS41_LAYER_PREPARE, LIE_DS41_ROUTED, LIE_DS41_LAYER_EXPAND, LIE_DS41_READOUT
} lie_deepseek41_forward_stage;

/* Resolved launch borrowed only during submit. Device input/output storage
 * and every host transfer span stay live until retirement. */
typedef struct {
    lie_deepseek41_forward_stage stage;
    const lie_deepseek41_gguf_catalog *catalog;
    const lie_deepseek41_session_layer_buffers *layer;
    lie_deepseek41_attention_layer_request request;
    lie_deepseek41_embed_buffers embed;
    lie_deepseek41_readout_buffers readout;
    uint32_t start, count;
    const int32_t *tokens;
    const float *engram_rows;
    const lie_deepseek41_routed_slot *slots;
    int32_t *selected;
    float *logits;
} lie_deepseek41_forward_launch;

typedef struct {
    void *context;
    uintptr_t queue;
    lie_status (*submit)(void *, const lie_deepseek41_forward_launch *, lie_error *);
    lie_status (*poll)(void *, bool *, lie_error *);
    lie_status (*drain)(void *, lie_error *);
} lie_deepseek41_forward_device;

typedef struct {
    const lie_deepseek41_gguf_catalog *catalog;
    const lie_deepseek41_session_layout *layout;
    lie_deepseek41_session_arenas arenas;
    const lie_deepseek41_engram *engram;
    uint64_t model_domain;
    uint64_t expert_arena_bytes[LIE_DEEPSEEK41_EXPERT_PARTS];
    lie_deepseek41_forward_device device;
} lie_deepseek41_forward_config;

/* One text chunk on one sequence, with logits for the final physical row.
 * The caller owns all buffers and the cache and drives the common region
 * protocol. HIP transfer storage must be pinned and suitably aligned.
 * Begin copies tokens to host scratch. It performs no device work. */
size_t lie_deepseek41_forward_host_bytes(uint32_t max_rows, uint32_t routes);
lie_status lie_deepseek41_forward_begin(const lie_deepseek41_forward_config *, lie_deepseek41_frontier *,
    const int32_t *tokens, uint32_t rows, bool prefill, void *host, size_t host_bytes, lie_deepseek41_forward **,
    lie_error *);
lie_status lie_deepseek41_forward_next(const lie_deepseek41_forward *, lie_region_region *, lie_error *);
lie_status lie_deepseek41_forward_submit(lie_deepseek41_forward *, uint64_t serial, uint32_t start, uint32_t count,
    const lie_expert_view *, lie_error *);
lie_status lie_deepseek41_forward_poll(lie_deepseek41_forward *, uint64_t serial, uint32_t start, bool *, lie_error *);
/* Call after both numerical completion and cache consumer retirement. */
lie_status lie_deepseek41_forward_advance(lie_deepseek41_forward *, uint64_t serial, uint32_t start, uint32_t count,
    lie_error *);
/* Commits the KV frontier and Engram history. Logits borrow the host arena. */
lie_status lie_deepseek41_forward_finish(lie_deepseek41_forward *, const float **logits, lie_error *);
void lie_deepseek41_forward_cancel(lie_deepseek41_forward *);
/* Explicit failure fence. Any loan is still owned by the caller. */
lie_status lie_deepseek41_forward_drain(lie_deepseek41_forward *, lie_error *);
/* Rejects outstanding work. A discarded chunk that may have mutated
 * KV poisons the sequence until reset by the owning provider. */
lie_status lie_deepseek41_forward_close(lie_deepseek41_forward **, lie_error *);

typedef struct {
    void *stream, *event, *rocblas;
    lie_wake *notice;
} lie_deepseek41_forward_hip;
/* Borrows a non-default stream, event and optional notice until a stream fence
 * at provider shutdown. The event can finish before its wake callback runs.
 * The caller also watches both Engram reader FDs. */
bool lie_hip_deepseek41_forward_device(lie_deepseek41_forward_hip *, lie_deepseek41_forward_device *);
#ifdef __cplusplus
}
#endif
#endif
