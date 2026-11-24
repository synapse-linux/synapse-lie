/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_forward.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_deepseek41_forward {
    lie_deepseek41_forward_config config;
    lie_deepseek41_frontier *frontier;
    lie_deepseek41_engram_history history;
    lie_row_ticket ticket[LIE_DEEPSEEK41_ENGRAM_COUNT];
    bool reading[LIE_DEEPSEEK41_ENGRAM_COUNT];
    lie_deepseek41_forward_stage stage;
    lie_deepseek41_attention_layer_request request;
    lie_deepseek41_session_layer_buffers layer;
    uint64_t serial;
    uint32_t routed, submitted;
    bool pending, device_done, ready, cancel, failed, mutated, complete, finished;
    int32_t *tokens, *selected;
    uint32_t *row_ids, *keys;
    float *rows[LIE_DEEPSEEK41_ENGRAM_COUNT], *logits;
    lie_deepseek41_routed_slot *slots;
};

static lie_status fail(lie_error *e, lie_status status, const char *message) {
    if (e)
        snprintf(e->message, sizeof(e->message), "%s", message);
    return status;
}

void lie_deepseek41_frontier_init(lie_deepseek41_frontier *f) {
    if (f) {
        *f = (lie_deepseek41_frontier){.usable = true};
        lie_deepseek41_engram_history_reset(&f->history);
    }
}

static void *part(uintptr_t base, size_t *cursor, size_t bytes) {
    void *p = (void *)(base + *cursor);
    const size_t mask = _Alignof(max_align_t) - 1u;
    *cursor += (bytes + mask) & ~mask;
    return p;
}

static size_t host_layout(uint32_t rows, uint32_t routes, uintptr_t base, lie_deepseek41_forward *o) {
    size_t cursor = 0;
    const size_t count = (size_t)rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    const size_t lookups = (size_t)rows * LIE_DEEPSEEK41_ENGRAM_COLUMNS;
    o->tokens = part(base, &cursor, (size_t)rows * sizeof(*o->tokens));
    o->selected = part(base, &cursor, count * sizeof(*o->selected));
    o->keys = part(base, &cursor, count * sizeof(*o->keys));
    o->row_ids = part(base, &cursor, lookups * LIE_DEEPSEEK41_ENGRAM_COUNT * sizeof(*o->row_ids));
    for (size_t table = 0; table < LIE_DEEPSEEK41_ENGRAM_COUNT; ++table)
        o->rows[table] = part(base, &cursor, lookups * LIE_DEEPSEEK41_ENGRAM_WIDTH * sizeof(float));
    o->logits = part(base, &cursor, LIE_DEEPSEEK41_VOCABULARY * sizeof(*o->logits));
    o->slots = part(base, &cursor, (size_t)routes * sizeof(*o->slots));
    return cursor;
}

size_t lie_deepseek41_forward_host_bytes(uint32_t rows, uint32_t routes) {
    if (!rows || rows > 8192u || !routes || routes > rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN)
        return 0u;
    lie_deepseek41_forward shape;
    return host_layout(rows, routes, 0u, &shape);
}

lie_status lie_deepseek41_forward_begin(const lie_deepseek41_forward_config *c, lie_deepseek41_frontier *f,
    const int32_t *tokens, uint32_t rows, bool prefill, void *host, size_t host_bytes,
    lie_deepseek41_forward **out, lie_error *e) {
    if (!c || !c->catalog || !c->layout || !c->engram || !c->model_domain || !f || !f->usable || f->busy ||
        !out || *out || !tokens || !rows || rows > 8192u || (!prefill && rows != 1u) || rows > c->layout->max_rows ||
        f->position >= c->layout->context || rows > c->layout->context - f->position || !c->layout->routed_capacity ||
        !c->device.queue || !c->device.submit || !c->device.poll || !c->device.drain ||
        !host || (uintptr_t)host % _Alignof(max_align_t))
        return fail(e, LIE_INVALID, "Invalid DeepSeek V4.1 forward arguments");
    for (uint32_t i = 0; i < rows; ++i)
        if ((uint32_t)tokens[i] >= LIE_DEEPSEEK41_VOCABULARY)
            return fail(e, LIE_INVALID, "DeepSeek V4.1 physical token is outside the vocabulary");
    const uint32_t all = rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    const uint32_t routes = c->layout->routed_capacity < all ? c->layout->routed_capacity : all;
    const size_t bytes = lie_deepseek41_forward_host_bytes(rows, routes);
    if (!bytes || host_bytes < bytes || (uintptr_t)host > UINTPTR_MAX - bytes)
        return fail(e, LIE_BUFFER_SMALL, "DeepSeek V4.1 forward host arena is too small");
    lie_deepseek41_forward *o = calloc(1, sizeof(*o));
    if (!o)
        return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 forward state");
    o->config = *c;
    o->frontier = f;
    o->history = f->history;
    o->serial = 1u;
    o->request = (lie_deepseek41_attention_layer_request){
        0u, c->layout->context, f->position, rows, LIE_DEEPSEEK41_HEADS, prefill
    };
    host_layout(rows, routes, (uintptr_t)host, o);
    memmove(o->tokens, tokens, (size_t)rows * sizeof(*tokens));
    f->busy = true;
    *out = o;
    return LIE_OK;
}

static uint32_t route_count(const lie_deepseek41_forward *o) {
    return o->request.rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
}

lie_status lie_deepseek41_forward_next(const lie_deepseek41_forward *o, lie_region_region *r, lie_error *e) {
    if (!o || !r || o->pending || o->failed)
        return fail(e, LIE_INVALID, "DeepSeek V4.1 forward region is unavailable");
    if (o->cancel)
        return LIE_CANCELLED;
    const bool routed = o->stage == LIE_DS41_ROUTED;
    const uint32_t next = o->stage == LIE_DS41_LAYER_EXPAND ?
        (o->request.layer + 1u == LIE_DEEPSEEK41_LAYERS ? LIE_DS41_READOUT : LIE_DS41_LAYER_PREPARE) :
        (uint32_t)o->stage + 1u;
    *r = (lie_region_region){
        .serial = o->serial, .complete = o->complete, .keys = routed ? o->keys : NULL,
        .count = routed ? route_count(o) : 0u, .consumer_queue = o->complete ? 0u : o->config.device.queue,
        .current_stage = (uint32_t)o->stage, .next_stage = o->complete ? 0u : next
    };
    return LIE_OK;
}

static lie_row_reader *reader(lie_deepseek41_forward *o, uint32_t t) {
    return lie_deepseek41_engram_reader(o->config.engram, t);
}

static lie_status start_rows(lie_deepseek41_forward *o, lie_error *e) {
    const size_t lookups = (size_t)o->request.rows * LIE_DEEPSEEK41_ENGRAM_COLUMNS;
    lie_status status = lie_deepseek41_engram_rows(o->config.engram, &o->history, (const uint32_t *)o->tokens,
        NULL, o->request.rows, o->row_ids, lookups * LIE_DEEPSEEK41_ENGRAM_COUNT);
    if (status != LIE_OK)
        return fail(e, status, "DeepSeek V4.1 Engram row selection failed");
    for (uint32_t t = 0; t < LIE_DEEPSEEK41_ENGRAM_COUNT; ++t) {
        if (lie_row_reader_submit(reader(o, t), o->row_ids + t * lookups, lookups, o->rows[t],
                lookups * LIE_DEEPSEEK41_ENGRAM_WIDTH, LIE_ROW_DEMAND, o->serial, &o->ticket[t]) != LIE_ROW_OK)
            return fail(e, LIE_BACKEND_FAILED, "DeepSeek V4.1 Engram row request was refused");
        o->reading[t] = true;
    }
    return LIE_OK;
}

static lie_status resolve(lie_deepseek41_forward *o, uint32_t first, uint32_t count, const lie_expert_view *view,
    lie_deepseek41_forward_launch *launch, lie_error *e) {
    const lie_deepseek41_forward_config *c = &o->config;
    switch (o->stage) {
    case LIE_DS41_INPUT:
        if (!lie_deepseek41_session_embed_bind(c->catalog, c->layout, &c->arenas, o->request.rows, &launch->embed))
            return fail(e, LIE_INVALID, "DeepSeek V4.1 embedding could not bind");
        return start_rows(o, e);
    case LIE_DS41_LAYER_PREPARE:
        if (!lie_deepseek41_session_layer_bind(c->catalog, c->layout, &c->arenas, &o->request, false, &o->layer))
            return fail(e, LIE_INVALID, "DeepSeek V4.1 layer could not bind");
        if (o->layer.add_engram)
            launch->engram_rows = o->rows[o->request.layer == c->catalog->config.engram_layers[0] ? 0u : 1u];
        o->mutated = true;
        return LIE_OK;
    case LIE_DS41_ROUTED:
        return lie_deepseek41_routed_slots_bind(c->catalog, c->model_domain, o->request.layer, o->keys + first,
            count, view, c->expert_arena_bytes, o->slots, o->layer.ffn.routed_capacity, e);
    case LIE_DS41_LAYER_EXPAND:
        return LIE_OK;
    case LIE_DS41_READOUT:
        if (!lie_deepseek41_session_readout_bind(c->catalog, c->layout, &c->arenas,
                o->request.rows - 1u, 1u, &launch->readout))
            return fail(e, LIE_INVALID, "DeepSeek V4.1 readout could not bind");
        return LIE_OK;
    }
    return fail(e, LIE_INVALID, "Invalid DeepSeek V4.1 forward stage");
}

lie_status lie_deepseek41_forward_submit(lie_deepseek41_forward *o, uint64_t serial, uint32_t start,
    uint32_t count, const lie_expert_view *view, lie_error *e) {
    if (!o || serial != o->serial || o->pending || o->complete || o->failed)
        return fail(e, LIE_INVALID, "DeepSeek V4.1 forward submission is out of sequence");
    if (o->cancel)
        return LIE_CANCELLED;
    if (o->stage == LIE_DS41_ROUTED) {
        if (start != o->routed || !count || count > route_count(o) - start ||
            count > o->layer.ffn.routed_capacity || !view)
            return fail(e, LIE_INVALID, "DeepSeek V4.1 expert window is out of sequence");
    } else if (start || count || view) {
        return fail(e, LIE_INVALID, "Unexpected DeepSeek V4.1 expert window");
    }
    lie_deepseek41_forward_launch launch = {
        .stage = o->stage, .catalog = o->config.catalog, .layer = &o->layer, .request = o->request,
        .start = start, .count = count, .tokens = o->tokens, .slots = o->slots,
        .selected = o->selected, .logits = o->logits
    };
    o->pending = true;
    o->ready = o->device_done = false;
    o->submitted = count;
    lie_status status = resolve(o, start, count, view, &launch, e);
    if (status == LIE_OK)
        status = o->config.device.submit(o->config.device.context, &launch, e);
    o->failed = status != LIE_OK;
    return status;
}

static bool matches_flight(const lie_deepseek41_forward *o, uint64_t serial, uint32_t start) {
    return o && o->pending && o->serial == serial && start == (o->stage == LIE_DS41_ROUTED ? o->routed : 0u);
}

static lie_status collect_rows(lie_deepseek41_forward *o, bool *ready, lie_error *e) {
    *ready = true;
    const size_t expected = (size_t)o->request.rows * LIE_DEEPSEEK41_ENGRAM_COLUMNS;
    for (uint32_t t = 0; t < LIE_DEEPSEEK41_ENGRAM_COUNT; ++t) {
        if (!o->reading[t])
            continue;
        lie_row_completion result;
        const lie_row_status collected = lie_row_reader_collect(reader(o, t), o->ticket[t], &result);
        if (collected == LIE_ROW_PENDING) {
            *ready = false;
            continue;
        }
        if (collected != LIE_ROW_OK)
            return fail(e, LIE_BACKEND_FAILED, "DeepSeek V4.1 Engram ticket could not be collected");
        o->reading[t] = false;
        if (result.status != LIE_ROW_OK || result.tag != o->serial || result.rows != expected ||
            result.elements != expected * LIE_DEEPSEEK41_ENGRAM_WIDTH)
            return fail(e, LIE_BACKEND_FAILED, "DeepSeek V4.1 Engram row read failed");
    }
    return LIE_OK;
}

lie_status lie_deepseek41_forward_poll(lie_deepseek41_forward *o, uint64_t serial, uint32_t start,
    bool *done, lie_error *e) {
    if (!matches_flight(o, serial, start) || !done)
        return fail(e, LIE_INVALID, "DeepSeek V4.1 forward poll is out of sequence");
    if (o->failed)
        return fail(e, LIE_BACKEND_FAILED, "DeepSeek V4.1 failed submission must be drained");
    lie_status status = LIE_OK;
    if (!o->device_done)
        status = o->config.device.poll(o->config.device.context, &o->device_done, e);
    bool rows_ready = true;
    if (status == LIE_OK && o->stage == LIE_DS41_INPUT)
        status = collect_rows(o, &rows_ready, e);
    if (status != LIE_OK) {
        o->failed = true;
        return status;
    }
    o->ready = o->device_done && rows_ready;
    *done = o->ready;
    return LIE_OK;
}

lie_status lie_deepseek41_forward_advance(lie_deepseek41_forward *o, uint64_t serial,
    uint32_t start, uint32_t count, lie_error *e) {
    if (!matches_flight(o, serial, start) || !o->ready || o->failed || o->submitted != count)
        return fail(e, LIE_INVALID, "DeepSeek V4.1 forward advance is out of sequence");
    o->pending = false;
    if (o->cancel)
        return LIE_CANCELLED;
    switch (o->stage) {
    case LIE_DS41_INPUT:
        o->stage = LIE_DS41_LAYER_PREPARE;
        break;
    case LIE_DS41_LAYER_PREPARE:
        for (uint32_t row = 0; row < o->request.rows; ++row) {
            const uint32_t at = row * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
            lie_status status = lie_deepseek41_route_keys(&o->config.catalog->config, o->request.layer,
                (const uint32_t *)(o->selected + at), LIE_DEEPSEEK41_EXPERTS_PER_TOKEN,
                o->keys + at, LIE_DEEPSEEK41_EXPERTS_PER_TOKEN, e);
            if (status != LIE_OK) {
                o->failed = true;
                return status;
            }
        }
        o->routed = 0u;
        o->stage = LIE_DS41_ROUTED;
        break;
    case LIE_DS41_ROUTED:
        o->routed += count;
        if (o->routed < route_count(o))
            return LIE_OK;
        o->stage = LIE_DS41_LAYER_EXPAND;
        break;
    case LIE_DS41_LAYER_EXPAND:
        o->request.layer += 1u;
        o->stage = o->request.layer == LIE_DEEPSEEK41_LAYERS ? LIE_DS41_READOUT : LIE_DS41_LAYER_PREPARE;
        break;
    case LIE_DS41_READOUT:
        o->complete = true;
        break;
    }
    ++o->serial;
    return LIE_OK;
}

lie_status lie_deepseek41_forward_finish(lie_deepseek41_forward *o, const float **logits, lie_error *e) {
    if (!o || !logits || !o->complete || o->failed || o->pending || o->finished)
        return fail(e, LIE_INVALID, "DeepSeek V4.1 forward is incomplete");
    if (o->cancel)
        return LIE_CANCELLED;
    o->frontier->position = o->request.start + o->request.rows;
    o->frontier->history = o->history;
    o->finished = true;
    *logits = o->logits;
    return LIE_OK;
}

void lie_deepseek41_forward_cancel(lie_deepseek41_forward *o) {
    if (o && !o->finished)
        o->cancel = true;
}

lie_status lie_deepseek41_forward_drain(lie_deepseek41_forward *o, lie_error *e) {
    if (!o)
        return fail(e, LIE_INVALID, "Missing DeepSeek V4.1 forward");
    lie_deepseek41_forward_cancel(o);
    const lie_status status = o->config.device.drain(o->config.device.context, e);
    if (status != LIE_OK)
        return status;
    for (uint32_t t = 0; t < LIE_DEEPSEEK41_ENGRAM_COUNT; ++t) {
        if (!o->reading[t])
            continue;
        lie_row_completion result;
        lie_row_reader *r = reader(o, t);
        if (lie_row_reader_cancel(r, o->ticket[t]) != LIE_ROW_OK ||
            lie_row_reader_wait(r, o->ticket[t], &result) != LIE_ROW_OK)
            return fail(e, LIE_BACKEND_FAILED, "DeepSeek V4.1 Engram ticket could not be retired");
        o->reading[t] = false;
    }
    o->pending = false;
    return LIE_OK;
}

lie_status lie_deepseek41_forward_close(lie_deepseek41_forward **ptr, lie_error *e) {
    if (!ptr || !*ptr)
        return LIE_OK;
    lie_deepseek41_forward *o = *ptr;
    if (o->pending)
        return fail(e, LIE_INVALID, "DeepSeek V4.1 forward still owns a live submission");
    if (o->mutated && !o->finished)
        o->frontier->usable = false;
    o->frontier->busy = false;
    free(o);
    *ptr = NULL;
    return LIE_OK;
}
