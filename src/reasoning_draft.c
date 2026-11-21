/* SPDX-License-Identifier: MIT */
#include "reasoning_draft.h"
#include "lie/json_parse.h"
#include <stdlib.h>
#include <string.h>

enum { FRAME_BYTES = 16384, KEY_BYTES = 64, KEYS = 16, GAP_BYTES = 256 };
typedef struct {
    char key[KEY_BYTES];
    size_t bytes;
    lie_json_event_kind kind;
} field;
typedef struct {
    unsigned count, depth;
    field fields[KEYS];
} signature;

struct lie_reasoning_draft {
    char frame[FRAME_BYTES];
    size_t used, depth, gap;
    bool oversize, quoted, escape, line_start, matched, ended;
    signature previous;
};

lie_reasoning_draft *lie_reasoning_draft_create(void) {
    lie_reasoning_draft *s = calloc(1, sizeof(*s));
    if (s) s->line_start = true;
    return s;
}
size_t lie_reasoning_draft_bytes(void) { return sizeof(lie_reasoning_draft); }
bool lie_reasoning_draft_single_step(const lie_reasoning_draft *s) { return s->previous.count != 0; }
bool lie_reasoning_draft_ended(const lie_reasoning_draft *s) { return s->ended; }
bool lie_reasoning_draft_matched(const lie_reasoning_draft *s) { return s->matched; }

static bool collect_field(void *ctx, const lie_json_event *ev) {
    signature *shape = ctx;
    if (ev->kind == LIE_JSON_END_OBJECT || ev->kind == LIE_JSON_END_ARRAY) {
        --shape->depth;
        return true;
    }
    if (shape->depth == 1) {
        if (ev->kind == LIE_JSON_KEY) {
            if (shape->count == KEYS || ev->text_bytes > KEY_BYTES) return false;
            field *f = &shape->fields[shape->count++];
            f->bytes = ev->text_bytes;
            if (f->bytes) memcpy(f->key, ev->text, f->bytes);
        } else {
            shape->fields[shape->count - 1].kind = ev->kind;
        }
    }
    if (ev->kind == LIE_JSON_BEGIN_OBJECT || ev->kind == LIE_JSON_BEGIN_ARRAY) ++shape->depth;
    return true;
}

static bool same_fields(const signature *a, const signature *b) {
    if (!a->count || a->count != b->count) return false;
    for (unsigned i = 0; i < a->count; ++i) {
        const field *f = &a->fields[i];
        unsigned j = 0;
        for (; j < b->count; ++j) {
            const field *other = &b->fields[j];
            if (f->kind == other->kind && f->bytes == other->bytes &&
                !memcmp(f->key, other->key, f->bytes)) break;
        }
        if (j == b->count) return false;
    }
    return true;
}

static void finish(lie_reasoning_draft *s) {
    signature next = {0};
    lie_json_parse_description desc;
    lie_json_parse_description_init(&desc);
    desc.max_input_bytes = FRAME_BYTES;
    desc.max_owned_bytes = 64 * 1024;
    desc.max_work = 1024 * 1024;
    lie_json_sink sink = {&next, collect_field};
    if (s->oversize || s->used < 6 ||
        lie_json_parse_events(s->frame, s->used, &desc, &sink, NULL, NULL) != LIE_JSON_PARSE_OK) {
        s->previous.count = 0;
    } else {
        s->matched = same_fields(&s->previous, &next);
        s->previous = next;
        s->ended = next.count != 0;
    }
    s->gap = 0;
}

void lie_reasoning_draft_token(lie_reasoning_draft *s, const char *bytes, size_t n) {
    /* A match on an earlier token of an already committed burst is stale,
     * even when the next token contains only whitespace. */
    s->ended = s->matched = false;
    for (size_t i = 0; i < n; ++i) {
        char c = bytes[i];
        bool at_start = s->line_start;
        bool indent = c == ' ' || c == '\t';
        bool space = indent || c == '\r' || c == '\n';
        s->line_start = c == '\n' || (at_start && indent);
        if (!s->depth) {
            if (space) {
                if (s->previous.count && ++s->gap > GAP_BYTES) s->previous.count = 0;
                continue;
            }
            s->ended = s->matched = false;
            if (!at_start || c != '{') {
                s->previous.count = 0;
                continue;
            }
            s->used = 0;
            s->oversize = s->quoted = s->escape = false;
        }
        if (s->used < sizeof(s->frame)) s->frame[s->used++] = c;
        else {
            s->oversize = true;
            s->previous.count = 0;
        }
        if (s->quoted) {
            if (s->escape) s->escape = false;
            else if (c == '\\') s->escape = true;
            else if (c == '"') s->quoted = false;
        } else if (c == '"') s->quoted = true;
        else if (c == '{' || c == '[') ++s->depth;
        else if ((c == '}' || c == ']') && --s->depth == 0) finish(s);
    }
}
