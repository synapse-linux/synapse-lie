/* SPDX-License-Identifier: MIT */
/* Private C17 byte-preparation/ownership fixtures, never CPU model forward.
 * The original metadata addresses a private sparse file; only one invented
 * marker row is allocated. No checkpoint payload is read or synthesized. */
#define _GNU_SOURCE 1
#include "qwen-row-retention-fixture.h"
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { WIDTH = 160, CHUNK = 2048, HEADS = 16, GUARD = 8 };
#if defined(LIE_QWEN_ROW_RETENTION_CAPACITY128K) && LIE_QWEN_ROW_RETENTION_CAPACITY128K
enum { CONTEXT = 131201, AUTOMATIC = 1 };
#else
enum { CONTEXT = 262273, AUTOMATIC = 0 };
#endif
static const uint64_t table_rows = UINT64_C(320001536), row_cut = UINT64_C(160000374);
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static bool held, entered;
static atomic_bool broken;
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *out, size_t n, off_t at) {
    pthread_mutex_lock(&mutex);
    if (held) {
        entered = true; pthread_cond_broadcast(&changed);
        while (held) pthread_cond_wait(&changed, &mutex);
    }
    pthread_mutex_unlock(&mutex);
    if (atomic_load(&broken)) { errno = EIO; return -1; }
    return __real_pread(fd, out, n, at);
}
static void hold(bool value) {
    pthread_mutex_lock(&mutex); held = value; entered = false;
    pthread_cond_broadcast(&changed); pthread_mutex_unlock(&mutex);
}
static void wait_entered(void) {
    pthread_mutex_lock(&mutex);
    while (!entered) pthread_cond_wait(&changed, &mutex);
    pthread_mutex_unlock(&mutex);
}
static lie_qwen_row_retention_scope prefill(void) {
    return (lie_qwen_row_retention_scope){LIE_QWEN_ROW_PHASE_PREFILL, 1, false, false};
}
static lie_row_retention_geometry geometry(void) {
    return (lie_row_retention_geometry){.rows = table_rows, .elements = WIDTH,
        .readers = 32, .requests = 3, .encoding = LIE_WEIGHT_ENCODING_BF16,
        .io = LIE_ROW_BUFFERED, .cache_slots = 16384, .cache_payload_bytes = 5242880,
        .requested_cache_bytes = 8388608, .max_rows = 65536, .max_owned_bytes = 67108864};
}
static lie_qwen_row_retention_policy policy(void) {
    lie_qwen_ngram_options o = retention_fixture_profile();
    lie_row_retention_geometry g = geometry(); lie_qwen_row_retention_policy p;
    assert(lie_qwen_row_retention_build(&o, &g, CONTEXT, CHUNK, "gfx1151", "1", &p, NULL) == LIE_OK);
    assert(p.supported && p.enabled && p.row_end == row_cut && p.row_end != table_rows / 2);
    return p;
}
static void pure(const char *which) {
    lie_qwen_row_retention_policy p = policy(), prior = p;
    lie_qwen_ngram_options o = retention_fixture_profile();
    lie_row_retention_geometry g = geometry();
    if (!strcmp(which, "policy")) {
        assert(o.offsets[15] + o.vocab[15] == table_rows - 90);
        assert(lie_qwen_row_retention_build(&o, &g, CONTEXT, CHUNK, "gfx1151:xnack-", NULL, &p, NULL) == LIE_OK);
        assert(p.supported && p.enabled == !!AUTOMATIC);
        assert(lie_qwen_row_retention_build(&o, &g, CONTEXT, CHUNK, "gfx1151", "0", &p, NULL) == LIE_OK);
        assert(p.supported && !p.enabled);
        p = prior;
        assert(lie_qwen_row_retention_build(&o, &g, CONTEXT, CHUNK, "gfx1151", "true", &p, NULL) == LIE_INVALID);
        assert(!memcmp(&p, &prior, sizeof(p)));
        assert(lie_qwen_row_retention_build(NULL, &g, CONTEXT, CHUNK, "gfx1151", "1", &p, NULL) == LIE_INVALID);
        assert(!memcmp(&p, &prior, sizeof(p)));
    } else if (!strcmp(which, "boundaries")) {
        lie_qwen_row_retention_scope s = prefill();
        for (uint32_t i = 0; i < 128; ++i) {
            lie_row_retention_hint h = lie_qwen_row_retention_choose(&p, &s, i * CHUNK, CHUNK, 1);
            assert(h.row_end == ((i >= 4 && i < 64) ? row_cut : 0));
            assert(h.minimum_unique_rows == (h.row_end ? 1024 : 0));
        }
        assert(!lie_qwen_row_retention_choose(&p, &s, UINT32_MAX - 2, CHUNK, 1).row_end);
        assert(!lie_qwen_row_retention_choose(&p, &s, 8192, CHUNK - 1, 1).row_end);
        assert(!lie_qwen_row_retention_choose(&p, &s, 8192, CHUNK, 0).row_end);
        assert(!lie_qwen_row_retention_choose(&p, &s, 8192, CHUNK, 2).row_end);
        assert(!lie_qwen_row_retention_choose(&p, NULL, 8192, CHUNK, 1).row_end);
        for (uint32_t phase = 0; phase <= LIE_QWEN_ROW_PHASE_VERIFY; ++phase) {
            s.phase = phase;
            assert(!!lie_qwen_row_retention_choose(&p, &s, 8192, CHUNK, 1).row_end ==
                (phase == LIE_QWEN_ROW_PHASE_PREFILL));
        }
        s = prefill(); s.mtp = true;
        assert(!lie_qwen_row_retention_choose(&p, &s, 8192, CHUNK, 1).row_end);
        s = prefill(); s.vision = true;
        assert(!lie_qwen_row_retention_choose(&p, &s, 8192, CHUNK, 1).row_end);
        s = prefill(); s.configured_width = 2;
        assert(!lie_qwen_row_retention_choose(&p, &s, 8192, CHUNK, 1).row_end);
    } else {
        for (unsigned k = 0; k < 22; ++k) {
            o = retention_fixture_profile(); g = geometry();
            uint32_t context = CONTEXT, chunk = CHUNK; const char *arch = "gfx1151";
            switch (k) {
            case 0: ++o.vocab[0]; break;
            case 1: ++o.offsets[8]; break;
            case 2: ++o.multipliers[0]; break;
            case 3: ++o.eos_token; break;
            case 4: o.order = 2; break;
            case 5: o.heads_per_order = 7; break;
            case 6: --g.rows; break;
            case 7: --g.elements; break;
            case 8: g.encoding = LIE_WEIGHT_ENCODING_F32; break;
            case 9: g.io = LIE_ROW_DIRECT_AUTO; break;
            case 10: g.direct = true; break;
            case 11: g.configured_readers = 32; break;
            case 12: g.readers = 16; break;
            case 13: g.requests = 2; break;
            case 14: g.cache_slots /= 2; break;
            case 15: --g.cache_payload_bytes; break;
            case 16: g.requested_cache_bytes *= 2; break;
            case 17: g.max_owned_bytes *= 2; break;
            case 18: g.max_rows = 32767; break;
            case 19: context = 131072; break;
            case 20: chunk = 1024; break;
            case 21: arch = "gfx11510"; break;
            }
            assert(lie_qwen_row_retention_build(&o, &g, context, chunk, arch, "1", &p, NULL) == LIE_OK);
            assert(!p.supported && !p.enabled && !p.row_end);
        }
        /* Cold capacity selection, never a cutoff fitted to winning points.
         * Even an explicit diagnostic enable cannot admit a different budget. */
        const uint32_t capacities[] = {8193, 131072, 131200, 131201, 131202, 262273};
        for (size_t k = 0; k < sizeof(capacities) / sizeof(capacities[0]); ++k) {
            if (capacities[k] == CONTEXT) continue;
            o = retention_fixture_profile(); g = geometry();
            for (unsigned mode = 0; mode < 2; ++mode) {
                assert(lie_qwen_row_retention_build(&o, &g, capacities[k], CHUNK,
                    "gfx1151", mode ? "1" : NULL, &p, NULL) == LIE_OK);
                assert(!p.supported && !p.enabled && !p.row_end);
                lie_qwen_row_retention_scope s = prefill();
                for (uint32_t n = 0; n < 128; ++n)
                    assert(!lie_qwen_row_retention_choose(&p, &s, n * CHUNK, CHUNK, 1).row_end);
            }
        }
    }
}
typedef struct {
    int fd;
    uint32_t marker;
    lie_row_reader *reader;
    lie_row_stage *stage;
    lie_qwen_preparation *owner;
    lie_qwen_ngram_options ngram;
} fixture;
static void tokens(int32_t *out, size_t n, bool repeated) {
    for (size_t i = 0; i < n; ++i) out[i] = repeated ? 7 : (int32_t)((i * 7919 + 17) % 248000);
}
static uint16_t marker_bits(unsigned dim) { return (uint16_t)(0x3e00 + dim * 73); }
static fixture create_at(uint32_t context, bool configure, const char *mode, bool unknown) {
    fixture f = {.fd = -1, .ngram = retention_fixture_profile()};
    if (unknown) ++f.ngram.multipliers[0];
    char path[] = "/tmp/lie-qwen-retention-XXXXXX";
    f.fd = mkstemp(path); assert(f.fd >= 0 && !unlink(path));
    assert(!ftruncate(f.fd, (off_t)(table_rows * WIDTH * 2)));
    int32_t t[CHUNK], tail[2], history[2] = {-1, -1}; tokens(t, CHUNK, false);
    uint32_t *rows = malloc(CHUNK * HEADS * sizeof(*rows)); assert(rows);
    assert(lie_qwen_ngram_plan(&f.ngram, history, 2, t, CHUNK, rows, CHUNK * HEADS, tail, 2));
    f.marker = rows[0]; free(rows);
    unsigned char bytes[WIDTH * 2];
    for (unsigned i = 0; i < WIDTH; ++i) {
        uint16_t b = marker_bits(i); bytes[i * 2] = (unsigned char)b; bytes[i * 2 + 1] = (unsigned char)(b >> 8);
    }
    assert(pwrite(f.fd, bytes, sizeof(bytes), (off_t)f.marker * WIDTH * 2) == (ssize_t)sizeof(bytes));
    lie_row_reader_options r; lie_row_reader_options_init(&r);
    r.descriptor = f.fd; r.rows = table_rows; r.elements = WIDTH; r.requests = 3; r.io = LIE_ROW_BUFFERED;
    assert(lie_row_reader_create(&r, &f.reader) == LIE_ROW_OK);
    lie_row_retention_geometry g;
    assert(lie_row_reader_retention_geometry(f.reader, &g) == LIE_ROW_OK);
    assert(g.readers == 32 && g.cache_slots == 16384 && g.cache_payload_bytes == 5242880);
    lie_row_stage_options st; lie_row_stage_options_init(&st); st.reader = f.reader;
    assert(lie_row_stage_create(&st, &f.stage) == LIE_ROW_OK);
    lie_qwen_preparation_options p; lie_qwen_preparation_options_init(&p);
    p.model = 1; p.context = context; p.vocabulary = 248320; p.max_chunk = CHUNK;
    p.ngram = f.ngram; p.reader = f.reader; p.stage = f.stage;
    assert(lie_qwen_preparation_create(&p, &f.owner, NULL) == LIE_OK);
    if (configure) assert(lie_qwen_preparation_retention_configure(f.owner, "gfx1151", mode, NULL) == LIE_OK);
    return f;
}
static fixture create(bool configure, const char *mode, bool unknown) {
    return create_at(CONTEXT, configure, mode, unknown);
}
static void destroy(fixture *f) {
    lie_qwen_preparation_destroy(f->owner);
    assert(lie_row_stage_close(&f->stage) == LIE_ROW_OK);
    assert(lie_row_reader_close(&f->reader, NULL) == LIE_ROW_OK);
    assert(!close(f->fd));
}
static lie_qwen_preparation_sequence open_sequence(fixture *f) {
    lie_qwen_preparation_sequence s = {0};
    assert(lie_qwen_preparation_sequence_open(f->owner, &s, NULL) == LIE_OK); return s;
}
static lie_qwen_row_retention_info info(fixture *f) {
    lie_qwen_row_retention_info i;
    assert(lie_qwen_preparation_retention_describe(f->owner, &i) == LIE_OK); return i;
}
static lie_row_request_retention_info reader_info(fixture *f) {
    lie_row_request_retention_info i;
    assert(lie_row_reader_retention_describe(f->reader, &i) == LIE_ROW_OK); return i;
}
static uint64_t submit(fixture *f, const lie_qwen_preparation_sequence *s, uint32_t begin,
                       const int32_t *h, const int32_t *t, const lie_qwen_row_retention_scope *scope) {
    uint64_t ticket = 0;
    lie_status rc = scope ? lie_qwen_preparation_submit_scoped(f->owner, s, begin, h, 2, t, CHUNK, scope, &ticket, NULL) :
        lie_qwen_preparation_submit(f->owner, s, begin, h, 2, t, CHUNK, &ticket, NULL);
    assert(rc == LIE_OK && ticket); return ticket;
}
static void consume(fixture *f, lie_qwen_preparation_sequence *s, uint64_t ticket,
                    uint32_t begin, int32_t *h, const int32_t *t) {
    size_t count = CHUNK * HEADS, n = count * WIDTH;
    uint32_t *rows = malloc(count * sizeof(*rows));
    float *out = malloc((n + 2 * GUARD) * sizeof(*out)); assert(rows && out);
    memset(out, 0xa5, (n + 2 * GUARD) * sizeof(*out)); int32_t tail[2];
    assert(lie_qwen_ngram_plan(&f->ngram, h, 2, t, CHUNK, rows, count, tail, 2));
    lie_row_stage_key key; lie_row_ticket row;
    assert(lie_qwen_preparation_select_async(f->owner, s, begin, h, 2, ticket, &key, &row, NULL) == LIE_OK);
    assert(key.begin == begin && key.end == begin + CHUNK);
    assert(lie_qwen_preparation_mark_bound(f->owner, s, ticket, NULL) == LIE_OK);
    assert(lie_row_stage_copy_start(f->stage, row, &key, rows, count, out + GUARD, n) == LIE_ROW_OK);
    lie_row_completion c;
    assert(lie_row_stage_copy_finish(f->stage, row, true, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
    for (size_t i = 0; i < count; ++i) for (unsigned d = 0; d < WIDTH; ++d) {
        uint32_t bits; memcpy(&bits, out + GUARD + i * WIDTH + d, 4);
        assert(bits == (rows[i] == f->marker ? (uint32_t)marker_bits(d) << 16 : 0));
    }
    const unsigned char *b = (const unsigned char *)out;
    for (size_t i = 0; i < GUARD * sizeof(float); ++i) {
        assert(b[i] == 0xa5 && b[(n + GUARD) * sizeof(float) + i] == 0xa5);
    }
    assert(lie_qwen_preparation_confirm(f->owner, s, begin + CHUNK, tail, 2, NULL) == LIE_OK);
    assert(lie_qwen_preparation_clear_bound(f->owner, ticket));
    assert(lie_qwen_preparation_release(f->owner, ticket, NULL) == LIE_OK);
    memcpy(h, tail, sizeof(tail)); free(rows); free(out);
}
static void single(const char *which) {
    bool configure = strcmp(which, "unconfigured") != 0;
    const char *mode = !strcmp(which, "automatic") ? NULL : !strcmp(which, "disabled") ? "0" : "1";
    fixture f = create_at(!strcmp(which, "large-capacity") ? 262273 : CONTEXT,
                         configure, mode, !strcmp(which, "unknown-layout"));
    lie_qwen_preparation_sequence s = open_sequence(&f);
    lie_qwen_row_retention_scope scope = prefill();
    uint32_t begin = !strcmp(which, "lower-outside") ? 6144 : !strcmp(which, "upper-outside") ? 131072 :
                     !strcmp(which, "upper-boundary") ? 129024 : 8192;
    if (!strcmp(which, "mtp")) scope.mtp = true;
    if (!strcmp(which, "vision")) scope.vision = true;
    if (!strcmp(which, "width")) scope.configured_width = 2;
    if (!strcmp(which, "ar")) scope.phase = LIE_QWEN_ROW_PHASE_AR;
    int32_t t[CHUNK], h[2] = {-1, -1}; tokens(t, CHUNK, !strcmp(which, "duplicate-minimum"));
    if (AUTOMATIC && !strcmp(which, "upper-outside")) {
        uint64_t untouched = 9876;
        assert(lie_qwen_preparation_submit_scoped(f.owner, &s, begin, h, 2, t, CHUNK,
            &scope, &untouched, NULL) == LIE_INVALID && untouched == 9876);
        assert(!info(&f).limited_plans && !info(&f).native_plans);
        destroy(&f); return;
    }
    uint64_t ticket = submit(&f, &s, begin, h, t, !strcmp(which, "legacy") ? NULL : &scope);
    bool limited = !strcmp(which, "submit") || !strcmp(which, "upper-boundary") ||
                   !strcmp(which, "duplicate-minimum") || (AUTOMATIC && !strcmp(which, "automatic"));
    assert(info(&f).limited_plans == (uint64_t)limited && info(&f).native_plans == (uint64_t)!limited);
    uint32_t index = begin / CHUNK;
    assert((limited ? info(&f).limited_contexts[index / 64] : info(&f).native_contexts[index / 64]) ==
        (UINT64_C(1) << (index % 64)));
    /* The accepted plan owns scope, tokens and history independently. */
    scope.mtp = !scope.mtp;
    consume(&f, &s, ticket, begin, h, t);
    bool effective = limited && strcmp(which, "duplicate-minimum");
    assert(reader_info(&f).bounded_requests == (uint64_t)effective);
    assert(!!reader_info(&f).bypassed_rows == effective);
    destroy(&f);
}
static void cold(const char *which) {
    fixture f = create(false, NULL, false);
    if (!strcmp(which, "reader-used")) {
        float out[WIDTH]; uint32_t row = 0; lie_row_ticket t; lie_row_completion c;
        assert(lie_row_reader_submit(f.reader, &row, 1, out, WIDTH, LIE_ROW_DEMAND, 1, &t) == LIE_ROW_OK);
        assert(lie_row_reader_wait(f.reader, t, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
        assert(lie_qwen_preparation_retention_configure(f.owner, "gfx1151", "1", NULL) == LIE_INVALID);
        assert(!info(&f).configured);
    } else {
        assert(lie_qwen_preparation_retention_configure(f.owner, "gfx1151", "bad", NULL) == LIE_INVALID);
        assert(!info(&f).configured);
        char arch[] = "gfx1151", mode[] = "1";
        assert(lie_qwen_preparation_retention_configure(f.owner, arch, mode, NULL) == LIE_OK);
        arch[0] = 'x'; mode[0] = '0';
        assert(info(&f).policy.enabled && info(&f).policy.row_end == row_cut);
        assert(lie_qwen_preparation_retention_configure(f.owner, "gfx1151", "0", NULL) == LIE_INVALID);
        assert(info(&f).policy.enabled);
        lie_qwen_preparation_sequence s = open_sequence(&f); (void)s;
        assert(lie_qwen_preparation_retention_configure(f.owner, "gfx1151", "1", NULL) == LIE_INVALID);
    }
    destroy(&f);
}
static void multiple(void) {
    fixture f = create(true, "1", false); lie_qwen_preparation_sequence a = open_sequence(&f);
    lie_qwen_row_retention_scope scope = prefill();
    int32_t t[CHUNK], ha[2] = {-1,-1}, hb[2] = {-1,-1}; tokens(t, CHUNK, false);
    uint64_t ta = submit(&f, &a, 8192, ha, t, &scope);
    lie_qwen_preparation_sequence b = open_sequence(&f);
    uint64_t tb = submit(&f, &b, 8192, hb, t, &scope);
    assert(info(&f).limited_plans == 1 && info(&f).native_plans == 1);
    consume(&f, &a, ta, 8192, ha, t); consume(&f, &b, tb, 8192, hb, t);
    assert(reader_info(&f).bounded_requests == 1); destroy(&f);
}
static void lookahead(const char *which) {
    fixture f = create(true, "1", false); lie_qwen_preparation_sequence s = open_sequence(&f);
    lie_qwen_row_retention_scope scope = prefill(); int32_t h[2] = {-1,-1};
    uint32_t begin = !strcmp(which, "lookahead-upper") ? 129024 : 6144;
    size_t end = begin + 2 * CHUNK; int32_t *prefix = malloc(end * sizeof(*prefix)); assert(prefix);
    tokens(prefix, end, false);
    uint64_t parent = submit(&f, &s, begin, h, prefix + begin, &scope);
    if (AUTOMATIC && !strcmp(which, "lookahead-upper")) {
        assert(lie_qwen_preparation_lookahead(f.owner, &s, parent, prefix, end, NULL) == LIE_INVALID);
        assert(!lie_qwen_preparation_has_lookahead(f.owner, &s));
        assert(info(&f).limited_plans == 1 && !info(&f).native_plans);
        consume(&f, &s, parent, begin, h, prefix + begin);
        assert(reader_info(&f).bounded_requests == 1);
        free(prefix); destroy(&f); return;
    }
    assert(lie_qwen_preparation_lookahead(f.owner, &s, parent, prefix, end, NULL) == LIE_OK);
    assert(info(&f).limited_plans == 1 && info(&f).native_plans == 1);
    consume(&f, &s, parent, begin, h, prefix + begin);
    assert(lie_qwen_preparation_has_lookahead(f.owner, &s));
    if (!strcmp(which, "scope-mismatch")) {
        lie_qwen_row_retention_scope bad = scope; bad.mtp = true; uint64_t unchanged = 9876;
        assert(lie_qwen_preparation_submit_scoped(f.owner, &s, begin + CHUNK, h, 2,
            prefix + begin + CHUNK, CHUNK, &bad, &unchanged, NULL) == LIE_INVALID && unchanged == 9876);
        assert(lie_qwen_preparation_has_lookahead(f.owner, &s));
    }
    uint64_t child = submit(&f, &s, begin + CHUNK, h, prefix + begin + CHUNK, &scope);
    assert(info(&f).limited_plans == 1 && info(&f).native_plans == 1);
    consume(&f, &s, child, begin + CHUNK, h, prefix + begin + CHUNK);
    assert(reader_info(&f).bounded_requests == 1); free(prefix); destroy(&f);
}
static void mutation(const char *which) {
    fixture f = create(true, "1", false); lie_qwen_preparation_sequence s = open_sequence(&f), old = s;
    lie_qwen_row_retention_scope scope = prefill(); int32_t t[CHUNK], h[2] = {-1,-1}; tokens(t, CHUNK, false);
    hold(true); uint64_t first = submit(&f, &s, 8192, h, t, &scope); wait_entered();
    assert(lie_qwen_preparation_invalidate(f.owner, &s, !strcmp(which, "restore"), NULL) == LIE_OK);
    assert(s.revision != old.revision || s.generation != old.generation);
    bool ready = false;
    assert(lie_qwen_preparation_ready(f.owner, first, &ready, NULL) == LIE_INVALID);
    uint64_t untouched = 77;
    assert(lie_qwen_preparation_submit_scoped(f.owner, &old, 8192, h, 2, t, CHUNK,
        &scope, &untouched, NULL) == LIE_INVALID && untouched == 77);
    scope.phase = LIE_QWEN_ROW_PHASE_AR;
    uint64_t second = submit(&f, &s, 8192, h, t, &scope);
    assert(info(&f).limited_plans == 1 && info(&f).native_plans == 1);
    hold(false); consume(&f, &s, second, 8192, h, t);
    uint32_t pending = 0;
    assert(lie_qwen_preparation_progress(f.owner, &pending, NULL) == LIE_OK);
    destroy(&f);
}
static void io_failure(void) {
    fixture f = create(true, "1", false); lie_qwen_preparation_sequence s = open_sequence(&f);
    lie_qwen_row_retention_scope scope = prefill(); int32_t t[CHUNK], h[2] = {-1,-1}; tokens(t, CHUNK, false);
    atomic_store(&broken, true); uint64_t ticket = submit(&f, &s, 8192, h, t, &scope);
    lie_status rc = LIE_OK; bool ready = false;
    for (size_t i = 0; i < 100000 && rc == LIE_OK; ++i) {
        rc = lie_qwen_preparation_ready(f.owner, ticket, &ready, NULL);
        if (rc == LIE_OK) usleep(50);
    }
    assert(rc == LIE_BACKEND_FAILED && !ready);
    assert(!reader_info(&f).published_rows && !reader_info(&f).bypassed_rows);
    destroy(&f); atomic_store(&broken, false);
}
int main(int argc, char **argv) {
    assert(argc == 2); const char *c = argv[1];
    if (!strcmp(c, "policy") || !strcmp(c, "boundaries") || !strcmp(c, "fallbacks")) pure(c);
    else if (!strcmp(c, "cold") || !strcmp(c, "reader-used")) cold(c);
    else if (!strcmp(c, "multiple-sequences")) multiple();
    else if (!strncmp(c, "lookahead-", 10) || !strcmp(c, "scope-mismatch")) lookahead(c);
    else if (!strcmp(c, "restore") || !strcmp(c, "cancel")) mutation(c);
    else if (!strcmp(c, "io-error")) io_failure();
    else single(c);
    puts("private context-retention ownership fixture passed"); return 0;
}
