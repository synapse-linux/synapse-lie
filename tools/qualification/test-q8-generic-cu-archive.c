/* SPDX-License-Identifier: MIT */
/* Synthetic CPU-generated arrays qualify the reader, never a device kernel. */
#define main lie_q8_archive_cli
#include "q8-generic-cu-archive.c"
#undef main
#include <assert.h>

static void put64(unsigned char *p, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) p[i] = (unsigned char)(value >> (8 * i));
}
static void header_bytes(const lie_q8_cu_record *r, unsigned char raw[96]) {
    const uint64_t v[] = {r->id,r->kind,r->m,r->k,r->stride,r->pattern,r->bank,
        r->reference,r->wb,r->xb,r->count,r->reserved};
    for (unsigned i = 0; i < 12; ++i) put64(raw + i * 8, v[i]);
}
static void write_all(gzFile file, const void *data, size_t size) {
    assert(size <= INT_MAX && gzwrite(file, data, (unsigned)size) == (int)size);
}
static void generate(const char *path, unsigned defect) {
    int fd = open(path, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600); assert(fd >= 0);
    gzFile file = gzdopen(fd, "wb1"); assert(file);
    write_all(file, "LIEQ8G01", 8);
    float *refs[18] = {0};
    for (unsigned id = 0; id < LIE_Q8_CU_RECORDS; ++id) {
        lie_q8_cu_record r; unsigned change; unsigned char raw[96];
        assert(lie_q8_cu_expected(id, &r, &change)); header_bytes(&r, raw);
        unsigned char *w = NULL, *x = NULL;
        float *a = malloc((size_t)r.count * 4), *b = malloc((size_t)r.count * 4); assert(a && b);
        if (r.kind < 3) {
            w = malloc((size_t)r.wb); x = malloc((size_t)r.xb); assert(w && x);
            memset(w, 0x5a, (size_t)r.wb); memset(x, 0xa7, (size_t)r.xb);
            lie_q8_reference_view v = {w + 16 * 34, x + 16 * 36,
                (size_t)r.wb - 32 * 34, (size_t)r.xb - 32 * 36,
                (uint32_t)r.k, (uint32_t)r.m, (uint32_t)r.stride};
            assert(lie_q8_reference_fixture_variant(&v, (unsigned)r.pattern, change, (unsigned)r.bank));
            for (size_t i = 0; i < r.count; ++i) a[i] = -83.125f;
            for (uint32_t row = 0; row < r.m; ++row) {
                double value, l1;
                assert(lie_q8_reference_row(&v, row, &value, &l1) == LIE_Q8_REFERENCE_PASS);
                a[16 + row] = (float)value;
            }
            if (r.kind == 2) {
                size_t slot = (id - 72) / 87 * 3 + (size_t)r.bank - 1;
                refs[slot] = malloc((size_t)r.count * 4); assert(refs[slot]);
                memcpy(refs[slot], a, (size_t)r.count * 4);
            }
        } else {
            size_t slot = (id - 72) / 87 * 3 + (size_t)r.bank - 1;
            assert(refs[slot]); memcpy(a, refs[slot], (size_t)r.count * 4);
        }
        memcpy(b, a, (size_t)r.count * 4);
        bool damaged = (defect && defect <= 6 && id == 0) || (defect == 7 && id == 75) ||
            (defect == 8 && id == 64) || (defect == 9 && id == 0);
        if (defect && id == 0) {
            if (defect == 1) { uint32_t bits; memcpy(&bits, b + 17, 4); bits ^= 1; memcpy(b + 17, &bits, 4); }
            if (defect == 2) a[17] = b[17] = 1e20f;
            if (defect == 3) a[0] = b[0] = 0;
            if (defect == 4) w[0] ^= 1;
            if (defect == 5) x[16 * 36 + 2] ^= 1;
            if (defect == 6) a[17] = b[17] = NAN;
        }
        if (defect == 7 && id == 75) {
            uint32_t bits; memcpy(&bits, a + 17, 4); bits ^= 1;
            memcpy(a + 17, &bits, 4); memcpy(b + 17, &bits, 4);
        }
        if (defect == 8 && id == 64) x[(16 + r.k / 32) * 36] ^= 1;
        write_all(file, raw, sizeof raw);
        if (r.wb) write_all(file, w, (size_t)r.wb);
        if (r.xb) write_all(file, x, (size_t)r.xb);
        write_all(file, a, (size_t)r.count * 4);
        if (defect != 9) write_all(file, b, (size_t)r.count * 4);
        free(b); free(a); free(x); free(w);
        if (damaged) break;
    }
    for (unsigned i = 0; i < 18; ++i) free(refs[i]);
    assert(gzclose(file) == Z_OK);
}
static void stream_case(const unsigned char *raw, size_t size, const char *path,
    bool accepted) {
    FILE *file = fopen(path, "wb"); assert(file);
    assert(fwrite(raw, 1, size, file) == size && fclose(file) == 0);
    reader r = {0}; r.file = fopen(path, "rb"); assert(r.file);
    assert(inflateInit2(&r.z, 15 + 16) == Z_OK);
    unsigned char out[4];
    bool passed = take(&r, out, sizeof out) && !memcmp(out, "test", 4) && finish(&r);
    assert(passed == accepted && inflateEnd(&r.z) == Z_OK && fclose(r.file) == 0);
}
int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--generate")) {
        assert(strlen(argv[3]) == 1 && argv[3][0] >= '0' && argv[3][0] <= '9');
        generate(argv[2], (unsigned)(argv[3][0] - '0'));
        puts("{\"CPU_generated_fixture\":true,\"GPU_used\":false}"); return 0;
    }
    if (argc != 2) return 2;
    size_t header_defects = 0, output_defects = 0;
    for (unsigned id = 0; id < LIE_Q8_CU_RECORDS; ++id) {
        lie_q8_cu_record r, decoded; unsigned change, actual; unsigned char raw[96];
        assert(lie_q8_cu_expected(id, &r, &change)); header_bytes(&r, raw);
        assert(lie_q8_cu_header(raw, id, &decoded, &actual) && actual == change);
        for (unsigned field = 0; field < 12; ++field) {
            raw[field * 8] ^= 1;
            assert(!lie_q8_cu_header(raw, id, &decoded, &actual)); ++header_defects;
            raw[field * 8] ^= 1;
        }
    }
    for (unsigned shape = 0; shape < 9; ++shape) {
        lie_q8_cu_record r; unsigned change;
        assert(lie_q8_cu_expected(shape * 8, &r, &change));
        float *a = malloc((size_t)r.count * 4), *b = malloc((size_t)r.count * 4); assert(a && b);
        for (size_t i = 0; i < r.count; ++i) a[i] = b[i] = -83.125f;
        for (size_t i = 16; i < 16 + r.m; ++i) a[i] = b[i] = (float)i;
        assert(lie_q8_cu_outputs(&r, a, b));
        for (size_t i = 0; i < r.count; ++i) {
            b[i] = NAN; assert(!lie_q8_cu_outputs(&r, a, b)); b[i] = a[i]; ++output_defects;
        }
        a[0] = b[0] = 0; assert(!lie_q8_cu_outputs(&r, a, b)); ++output_defects;
        free(b); free(a);
    }
    /* Small stream tests isolate strict gzip framing, including empty members. */
    unsigned char zipped[128], two[256]; z_stream z = {0};
    assert(deflateInit2(&z, 1, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) == Z_OK);
    z.next_in = (unsigned char *)"test"; z.avail_in = 4; z.next_out = zipped; z.avail_out = sizeof zipped;
    assert(deflate(&z, Z_FINISH) == Z_STREAM_END); size_t n = z.total_out; assert(deflateEnd(&z) == Z_OK);
    stream_case(zipped, n, argv[1], true);
    stream_case(zipped, n - 1, argv[1], false);
    stream_case(zipped, n - 8, argv[1], false);
    stream_case(zipped, 5, argv[1], false);
    memcpy(two, zipped, n); memcpy(two + n, zipped, n); stream_case(two, n * 2, argv[1], false);
    two[n] = 0; stream_case(two, n + 1, argv[1], false);
    zipped[n - 8] ^= 1; stream_case(zipped, n, argv[1], false);
    stream_case((const unsigned char *)"test", 4, argv[1], false);
    printf("{\"passed\":true,\"headers\":594,\"header_defects\":%zu,\"output_defects\":%zu,"
        "\"gzip_cases\":8,\"GPU_used\":false}\n", header_defects, output_defects);
    return 0;
}
