/* SPDX-License-Identifier: MIT */
/* CPU-only private sparse-file fixture. Not model inference or timing evidence. */
#define _POSIX_C_SOURCE 200809L
#include "row-history-probe.h"
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { DIM = 160, ROWS = 2097153 };
static bool fail_payload, fail_metadata;
void *__real_malloc(size_t);
void *__wrap_malloc(size_t n) {
    if (fail_payload && n == LIE_ROW_HISTORY_PAYLOAD) {
        fail_payload = false;
        return NULL;
    }
    return __real_malloc(n);
}
void *__real_calloc(size_t, size_t);
void *__wrap_calloc(size_t n, size_t bytes) {
    if (fail_metadata && n == LIE_ROW_HISTORY_SLOTS) {
        fail_metadata = false;
        return NULL;
    }
    return __real_calloc(n, bytes);
}
lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);

static uint16_t word(uint32_t row, unsigned d) {
    static const uint16_t edges[] = {0,0x8000,1,0x8001,0x007f,0x0080,0x7f7f,
        0xff7f,0x7f80,0xff80,0x7fc1,0xffc2,0x7f81,0xff81};
    return d < sizeof(edges)/sizeof(*edges) ? edges[d] : (uint16_t)(row * 1039u + d * 73u);
}
static void put(int fd, uint32_t row) {
    uint16_t values[DIM];
    for (unsigned d = 0; d < DIM; ++d) values[d] = word(row, d);
    assert(pwrite(fd, values, sizeof(values), (off_t)row * sizeof(values)) == sizeof(values));
}
static void verify(lie_row_reader *r, const uint32_t *ids, size_t n, uint64_t tag) {
    float *storage = malloc((n * DIM + 2) * sizeof(float));
    assert(storage);
    memset(storage, 0xa5, (n * DIM + 2) * sizeof(float));
    lie_row_ticket ticket;
    assert(lie_row_reader_submit(r, ids, n, storage + 1, n * DIM,
                                LIE_ROW_DEMAND, tag, &ticket) == LIE_ROW_OK);
    lie_row_completion completion;
    assert(lie_row_reader_wait(r, ticket, &completion) == LIE_ROW_OK);
    assert(completion.status == LIE_ROW_OK && completion.tag == tag && completion.rows == n);
    for (size_t i = 0; i < n; ++i)
        for (unsigned d = 0; d < DIM; ++d) {
            uint32_t actual;
            memcpy(&actual, storage + 1 + i * DIM + d, sizeof(actual));
            assert(actual == (uint32_t)word(ids[i], d) << 16);
        }
    uint32_t guard;
    memcpy(&guard, storage, sizeof(guard)); assert(guard == 0xa5a5a5a5u);
    memcpy(&guard, storage + 1 + n * DIM, sizeof(guard)); assert(guard == 0xa5a5a5a5u);
    assert(lie_row_reader_collect(r, ticket, &completion) == LIE_ROW_STALE);
    free(storage);
}
static lie_row_reader_options options(int fd) {
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor = fd; o.rows = ROWS; o.elements = DIM;
    o.readers = 1; o.requests = 3; o.io = LIE_ROW_BUFFERED;
    return o;
}
static void policy(int fd) {
    lie_row_reader_options o = options(fd), got;
    bool enabled = true;
    const char *native[] = {NULL, "0"};
    for (unsigned i=0; i<2; ++i) {
        assert(lie_row_history_prepare(&o, native[i], &got, &enabled) == LIE_ROW_OK);
        assert(!enabled);
        assert(!memcmp(&o, &got, sizeof(o)));
    }
    assert(lie_row_history_prepare(&o, "1", &got, &enabled) == LIE_ROW_OK && enabled);
    assert(got.cache_bytes == LIE_ROW_HISTORY_PAYLOAD && got.max_owned_bytes == LIE_ROW_HISTORY_OWNED_LIMIT);
    got.cache_bytes=o.cache_bytes; got.max_owned_bytes=o.max_owned_bytes;
    assert(!memcmp(&o, &got, sizeof(o)));
    const char *bad[] = {"", "yes", "01", "1 ", "2", "-1"};
    for (unsigned i=0; i<sizeof(bad)/sizeof(*bad); ++i) {
        memset(&got, 0xa5, sizeof(got)); lie_row_reader_options saved = got;
        enabled = true;
        assert(lie_row_history_prepare(&o, bad[i], &got, &enabled) == LIE_ROW_INVALID);
        assert(!memcmp(&got, &saved, sizeof(got)) && enabled);
    }
    for (unsigned i=0; i<6; ++i) {
        lie_row_reader_options other = o;
        switch(i) {
        case 0: other.encoding=LIE_WEIGHT_ENCODING_IQ4_NL; break;
        case 1: other.elements=128; break;
        case 2: other.cache_bytes=0; break;
        case 3: other.cache_bytes*=4; break;
        case 4: other.max_owned_bytes-=1; break;
        default: other.io=LIE_ROW_DIRECT_AUTO;
        }
        assert(lie_row_history_prepare(&other, "1", &got, &enabled) == LIE_ROW_OK && !enabled);
        assert(!memcmp(&got, &other, sizeof(got)));
    }
    assert(lie_row_history_prepare(NULL,"1",&got,&enabled) == LIE_ROW_INVALID);
    assert(lie_row_history_prepare(&o,"1",NULL,&enabled) == LIE_ROW_INVALID);
    assert(lie_row_history_prepare(&o,"1",&got,NULL) == LIE_ROW_INVALID);
}
static lie_row_reader_info run(int fd, bool candidate, bool collision) {
    lie_row_reader_options o=options(fd);
    assert(setenv(LIE_ROW_HISTORY_ENV, candidate ? "1" : "0", 1) == 0);
    lie_row_reader *r=NULL;
    assert(lie_row_reader_create(&o,&r) == LIE_ROW_OK && r);
    /* Changing the private override after creation must not resize live state. */
    assert(setenv(LIE_ROW_HISTORY_ENV, candidate ? "0" : "1", 1) == 0);
    const uint32_t distinct[]={0,16384,32768,0,32768};
    const uint32_t clashes[]={0,1048576,2097152,0,2097152};
    const uint32_t *ids=collision ? clashes : distinct;
    for (unsigned pass=0; pass<3; ++pass) verify(r,ids,5,pass);
    lie_row_reader_info info;
    assert(lie_row_reader_describe(r,&info) == LIE_ROW_OK);
    assert(info.active == 0 && info.output_bytes == 0 && info.readers == 1 && !info.direct);
    assert(info.row_bytes == 320 && info.unique_rows == 9);
    assert(info.owned_bytes < (candidate ? LIE_ROW_HISTORY_OWNED_LIMIT : o.max_owned_bytes));
    assert(info.peak_owned_bytes >= info.owned_bytes);
    assert(info.read_calls == (candidate && !collision ? 3u : 7u));
    assert(info.cache_hits == (candidate && !collision ? 6u : 2u));
    assert(lie_row_reader_close(&r,NULL) == LIE_ROW_OK && !r);
    assert(lie_row_reader_close(&r,NULL) == LIE_ROW_OK);
    return info;
}
static void large(int fd) {
    lie_row_reader_options o=options(fd); o.readers=4;
    uint32_t ids[2049];
    for (size_t i=0; i<2049; ++i) { ids[i]=(uint32_t)((i*8191)%70001); put(fd,ids[i]); }
    assert(setenv(LIE_ROW_HISTORY_ENV,"1",1) == 0);
    lie_row_reader *r=NULL;
    assert(lie_row_reader_create(&o,&r) == LIE_ROW_OK);
    for (unsigned pass=0; pass<3; ++pass) verify(r,ids,2049,pass);
    lie_row_reader_info info;
    assert(lie_row_reader_describe(r,&info) == LIE_ROW_OK);
    assert(info.active==0 && info.output_bytes==0 && info.cache_hits>=4098);
    assert(lie_row_reader_close(&r,NULL) == LIE_ROW_OK && !r);
}
static void failures(int fd, size_t owned) {
    lie_row_reader_options o=options(fd), selected;
    bool candidate;
    assert(setenv(LIE_ROW_HISTORY_ENV,"1",1) == 0);
    for (unsigned i=0; i<2; ++i) {
        lie_row_reader *r=NULL;
        fail_payload=i==0; fail_metadata=i==1;
        assert(lie_row_reader_create(&o,&r) == LIE_ROW_LIMIT && !r);
        assert(!fail_payload && !fail_metadata);
    }
    assert(lie_row_history_prepare(&o,"1",&selected,&candidate) == LIE_ROW_OK && candidate);
    selected.max_owned_bytes=owned-1;
    lie_row_reader *r=NULL;
    assert(__real_lie_row_reader_create(&selected,&r) == LIE_ROW_LIMIT && !r);
    assert(setenv(LIE_ROW_HISTORY_ENV,"invalid",1) == 0);
    assert(lie_row_reader_create(&o,&r) == LIE_ROW_INVALID && !r);
    assert(setenv(LIE_ROW_HISTORY_ENV,"1",1) == 0);
    o.descriptor=-1;
    assert(lie_row_reader_create(&o,&r) == LIE_ROW_INVALID && !r);
}
int main(void) {
    char name[]="/tmp/lie-row-history-XXXXXX";
    int fd=mkstemp(name);
    assert(fd>=0 && unlink(name)==0);
    assert(ftruncate(fd,(off_t)ROWS*DIM*2)==0);
    uint32_t ids[]={0,16384,32768,1048576,2097152};
    for(unsigned i=0; i<5; ++i) put(fd,ids[i]);
    policy(fd);
    lie_row_reader_info native=run(fd,false,false), enlarged=run(fd,true,false);
    assert(enlarged.owned_bytes > native.owned_bytes + (size_t)300*1024*1024);
    (void)run(fd,true,true);
    large(fd);
    failures(fd,enlarged.owned_bytes);
    assert(close(fd)==0);
    puts("Private row-history policy, full-bit outputs, collisions, large gathers, budgets and failure cleanup pass.");
    return 0;
}
