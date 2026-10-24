/* SPDX-License-Identifier: MIT */
/* Synthetic private files only. The simulated ABI tests partial submission,
 * shuffled CQEs and faults; separate kernel cases execute real io_uring. */
#define _GNU_SOURCE
#include "row_async_batch.h"
#include "lie/row_async_diagnostic.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { DIM = 160, ROW_BYTES = 320, ROWS = 3072, BASE = 13, FAKE_FD = 10000, RINGS = 32 };
typedef struct { bool used, closed; unsigned char *sq, *entries; unsigned maps, pending; } fake_ring;
static fake_ring rings[RINGS];
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static bool hold, entered, native, fail_setup, fail_worker, fail_enter, fail_cancel;
static unsigned partial, short_limit, syscall_interrupts, cqe_interrupts;
static atomic_uint setups, closed_rings, entered_calls, queued_reads, mapped;
static char fixture_path[4096];
static unsigned *u32(unsigned char *p, unsigned n) { return (unsigned *)(p + n); }

long __real_syscall(long, ...);
void *__real_mmap(void *, size_t, int, int, int, off_t);
int __real_munmap(void *, size_t);
int __real_close(int);
long __wrap_syscall(long number, ...) {
    va_list args;
    va_start(args, number);
    if (number == SYS_io_uring_setup) {
        unsigned n = va_arg(args, unsigned);
        struct io_uring_params *p = va_arg(args, struct io_uring_params *);
        va_end(args);
        if (native) return __real_syscall(number, n, p);
        if (fail_setup) { errno = EPERM; return -1; }
        assert(n == 8 && !p->flags);
        pthread_mutex_lock(&lock);
        unsigned i = 0;
        while (i < RINGS && rings[i].used) ++i;
        assert(i < RINGS);
        rings[i] = (fake_ring){.used = true};
        *p = (struct io_uring_params){.sq_entries = 8, .cq_entries = 16,
            .features = IORING_FEAT_SINGLE_MMAP | IORING_FEAT_NODROP,
            .sq_off = {.head=0, .tail=4, .ring_mask=8, .ring_entries=12, .dropped=20, .array=64},
            .cq_off = {.head=256, .tail=260, .ring_mask=264, .ring_entries=268,
                       .overflow=272, .cqes=320}};
        atomic_fetch_add(&setups, 1);
        pthread_mutex_unlock(&lock);
        return FAKE_FD + i;
    }
    int fd = va_arg(args, int);
    if (number == SYS_io_uring_register) {
        unsigned op = va_arg(args, unsigned);
        void *arg = va_arg(args, void *);
        unsigned n = va_arg(args, unsigned);
        va_end(args);
        if (native) return __real_syscall(number, fd, op, arg, n);
        assert(fd >= FAKE_FD && fd < FAKE_FD + RINGS);
        if (op == IORING_REGISTER_IOWQ_MAX_WORKERS) {
            assert(n == 2 && ((unsigned *)arg)[0] == 1 && ((unsigned *)arg)[1] == 1);
            if (fail_worker) { errno = EINVAL; return -1; }
            return 0;
        }
        assert(op == IORING_REGISTER_SYNC_CANCEL && n == 1);
        struct io_uring_sync_cancel_reg *c = arg;
        assert(c->flags == (IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY));
        assert(c->timeout.tv_sec == 5 && c->timeout.tv_nsec == 0);
        if (fail_cancel) { errno = ETIME; return -1; }
        pthread_mutex_lock(&lock);
        unsigned pending = rings[fd - FAKE_FD].pending;
        rings[fd - FAKE_FD].pending = 0;
        pthread_mutex_unlock(&lock);
        if (!pending) { errno = ENOENT; return -1; }
        return pending;
    }
    assert(number == SYS_io_uring_enter);
    unsigned submit = va_arg(args, unsigned), complete = va_arg(args, unsigned), flags = va_arg(args, unsigned);
    void *signal = va_arg(args, void *);
    size_t size = va_arg(args, size_t);
    va_end(args);
    if (native) {
        long rc = __real_syscall(number, fd, submit, complete, flags, signal, size);
        /* Simulate an infrastructure failure after a real partial/full submit:
         * buffers must be retired by real synchronous cancellation. */
        if (fail_enter && rc >= 0) { errno = EIO; return -1; }
        return rc;
    }
    assert(complete == 1 && flags == IORING_ENTER_GETEVENTS && !signal && !size);
    atomic_fetch_add(&entered_calls, 1);
    pthread_mutex_lock(&gate);
    if (hold) {
        entered = true;
        pthread_cond_broadcast(&changed);
        while (hold) pthread_cond_wait(&changed, &gate);
    }
    pthread_mutex_unlock(&gate);
    pthread_mutex_lock(&lock);
    if (syscall_interrupts) {
        --syscall_interrupts;
        pthread_mutex_unlock(&lock);
        errno = EINTR;
        return -1;
    }
    fake_ring *r = &rings[fd - FAKE_FD];
    assert(r->used && !r->closed);
    unsigned *head = u32(r->sq, 0), *tail = u32(r->sq, 4), *cq_tail = u32(r->sq, 260);
    assert(submit == *tail - *head && submit && submit <= 8);
    if (partial && submit > partial) submit = partial;
    atomic_fetch_add(&queued_reads, submit);
    if (fail_enter) {
        r->pending += submit;
        *head += submit;
        pthread_mutex_unlock(&lock);
        errno = EIO;
        return -1;
    }
    /* Complete in reverse submission order; array indices need not be row IDs. */
    for (unsigned j = submit; j; --j) {
        unsigned index = u32(r->sq,64)[(*head+j-1)&7];
        struct io_uring_sqe *s = (struct io_uring_sqe *)r->entries + index;
        assert(s->opcode == IORING_OP_READ && !s->flags);
        int res;
        if (cqe_interrupts) { --cqe_interrupts; res = -EINTR; }
        else {
            size_t n = s->len;
            if (short_limit && n > short_limit) n = short_limit;
            ssize_t read_result = pread(s->fd, (void *)(uintptr_t)s->addr, n, (off_t)s->off);
            res = read_result < 0 ? -errno : (int)read_result;
        }
        struct io_uring_cqe *c = (struct io_uring_cqe *)(r->sq + 320) + (*cq_tail & 15);
        *c = (struct io_uring_cqe){.user_data=s->user_data, .res=res};
        ++*cq_tail;
    }
    *head += submit;
    pthread_mutex_unlock(&lock);
    return submit;
}

void *__wrap_mmap(void *a, size_t n, int prot, int flags, int fd, off_t offset) {
    if (native || fd < FAKE_FD || fd >= FAKE_FD + RINGS)
        return __real_mmap(a,n,prot,flags,fd,offset);
    assert(n == 4096 && prot == (PROT_READ | PROT_WRITE) && flags == MAP_SHARED);
    fake_ring *r = &rings[fd-FAKE_FD];
    void *p = calloc(1,n);
    assert(p);
    if (offset == IORING_OFF_SQ_RING) {
        r->sq = p;
        *u32(p,8)=7; *u32(p,12)=8; *u32(p,264)=15; *u32(p,268)=16;
    } else { assert(offset == IORING_OFF_SQES); r->entries=p; }
    ++r->maps;
    atomic_fetch_add(&mapped,1);
    return p;
}
int __wrap_munmap(void *p, size_t n) {
    for (unsigned i=0;i<RINGS;++i) {
        fake_ring *r=&rings[i];
        if (r->used && (r->sq == p || r->entries == p)) {
            assert(r->closed && !r->pending && n==4096 && r->maps);
            if (r->sq == p) r->sq=NULL; else r->entries=NULL;
            --r->maps;
            if (!r->maps) r->used=false;
            free(p);
            atomic_fetch_sub(&mapped,1);
            return 0;
        }
    }
    return __real_munmap(p,n);
}
int __wrap_close(int fd) {
    if (native || fd < FAKE_FD || fd >= FAKE_FD+RINGS) return __real_close(fd);
    fake_ring *r=&rings[fd-FAKE_FD];
    assert(r->used && !r->closed && !r->pending);
    r->closed=true;
    if (!r->maps) r->used=false;
    atomic_fetch_add(&closed_rings,1);
    return 0;
}

static uint16_t code(unsigned row, unsigned col) {
    /* Row-specific sentinels catch wrong offsets; repeated interiors ensure
     * the private filesystem fixture really exercises compressed extents. */
    if (!col || col == DIM-1)
        return (uint16_t)(0x3000 + ((row*37 + col*19) % 0x4e00));
    return (uint16_t)(0x3f00 + (row%7)*19 + col%13);
}
static int make_file(void) {
    const char *directory=getenv("LIE_ROW_ASYNC_FIXTURE_DIR");
    const char *compressed=getenv("LIE_ROW_ASYNC_FIXTURE_COMPRESSED");
    bool compress=compressed && !strcmp(compressed,"1");
    assert(!compress || (directory && native));
    int written=snprintf(fixture_path,sizeof(fixture_path),"%s/lie-row-async-XXXXXX",directory?directory:"/tmp");
    assert(written>0 && (size_t)written<sizeof(fixture_path));
    int fd=mkstemp(fixture_path);
    assert(fd>=0);
    if (compress) {
        unsigned flags=0;
        assert(!ioctl(fd,FS_IOC_GETFLAGS,&flags));
        flags=(flags|FS_COMPR_FL)&~FS_NOCOMP_FL;
        assert(!ioctl(fd,FS_IOC_SETFLAGS,&flags));
    }
    unsigned char data[BASE+ROW_BYTES];
    memset(data,0,BASE);
    assert(write(fd,data,BASE)==BASE);
    for (unsigned r=0;r<ROWS;++r) {
        for (unsigned c=0;c<DIM;++c) {
            uint16_t v=code(r,c);
            data[2*c]=(unsigned char)v; data[2*c+1]=(unsigned char)(v>>8);
        }
        assert(write(fd,data,ROW_BYTES)==ROW_BYTES);
    }
    if (compress) {
        assert(!fsync(fd));
        struct fiemap *map=calloc(1,sizeof(*map)+32*sizeof(struct fiemap_extent));
        assert(map);
        map->fm_length=UINT64_MAX; map->fm_extent_count=32; map->fm_flags=FIEMAP_FLAG_SYNC;
        assert(!ioctl(fd,FS_IOC_FIEMAP,map) && map->fm_mapped_extents && map->fm_mapped_extents<=32);
        unsigned encoded=0;
        for (unsigned i=0;i<map->fm_mapped_extents;++i)
            encoded+=(map->fm_extents[i].fe_flags&FIEMAP_EXTENT_ENCODED)!=0;
        fprintf(stderr,"private FIEMAP extents=%u encoded=%u last_flags=%u\n",map->fm_mapped_extents,
                encoded,map->fm_extents[map->fm_mapped_extents-1].fe_flags);
        assert(encoded && (map->fm_extents[map->fm_mapped_extents-1].fe_flags&FIEMAP_EXTENT_LAST));
        assert(!posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED)); /* Only this new private file. */
        struct stat st; assert(!fstat(fd,&st));
        size_t size=(size_t)st.st_size, pages=(size+4095)/4096;
        unsigned char *resident=calloc(pages,1); assert(resident);
        void *address=mmap(NULL,size,PROT_READ,MAP_PRIVATE,fd,0); assert(address!=MAP_FAILED);
        assert(!mincore(address,size,resident));
        unsigned present=0;
        for (size_t i=0;i<pages;++i) present+=resident[i]&1;
        assert(!munmap(address,size)); free(resident);
        printf("fixture bytes=%zu encoded_extents=%u extents=%u resident_pages_before=%u/%zu\n",
               size,encoded,map->fm_mapped_extents,present,pages);
        assert(!present);
        free(map);
    }
    return fd;
}
static void raw_test(const char *which, int fd) {
    lie_row_async_batch *b=NULL;
    if (!strcmp(which,"setup-failure")) fail_setup=true;
    if (!strcmp(which,"worker-failure")) fail_worker=true;
    size_t budget=!strcmp(which,"budget") ? 4000 : 65536;
    int rc=lie_row_async_batch_create(ROW_BYTES,budget,&b);
    if (fail_setup || fail_worker || budget==4000) { assert(rc && !b); return; }
    if (rc) { fprintf(stderr,"io_uring create failed: %d (%s)\n",rc,strerror(rc)); exit(1); }
    assert(b && lie_row_async_batch_owned(b)<=budget);
    if (!strcmp(which,"partial")) partial=2;
    if (!strcmp(which,"short")) short_limit=13;
    if (!strcmp(which,"interrupt")) { syscall_interrupts=2; cqe_interrupts=3; }
    if (!strcmp(which,"poison") || !strcmp(which,"close-retry")) fail_enter=true;
    if (!strcmp(which,"close-retry")) fail_cancel=true;
    uint64_t offsets[8];
    for (unsigned i=0;i<8;++i) offsets[i]=BASE+(uint64_t)(23+i*199)*ROW_BYTES;
    if (!strcmp(which,"eof")) offsets[3]=BASE+(uint64_t)ROWS*ROW_BYTES;
    lie_row_async_result results[8];
    for (unsigned repeat=0;repeat<9;++repeat) {
        rc=lie_row_async_batch_read(b,!strcmp(which,"bad-fd") ? 9999 : fd,offsets,8,results);
        if (fail_enter) {
            assert(rc==EIO);
            for (unsigned i=0;i<8;++i) assert(!results[i].data);
            unsigned before=atomic_load(&entered_calls);
            assert(lie_row_async_batch_read(b,fd,offsets,8,results)==EIO);
            assert(atomic_load(&entered_calls)==before);
            break;
        }
        assert(!rc);
        for (unsigned i=0;i<8;++i) {
            if (!strcmp(which,"bad-fd")) { assert(results[i].error==EBADF && !results[i].data); continue; }
            if (i==3 && !strcmp(which,"eof")) { assert(results[i].error==EIO && !results[i].data); continue; }
            assert(!results[i].error && results[i].data && results[i].bytes==ROW_BYTES && results[i].calls);
            for (unsigned c=0;c<DIM;++c) {
                uint16_t v=code(23+i*199,c);
                assert(results[i].data[2*c]==(unsigned char)v && results[i].data[2*c+1]==(unsigned char)(v>>8));
            }
        }
    }
    if (fail_cancel) {
        lie_row_async_batch *retained=b;
        assert(lie_row_async_batch_close(&b)==ETIME && b==retained && atomic_load(&mapped)==2);
        fail_cancel=false;
    }
    assert(!lie_row_async_batch_close(&b) && !b);
}
static void reader_test(const char *which, int fd) {
    bool disabled=!strcmp(which,"native-fallback"), format=!strcmp(which,"format-fallback"),
         fallback=disabled || format, small=!strcmp(which,"small"), cancel=!strcmp(which,"cancel");
    assert(!setenv("LIE_DIAG_ROW_ASYNC_BATCH",disabled?"0":"1",1));
    lie_row_reader_options o; lie_row_reader_options_init(&o);
    o.descriptor=fd; o.offset=BASE; o.rows=ROWS; o.elements=DIM;
    o.readers=2; o.io=LIE_ROW_BUFFERED; o.cache_bytes=4096*ROW_BYTES;
    const char *readers=getenv("LIE_ROW_ASYNC_FIXTURE_READERS");
    if (readers) { assert(native && !strcmp(readers,"32")); o.readers=32; }
    if (format) o.elements=32;
    if (!strcmp(which,"reader-budget")) { o.cache_bytes=0; o.max_owned_bytes=25000; }
    if (!strcmp(which,"reader-create-failure")) fail_setup=true;
    lie_row_reader *r=NULL;
    lie_row_status status=lie_row_reader_create(&o,&r);
    if (o.max_owned_bytes==25000 || fail_setup) {
        assert(status!=LIE_ROW_OK && !r);
        if (!fail_setup) assert(atomic_load(&setups)>0);
        return;
    }
    if (status!=LIE_ROW_OK) { fprintf(stderr,"reader create failed: %d\n",status); exit(1); }
    size_t n=small?16:2072;
    size_t dim=o.elements;
    uint32_t *ids=malloc(n*sizeof(*ids)); float *out=malloc(n*dim*sizeof(*out));
    assert(ids && out);
    for (size_t i=0;i<n;++i) ids[i]=(uint32_t)(i%2055); /* Seven-row tail and 17 duplicate outputs. */
    if (cancel) { pthread_mutex_lock(&gate); hold=true; pthread_mutex_unlock(&gate); }
    lie_row_ticket ticket;
    assert(lie_row_reader_submit(r,ids,n,out,n*dim,LIE_ROW_DEMAND,42,&ticket)==LIE_ROW_OK);
    if (cancel) {
        struct timespec deadline; assert(!clock_gettime(CLOCK_REALTIME,&deadline)); deadline.tv_sec+=5;
        pthread_mutex_lock(&gate);
        while (!entered) assert(!pthread_cond_timedwait(&changed,&gate,&deadline));
        pthread_mutex_unlock(&gate);
        assert(lie_row_reader_cancel(r,ticket)==LIE_ROW_OK);
        pthread_mutex_lock(&gate); hold=false; pthread_cond_broadcast(&changed); pthread_mutex_unlock(&gate);
    }
    lie_row_completion c;
    assert(lie_row_reader_wait(r,ticket,&c)==LIE_ROW_OK);
    assert(c.tag==42 && c.status==(cancel?LIE_ROW_CANCELLED:LIE_ROW_OK));
    if (!cancel)
        for (size_t i=0;i<n;++i)
            for (unsigned col=0;col<dim;++col) {
                uint32_t bits; memcpy(&bits,out+i*dim+col,4);
                size_t word=ids[i]*dim+col;
                assert(bits==(uint32_t)code((unsigned)(word/DIM),(unsigned)(word%DIM))<<16);
            }
    lie_row_async_diagnostic diagnostic;
    assert(lie_row_reader_async_describe(r,&diagnostic)==LIE_ROW_OK);
    assert(diagnostic.rings==(fallback?0u:o.readers));
    if (small || fallback) assert(!diagnostic.batches);
    else assert(diagnostic.batches && diagnostic.owned_bytes && diagnostic.width==8 && !diagnostic.failures);
    if (!cancel) {
        lie_row_reader_info before,after;
        assert(lie_row_reader_describe(r,&before)==LIE_ROW_OK);
        assert(lie_row_reader_submit(r,ids,n,out,n*dim,LIE_ROW_DEMAND,43,&ticket)==LIE_ROW_OK);
        assert(lie_row_reader_wait(r,ticket,&c)==LIE_ROW_OK && c.status==LIE_ROW_OK);
        assert(lie_row_reader_describe(r,&after)==LIE_ROW_OK);
        assert(after.read_calls==before.read_calls &&
               after.cache_hits>=before.cache_hits+(n<2055?n:2055));
        printf("reader rings=%u width=%u extra_owned=%zu bytes\n",diagnostic.rings,diagnostic.width,diagnostic.owned_bytes);
    }
    int error=0; assert(lie_row_reader_close(&r,&error)==LIE_ROW_OK && !r && !error);
    free(out); free(ids);
}
int main(int argc, char **argv) {
    assert(argc==2);
    native=!strncmp(argv[1],"kernel",6) || !strcmp(argv[1],"reader-kernel");
    int fd=make_file();
    bool reader=!strcmp(argv[1],"cache") || !strcmp(argv[1],"reader-kernel") ||
        !strcmp(argv[1],"native-fallback") || !strcmp(argv[1],"format-fallback") ||
        !strcmp(argv[1],"small") || !strcmp(argv[1],"cancel") ||
        !strcmp(argv[1],"reader-budget") || !strcmp(argv[1],"reader-create-failure");
    const char *raw_case=!strncmp(argv[1],"kernel-",7)?argv[1]+7:argv[1];
    if (reader) reader_test(argv[1],fd); else raw_test(raw_case,fd);
    assert(!close(fd));
    assert(!unlink(fixture_path));
    assert(atomic_load(&setups)==atomic_load(&closed_rings) && !atomic_load(&mapped));
    printf("PASS %s (%s)\n",argv[1],native?"real kernel, private synthetic file":"simulated syscall ABI, private synthetic file");
    return 0;
}
