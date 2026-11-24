/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef LIE_ROW_RANDOM_ACCESS
#define LIE_ROW_RANDOM_ACCESS 0
#endif
#ifndef LIE_ROW_CACHE_FIRST_DIAGNOSTIC
#define LIE_ROW_CACHE_FIRST_DIAGNOSTIC 0
#endif
#ifndef LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
#define LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC 0
#endif
#ifndef LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC
#define LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC 0
#endif
#ifndef LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#define LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC 0
#endif
#ifndef LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
#define LIE_ROW_ASYNC_BATCH_DIAGNOSTIC 0
#endif
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
#include "lie/row_async_diagnostic.h"
#include "row_async_batch.h"
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC || LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC || LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC || LIE_ROW_CACHE_FIRST_DIAGNOSTIC
#error "Async batches are qualified separately from cache and service-credit policies"
#endif
#endif
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC && LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#error "Cold phase admission and per-request retention are separate qualification variants"
#endif
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
#include "lie/row_service_credits.h"
#endif
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC
#include "lie/row_phase_admission.h"
#endif
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#include "lie/row_request_retention.h"
#endif

_Static_assert(sizeof(off_t) >= 8, "64-bit file offsets are required");

enum { PAGE = 4096, READ_BATCH = 8, LARGE_GATHER = 1024 };
typedef enum { FREE, READING, FINALIZING, READY } phase;
typedef struct {
    uint32_t row, output;
} row_job;
typedef struct {
    uint32_t source, output;
} row_copy;
typedef struct {
    atomic_flag busy;
    uint32_t row;
    bool valid;
} cache_entry;
typedef struct {
    phase state;
    uint64_t generation, tag;
    lie_row_priority priority;
    row_job *jobs;
    row_copy *copies;
    size_t count, job_count, copy_count, next, pending, bytes;
    float *out;
    size_t output_bytes;
    bool cancelled;
    int io_errno;
    uint64_t submitted_ns, ready_ns;
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
    bool service_expanded;
#endif
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    uint64_t retention_end;
#endif
} request;
typedef struct {
    struct lie_row_reader *reader;
    pthread_t thread;
    void *scratch;
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
    lie_row_async_batch *async;
#endif
} worker;
struct lie_row_reader {
    lie_row_reader_options options;
    lie_row_reader_info info;
    uint64_t instance, generation;
    int fd, wake_fd;
    size_t scratch_bytes, cache_count, base_owned_bytes;
    unsigned started, joined;
    bool close_busy;
    bool closing, mutex_ready, wake_ready, done_ready;
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
    lie_row_async_diagnostic async;
#endif
#if LIE_ROW_CACHE_FIRST_DIAGNOSTIC
    bool cache_gather_first;
#endif
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
    lie_row_service_credit_policy credit_policy;
    lie_row_service_credit_info credit_info;
#endif
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC
    lie_row_phase_admission_info admission;
#endif
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    lie_row_request_retention_info retention;
#endif
    pthread_mutex_t mutex;
    pthread_cond_t wake, done;
    worker *workers;
    cache_entry *entries;
    unsigned char *cache;
    request requests[LIE_ROW_READER_MAX_REQUESTS];
};
static atomic_uint_fast64_t instances = 1;
static bool next_instance(uint64_t *out) {
    uint_fast64_t value = atomic_load(&instances);
    while (value && value < UINT64_MAX) {
        if (atomic_compare_exchange_weak(&instances, &value, value + 1)) {
            *out = value;
            return true;
        }
    }
    return false;
}
static size_t floor_power(size_t n) {
    size_t p = 1;
    if (!n)
        return 0;
    while (p <= n / 2)
        p *= 2;
    return p;
}
static bool sum(size_t *n, size_t extra) {
    if (extra > SIZE_MAX - *n)
        return false;
    *n += extra;
    return true;
}
static size_t minimum(size_t a, size_t b) { return a < b ? a : b; }
static uint64_t monotonic_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) || t.tv_sec < 0 || t.tv_nsec < 0 ||
        t.tv_nsec >= 1000000000 || (uint64_t)t.tv_sec >
            (UINT64_MAX - (uint64_t)t.tv_nsec) / 1000000000)
        return 0;
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
void lie_row_reader_options_init(lie_row_reader_options *o) {
    if (o)
        *o = (lie_row_reader_options){.abi_version = LIE_ROW_READER_ABI,
                                      .struct_bytes = sizeof(*o),
                                      .descriptor = -1,
                                      .requests = 2,
                                      .encoding = LIE_WEIGHT_ENCODING_BF16,
                                      .cache_bytes = 8u * 1024u * 1024u,
                                      .max_rows = 262144,
                                      .max_owned_bytes = 64u * 1024u * 1024u,
                                      .max_output_bytes = 128u * 1024u * 1024u};
}
static request *lookup(lie_row_reader *r, lie_row_ticket t) {
    if (t.instance != r->instance || t.slot >= r->options.requests)
        return NULL;
    request *q = r->requests + t.slot;
    return q->state != FREE && q->generation == t.generation ? q : NULL;
}
static bool cached(lie_row_reader *r, uint32_t row, float *out) {
    if (!r->cache_count)
        return false;
    size_t slot = ((uint32_t)(row * UINT32_C(2654435761))) & (r->cache_count - 1);
    cache_entry *c = r->entries + slot;
    if (atomic_flag_test_and_set_explicit(&c->busy, memory_order_acquire))
        return false;
    bool hit = c->valid && c->row == row;
    if (hit)
        (void)lie_weight_decode_f32(r->options.encoding, r->cache + slot * r->info.row_bytes,
                                    r->info.row_bytes, r->options.elements, out,
                                    r->options.elements);
    atomic_flag_clear_explicit(&c->busy, memory_order_release);
    return hit;
}
typedef struct {
    uint64_t hits, calls, bytes;
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC || LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    uint64_t published, bypassed;
#endif
} read_counts;
static int read_one(lie_row_reader *r, uint32_t row, float *out, void *scratch,
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
                    const unsigned char *prepared,
#endif
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC || LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
                    uint64_t admit_below,
#endif
                    read_counts *counts) {
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
    /* Completed ring bytes share the same publication/conversion as pread. */
    const unsigned char *encoded = prepared;
    if (!prepared) {
#endif
    if (cached(r, row, out)) {
        ++counts->hits;
        return 0;
    }
    uint64_t offset = r->options.offset + (uint64_t)row * r->info.row_bytes;
    uint64_t begin = r->info.direct ? offset & ~UINT64_C(4095) : offset;
    uint64_t end = offset + r->info.row_bytes;
    if (r->info.direct)
        end = (end + PAGE - 1) & ~UINT64_C(4095);
    size_t bytes = (size_t)(end - begin), needed = (size_t)(offset - begin) + r->info.row_bytes,
           got = 0;
    unsigned char *buffer = scratch;
    while (got < needed) {
        ++counts->calls;
        ssize_t n = pread(r->fd, buffer + got, bytes - got, (off_t)(begin + got));
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return n < 0 ? errno : EIO;
        if ((size_t)n > bytes - got)
            return EIO;
        got += (size_t)n;
        counts->bytes += (uint64_t)n;
    }
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
    encoded = buffer + (size_t)(offset - begin);
    }
#else
    const unsigned char *encoded = buffer + (size_t)(offset - begin);
#endif
    bool publish = r->cache_count != 0;
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC || LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    if (publish && admit_below && row >= admit_below) {
        publish = false;
        ++counts->bypassed;
    }
#endif
    if (publish) {
        size_t slot = ((uint32_t)(row * UINT32_C(2654435761))) & (r->cache_count - 1);
        cache_entry *c = r->entries + slot;
        if (!atomic_flag_test_and_set_explicit(&c->busy, memory_order_acquire)) {
            memcpy(r->cache + slot * r->info.row_bytes, encoded, r->info.row_bytes);
            c->row = row;
            c->valid = true;
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC || LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
            ++counts->published;
#endif
            atomic_flag_clear_explicit(&c->busy, memory_order_release);
        }
    }
    return lie_weight_decode_f32(r->options.encoding, encoded, r->info.row_bytes,
                                 r->options.elements, out, r->options.elements) == LIE_WEIGHT_OK
               ? 0
               : EIO;
}
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
_Static_assert((unsigned)READ_BATCH == (unsigned)LIE_ROW_ASYNC_WIDTH,
               "Preserve the existing eight-row batch");
static int read_many(worker *w, const row_job *jobs, size_t n, float *out, read_counts *counts) {
    lie_row_reader *r = w->reader;
    uint64_t offsets[READ_BATCH];
    size_t index[READ_BATCH], misses = 0;
    for (size_t i = 0; i < n; ++i) {
        if (cached(r, jobs[i].row, out + (size_t)jobs[i].output * r->options.elements)) {
            ++counts->hits;
            continue;
        }
        index[misses] = i;
        offsets[misses++] = r->options.offset + (uint64_t)jobs[i].row * r->info.row_bytes;
    }
    if (!misses)
        return 0;
    lie_row_async_result results[READ_BATCH] = {0};
    int error = lie_row_async_batch_read(w->async, r->fd, offsets, misses, results);
    for (size_t j = 0; j < misses; ++j) {
        counts->calls += results[j].calls;
        counts->bytes += results[j].bytes;
    }
    if (error)
        return error;
    for (size_t j = 0; j < misses; ++j) {
        row_job job = jobs[index[j]];
        int rc = results[j].error;
        if (!rc)
            rc = read_one(r, job.row, out + (size_t)job.output * r->options.elements,
                          NULL, results[j].data, counts);
        if (rc && !error)
            error = rc;
    }
    return error;
}
#endif
/* Called with the mutex held and no read outstanding. While copying outside
 * the mutex, FINALIZING prevents slot/buffer reuse and cancellation only latches. */
static void finish(lie_row_reader *r, request *q) {
    q->state = FINALIZING;
    bool copy = !q->cancelled && !q->io_errno;
    pthread_mutex_unlock(&r->mutex);
    if (copy)
        for (size_t i = 0; i < q->copy_count; ++i) {
            row_copy c = q->copies[i];
            memcpy(q->out + (size_t)c.output * r->options.elements,
                   q->out + (size_t)c.source * r->options.elements,
                   r->options.elements * sizeof(float));
        }
    pthread_mutex_lock(&r->mutex);
    q->ready_ns = monotonic_ns();
    q->state = READY;
    ++r->info.ready;
    ++r->info.completed;
    if (q->cancelled)
        ++r->info.cancelled;
    if (q->io_errno)
        ++r->info.io_failures;
    uint64_t one = 1;
    ssize_t n;
    do {
        n = write(r->wake_fd, &one, sizeof(one));
    } while (n < 0 && errno == EINTR);
    /* EAGAIN means a wakeup is already pending; tickets remain authoritative. */
    (void)n;
    pthread_cond_broadcast(&r->done);
}
static request *next_request(lie_row_reader *r) {
    request *found = NULL;
    for (unsigned i = 0; i < r->options.requests; ++i) {
        request *q = r->requests + i;
        if (q->state != READING || q->cancelled || q->next == q->job_count)
            continue;
        if (!found || q->priority < found->priority ||
            (q->priority == found->priority && q->generation < found->generation))
            found = q;
    }
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
    /* Choose priority first: a lower-priority expanded prefetch must not
     * bypass queued demand merely because it has a wider credit envelope.
     * Credits cover the WHOLE pool, not a separate allowance per ticket. */
    if (found && r->credit_info.enabled && r->credit_info.issued_readers >=
            (found->service_expanded ? r->credit_info.maximum_readers
                                     : r->credit_info.initial_readers))
        return NULL;
#endif
    return found;
}
static void *run(void *context) {
    worker *w = context;
    lie_row_reader *r = w->reader;
    pthread_mutex_lock(&r->mutex);
    for (;;) {
        request *q;
        while (!(q = next_request(r)) && !r->closing)
            pthread_cond_wait(&r->wake, &r->mutex);
        if (r->closing)
            break;
        row_job jobs[READ_BATCH];
        size_t n = minimum(q->job_count >= LARGE_GATHER ? READ_BATCH : 1, q->job_count - q->next);
        memcpy(jobs, q->jobs + q->next, n * sizeof(*jobs));
        q->next += n;
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC
        /* Policy is immutable after the first submit. Copy its effective
         * value while the existing request/reader mutex is held. */
        uint64_t admit_below = r->admission.enabled &&
            q->count == r->admission.policy.request_rows && q->job_count >= LARGE_GATHER
                ? r->admission.policy.row_end : 0;
#elif LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
        const uint64_t admit_below = q->retention_end;
#endif
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
        bool sample_service = r->credit_info.enabled && !q->service_expanded &&
            q->count == r->credit_policy.request_rows && n == READ_BATCH;
        if (r->credit_info.enabled) {
            ++r->credit_info.issued_readers;
            if (r->credit_info.issued_readers > r->credit_info.peak_issued_readers)
                r->credit_info.peak_issued_readers = r->credit_info.issued_readers;
        }
#endif
        pthread_mutex_unlock(&r->mutex);
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
        uint64_t service_begin = sample_service ? monotonic_ns() : 0;
#endif
        int error = 0;
        read_counts counts = {0};
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
        const bool async = w->async && n > 1;
        if (async)
            error = read_many(w, jobs, n, q->out, &counts);
        else
#endif
        for (size_t i = 0; i < n; ++i) {
            int rc = read_one(r, jobs[i].row, q->out + (size_t)jobs[i].output * r->options.elements,
                              w->scratch,
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
                              NULL,
#endif
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC || LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
                              admit_below,
#endif
                              &counts);
            if (rc && !error)
                error = rc;
        }
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
        uint64_t service_end = sample_service ? monotonic_ns() : 0;
#endif
        pthread_mutex_lock(&r->mutex);
        r->info.cache_hits += counts.hits;
        r->info.read_calls += counts.calls;
        r->info.read_bytes += counts.bytes;
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
        if (async) {
            ++r->async.batches;
            r->async.rows += n;
            r->async.failures += error != 0;
        }
#endif
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC
        r->admission.published_rows += counts.published;
        r->admission.bypassed_rows += counts.bypassed;
#elif LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
        r->retention.published_rows += counts.published;
        r->retention.bypassed_rows += counts.bypassed;
#endif
        if (error && !q->io_errno)
            q->io_errno = error;
        q->pending -= n;
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
        if (r->credit_info.enabled)
            --r->credit_info.issued_readers; /* Once per actually issued batch. */
        if (sample_service) {
            ++r->credit_info.sampled_batches;
            if (!service_begin || !service_end || service_end < service_begin)
                ++r->credit_info.clock_failures; /* Keep initial credits. */
            else if (service_end - service_begin >= r->credit_policy.slow_batch_ns) {
                ++r->credit_info.slow_batches;
                if (!q->service_expanded && !q->cancelled && !q->io_errno &&
                        q->next < q->job_count && next_request(r) == q) {
                    q->service_expanded = true;
                    ++r->credit_info.expansions;
                    pthread_cond_broadcast(&r->wake);
                    r->info.wake_signals += r->info.readers;
                }
            }
        }
#endif
        if (!q->pending)
            finish(r, q);
    }
    pthread_mutex_unlock(&r->mutex);
    return NULL;
}
#if LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC
lie_row_status lie_row_reader_phase_admission_configure(
    lie_row_reader *r, const lie_row_phase_admission_policy *p) {
    if (!r || !p || p->request_rows < LARGE_GATHER || p->request_rows > r->options.max_rows ||
        !p->row_end || p->row_end > r->options.rows || !r->cache_count)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    lie_row_status status = LIE_ROW_INVALID;
    if (!r->closing && !r->info.submitted) {
        r->admission = (lie_row_phase_admission_info){.enabled = true, .policy = *p};
        status = LIE_ROW_OK;
    }
    pthread_mutex_unlock(&r->mutex);
    return status;
}
lie_row_status lie_row_reader_phase_admission_describe(
    lie_row_reader *r, lie_row_phase_admission_info *out) {
    if (!r || !out)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    *out = r->admission;
    pthread_mutex_unlock(&r->mutex);
    return LIE_ROW_OK;
}
#endif
static void release_request(request *q) {
    free(q->jobs);
    free(q->copies);
    q->jobs = NULL;
    q->copies = NULL;
}
static lie_row_status close_error(lie_row_reader *r, int code, int *out) {
    r->close_busy = false;
    if (out)
        *out = code;
    return LIE_ROW_IO;
}
static int close_descriptor(int *fd) {
    if (*fd < 0)
        return 0;
    int owned = *fd;
    *fd = -1; /* Linux close relinquishes its number even when it reports error. */
    return close(owned) ? errno : 0;
}
lie_row_status lie_row_reader_close(lie_row_reader **owner, int *io_errno) {
    if (io_errno)
        *io_errno = 0;
    if (!owner || !*owner)
        return LIE_ROW_OK;
    lie_row_reader *r = *owner;
    if (r->close_busy)
        return LIE_ROW_INVALID;
    r->close_busy = true;
    if (r->mutex_ready) {
        pthread_mutex_lock(&r->mutex);
        r->closing = true;
        for (unsigned i = 0; i < r->options.requests; ++i) {
            request *q = r->requests + i;
            q->cancelled = true;
            if (q->state == READING) {
                q->pending -= q->job_count - q->next;
                q->next = q->job_count;
            }
        }
        if (r->wake_ready)
            pthread_cond_broadcast(&r->wake);
        pthread_mutex_unlock(&r->mutex);
    } else
        r->closing = true; /* Partial create may fail before mutex initialization. */
    while (r->joined < r->started) {
        int code = pthread_join(r->workers[r->joined].thread, NULL);
        if (code)
            return close_error(r, code, io_errno);
        ++r->joined;
    }
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
    /* Raw ring buffers and the backing descriptor survive any failed checked
     * retirement. No new request or buffer reuse occurs after closing begins. */
    if (r->workers)
        for (unsigned i = 0; i < r->info.readers; ++i) {
            int rc = lie_row_async_batch_close(&r->workers[i].async);
            if (rc)
                return close_error(r, rc, io_errno);
        }
#endif
    int code = close_descriptor(&r->fd);
    if (code)
        return close_error(r, code, io_errno);
    code = close_descriptor(&r->wake_fd);
    if (code)
        return close_error(r, code, io_errno);
    if (r->done_ready) {
        code = pthread_cond_destroy(&r->done);
        if (code)
            return close_error(r, code, io_errno);
        r->done_ready = false;
    }
    if (r->wake_ready) {
        code = pthread_cond_destroy(&r->wake);
        if (code)
            return close_error(r, code, io_errno);
        r->wake_ready = false;
    }
    if (r->mutex_ready) {
        code = pthread_mutex_destroy(&r->mutex);
        if (code)
            return close_error(r, code, io_errno);
        r->mutex_ready = false;
    }
    if (r->workers)
        for (unsigned i = 0; i < r->info.readers; ++i)
            free(r->workers[i].scratch);
    for (unsigned i = 0; i < r->options.requests; ++i)
        release_request(r->requests + i);
    free(r->workers);
    free(r->cache);
    free(r->entries);
    free(r);
    *owner = NULL;
    return LIE_ROW_OK;
}
void lie_row_reader_destroy(lie_row_reader *r) {
    if (lie_row_reader_close(&r, NULL) != LIE_ROW_OK)
        abort();
}
static lie_row_status failed_creation(lie_row_reader *r, lie_row_reader **out,
                                      lie_row_status cause) {
    if (lie_row_reader_close(&r, NULL) != LIE_ROW_OK)
        *out = r;
    return cause;
}
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
static lie_row_status create_reader(const lie_row_reader_options *o,
                                    const lie_row_service_credit_policy *policy,
                                    lie_row_reader **out) {
#else
lie_row_status lie_row_reader_create(const lie_row_reader_options *o, lie_row_reader **out) {
#endif
    size_t row_bytes;
    if (!o || !out || o->abi_version != LIE_ROW_READER_ABI || o->struct_bytes != sizeof(*o) ||
        o->descriptor < 0 || !o->rows || o->rows > UINT64_C(4294967296) || !o->elements ||
        o->elements > 65536 || o->readers > 128 || !o->requests ||
        o->requests > LIE_ROW_READER_MAX_REQUESTS || (unsigned)o->io > LIE_ROW_DIRECT_REQUIRED ||
        !o->max_rows || o->max_rows > 1048576 || !o->max_output_bytes || !o->max_owned_bytes ||
        lie_weight_row_bytes(o->encoding, o->elements, &row_bytes) != LIE_WEIGHT_OK ||
        o->offset > INT64_MAX - PAGE || o->rows > (INT64_MAX - PAGE - o->offset) / row_bytes)
        return LIE_ROW_INVALID;
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
    if (policy && (o->readers || !policy->initial_readers ||
            policy->maximum_readers < policy->initial_readers ||
            policy->maximum_readers > 128 || policy->request_rows < LARGE_GATHER ||
            policy->request_rows > o->max_rows || !policy->slow_batch_ns))
        return LIE_ROW_INVALID;
#endif
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    unsigned readers = o->readers ? o->readers : (unsigned)minimum(32, cpus > 0 ? (size_t)cpus : 1);
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
    if (policy)
        readers = policy->maximum_readers;
#endif
    size_t cache_count = floor_power(o->cache_bytes / row_bytes), bytes = sizeof(lie_row_reader);
    size_t scratch = (row_bytes + 2 * PAGE - 2) & ~(size_t)(PAGE - 1);
    if (cache_count > SIZE_MAX / sizeof(cache_entry) || !sum(&bytes, readers * sizeof(worker)) ||
        !sum(&bytes, readers * scratch) || !sum(&bytes, cache_count * sizeof(cache_entry)) ||
        !sum(&bytes, cache_count * row_bytes) || bytes > o->max_owned_bytes)
        return LIE_ROW_LIMIT;
    struct stat st;
    if (fstat(o->descriptor, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_size < o->offset + o->rows * row_bytes)
        return LIE_ROW_INVALID;
    lie_row_reader *r = calloc(1, sizeof(*r));
    if (!r)
        return LIE_ROW_LIMIT;
    r->options = *o;
    r->fd = r->wake_fd = -1;
    r->cache_count = cache_count;
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
    if (policy)
        r->credit_policy = *policy;
    r->credit_info = (lie_row_service_credit_info){.enabled = policy != NULL,
        .initial_readers = policy ? policy->initial_readers : readers,
        .maximum_readers = readers};
#endif
#if LIE_ROW_CACHE_FIRST_DIAGNOSTIC
    /* Private comparison, latched before publishing the reader. Qualification
     * covers BF16/160 large gathers; other representations keep their path. */
    const char *cache_first = getenv("LIE_DIAG_ROW_CACHE_FIRST");
    r->cache_gather_first = cache_count && o->encoding == LIE_WEIGHT_ENCODING_BF16 &&
        o->elements == 160 && cache_first && !strcmp(cache_first, "1");
#endif
    r->scratch_bytes = scratch;
    r->base_owned_bytes = bytes;
    r->info = (lie_row_reader_info){.readers = readers,
                                    .row_bytes = row_bytes,
                                    .owned_bytes = bytes,
                                    .peak_owned_bytes = bytes};
    if (!next_instance(&r->instance))
        goto limit;
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", o->descriptor);
    if (o->io != LIE_ROW_BUFFERED)
        r->fd = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
    r->info.direct = r->fd >= 0;
    if (r->fd < 0 && o->io != LIE_ROW_DIRECT_REQUIRED)
        r->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (r->fd < 0) {
        return failed_creation(r, out, LIE_ROW_IO);
    }
#if LIE_ROW_RANDOM_ACCESS
    /* Hashed rows are scattered even when each gather is sorted. Advise only
     * our reopened descriptor: model upload and other readers keep their own
     * access policies. Filesystems can use buffered I/O for compressed extents
     * even after an O_DIRECT open. This optional hint neither preloads nor
     * discards pages; unsupported advice must not break otherwise valid I/O. */
    (void)posix_fadvise(r->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    r->wake_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (r->wake_fd < 0)
        goto limit;
    if (pthread_mutex_init(&r->mutex, NULL))
        goto limit;
    r->mutex_ready = true;
    if (pthread_cond_init(&r->wake, NULL))
        goto limit;
    r->wake_ready = true;
    if (pthread_cond_init(&r->done, NULL))
        goto limit;
    r->done_ready = true;
    r->workers = calloc(readers, sizeof(*r->workers));
    if (!r->workers)
        goto limit;
    if (cache_count) {
        r->entries = calloc(cache_count, sizeof(*r->entries));
        r->cache = malloc(cache_count * row_bytes);
        if (!r->entries || !r->cache)
            goto limit;
        for (size_t i = 0; i < cache_count; ++i)
            r->entries[i] = (cache_entry){.busy = ATOMIC_FLAG_INIT};
    }
    for (unsigned i = 0; i < readers; ++i) {
        r->workers[i].reader = r;
        if (posix_memalign(&r->workers[i].scratch, PAGE, scratch))
            goto limit;
    }
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
    const char *async_option = getenv("LIE_DIAG_ROW_ASYNC_BATCH");
    if (async_option && !strcmp(async_option, "1") && !r->info.direct &&
        o->encoding == LIE_WEIGHT_ENCODING_BF16 && o->elements == 160) {
        for (unsigned i = 0; i < readers; ++i) {
            int rc = lie_row_async_batch_create(row_bytes, o->max_owned_bytes - r->info.owned_bytes,
                                                 &r->workers[i].async);
            if (rc)
                return failed_creation(r, out, rc == ENOMEM ? LIE_ROW_LIMIT : LIE_ROW_IO);
            size_t extra = lie_row_async_batch_owned(r->workers[i].async);
            r->info.owned_bytes += extra;
            r->base_owned_bytes += extra;
            r->async.owned_bytes += extra;
            ++r->async.rings;
        }
        r->info.peak_owned_bytes = r->info.owned_bytes;
        r->async.width = READ_BATCH;
        r->async.bounded_workers_per_ring = 1;
    }
#endif
    for (unsigned i = 0; i < readers; ++i) {
        if (pthread_create(&r->workers[i].thread, NULL, run, r->workers + i))
            goto limit;
        ++r->started;
    }
    *out = r;
    return LIE_ROW_OK;
limit:
    return failed_creation(r, out, LIE_ROW_LIMIT);
}
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
lie_row_status lie_row_reader_async_describe(lie_row_reader *r, lie_row_async_diagnostic *out) {
    if (!r || !out)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    *out = r->async;
    pthread_mutex_unlock(&r->mutex);
    return LIE_ROW_OK;
}
#endif
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
lie_row_status lie_row_reader_create(const lie_row_reader_options *o, lie_row_reader **out) {
    return create_reader(o, NULL, out);
}
lie_row_status lie_row_reader_create_service_credits(const lie_row_reader_options *o,
        const lie_row_service_credit_policy *policy, lie_row_reader **out) {
    if (!policy)
        return LIE_ROW_INVALID;
    return create_reader(o, policy, out);
}
lie_row_status lie_row_reader_service_credit_describe(lie_row_reader *r,
                                                     lie_row_service_credit_info *out) {
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    if (!r || !out)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    *out = r->credit_info;
    pthread_mutex_unlock(&r->mutex);
    return LIE_ROW_OK;
}
#endif
static int compare_jobs(const void *a, const void *b) {
    uint32_t x = ((const row_job *)a)->row, y = ((const row_job *)b)->row;
    return (x > y) - (x < y);
}
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
static lie_row_status submit_retained(lie_row_reader *r, const uint32_t *rows, size_t n, float *out,
    size_t capacity, lie_row_priority priority, uint64_t tag, lie_row_ticket *ticket,
    lie_row_retention_hint retention)
#else
lie_row_status lie_row_reader_submit(lie_row_reader *r, const uint32_t *rows, size_t n, float *out,
                                     size_t capacity, lie_row_priority priority, uint64_t tag,
                                     lie_row_ticket *ticket)
#endif
{
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    if (!r || !ticket || (unsigned)priority > LIE_ROW_PREFETCH || n > r->options.max_rows ||
        (n && (!rows || !out)) || n > SIZE_MAX / r->options.elements ||
        n * r->options.elements > capacity || n * r->options.elements > SIZE_MAX / sizeof(float))
        return LIE_ROW_INVALID;
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    if (retention.row_end > r->options.rows || retention.minimum_unique_rows > r->options.max_rows)
        return LIE_ROW_INVALID;
#endif
    size_t output_bytes = n * r->options.elements * sizeof(float), hash_count = 1;
    if (output_bytes > UINTPTR_MAX - (uintptr_t)out)
        return LIE_ROW_INVALID;
    for (size_t i = 0; i < n; ++i)
        if (rows[i] >= r->options.rows)
            return LIE_ROW_INVALID;
    while (hash_count < n * 2)
        hash_count *= 2;
    size_t plan_bytes = n * (sizeof(row_job) + sizeof(row_copy)),
           hash_bytes = n ? hash_count * sizeof(uint32_t) : 0;
    pthread_mutex_lock(&r->mutex);
    lie_row_status rc = LIE_ROW_LIMIT;
    if (r->closing) {
        rc = LIE_ROW_CLOSED;
        goto refuse;
    }
    if (r->generation == UINT64_MAX ||
        output_bytes > r->options.max_output_bytes - r->info.output_bytes ||
        plan_bytes > r->options.max_owned_bytes - r->info.owned_bytes ||
        hash_bytes > r->options.max_owned_bytes - r->info.owned_bytes - plan_bytes ||
        r->info.active >= r->options.requests - (priority == LIE_ROW_PREFETCH ? 1u : 0u))
        goto refuse;
    unsigned slot = 0;
    for (unsigned i = 0; i < r->options.requests; ++i) {
        request *old = r->requests + i;
        if (old->state == FREE) {
            slot = i;
            continue;
        }
        if (output_bytes && old->output_bytes &&
            (uintptr_t)out < (uintptr_t)old->out + old->output_bytes &&
            (uintptr_t)old->out < (uintptr_t)out + output_bytes) {
            rc = LIE_ROW_INVALID;
            goto refuse;
        }
    }
    row_job *jobs = n ? malloc(n * sizeof(*jobs)) : NULL;
    row_copy *copies = n ? malloc(n * sizeof(*copies)) : NULL;
    uint32_t *hash = n ? calloc(hash_count, sizeof(*hash)) : NULL;
    if (n && (!jobs || !copies || !hash)) {
        free(jobs);
        free(copies);
        free(hash);
        goto refuse;
    }
    request *q = r->requests + slot;
    *q = (request){.state = READING,
                   .generation = ++r->generation,
                   .tag = tag,
                   .priority = priority,
                   .jobs = jobs,
                   .copies = copies,
                   .count = n,
                   .out = out,
                   .output_bytes = output_bytes,
                   .bytes = plan_bytes};
    for (size_t i = 0; i < n; ++i) {
        size_t h = ((uint32_t)(rows[i] * UINT32_C(2654435761))) & (hash_count - 1);
        while (hash[h] && jobs[hash[h] - 1].row != rows[i])
            h = (h + 1) & (hash_count - 1);
        if (hash[h])
            copies[q->copy_count++] = (row_copy){jobs[hash[h] - 1].output, (uint32_t)i};
        else {
            jobs[q->job_count] = (row_job){rows[i], (uint32_t)i};
            hash[h] = (uint32_t)++q->job_count;
        }
    }
    free(hash);
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    q->retention_end = q->job_count >= retention.minimum_unique_rows ? retention.row_end : 0;
    if (q->retention_end)
        ++r->retention.bounded_requests;
#endif
    r->info.unique_rows += q->job_count;
    r->info.owned_bytes += plan_bytes;
    size_t peak = r->info.owned_bytes + hash_bytes;
    if (peak > r->info.peak_owned_bytes)
        r->info.peak_owned_bytes = peak;
    r->info.output_bytes += output_bytes;
    if (r->info.output_bytes > r->info.peak_output_bytes)
        r->info.peak_output_bytes = r->info.output_bytes;
    ++r->info.submitted;
    ++r->info.active;
    bool large_gather = q->job_count >= LARGE_GATHER;
    bool harvest = !large_gather;
#if LIE_ROW_CACHE_FIRST_DIAGNOSTIC
    harvest |= r->cache_gather_first;
#endif
    if (harvest) {
        /* Capture existing hits before this request publishes any sorted
         * misses to workers. Values go straight into the already borrowed
         * output; duplicates still use the original output index at finish.
         * A busy cache slot remains a miss, so concurrent issued reads never
         * block admission. No extra cache/storage reservation is required. */
        size_t left = 0;
        for (size_t i = 0; i < q->job_count; ++i) {
            if (cached(r, jobs[i].row, out + (size_t)jobs[i].output * r->options.elements))
                ++r->info.cache_hits;
            else
                jobs[left++] = jobs[i];
        }
        q->job_count = left;
    }
    if (large_gather)
        qsort(jobs, q->job_count, sizeof(*jobs), compare_jobs);
    q->pending = q->job_count;
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
    if (r->credit_info.enabled && q->count == r->credit_policy.request_rows &&
            q->job_count >= LARGE_GATHER)
        ++r->credit_info.qualifying_requests;
#endif
    q->submitted_ns = monotonic_ns();
    *ticket = (lie_row_ticket){r->instance, q->generation, slot};
    if (!q->pending)
        finish(r, q);
#if LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
    else if (r->credit_info.enabled) {
        unsigned initial = r->credit_info.initial_readers;
        unsigned available = r->credit_info.issued_readers < initial
            ? initial - r->credit_info.issued_readers : 0;
        size_t batch = q->job_count >= LARGE_GATHER ? READ_BATCH : 1;
        size_t wake = minimum(available, (q->pending + batch - 1) / batch);
        for (size_t i = 0; i < wake; ++i) {
            pthread_cond_signal(&r->wake);
            ++r->info.wake_signals;
        }
    }
#endif
    else if (q->pending >= r->info.readers) {
        pthread_cond_broadcast(&r->wake);
        r->info.wake_signals += r->info.readers;
    } else
        for (size_t i = 0; i < q->pending; ++i) {
            pthread_cond_signal(&r->wake);
            ++r->info.wake_signals;
        }
    pthread_mutex_unlock(&r->mutex);
    return LIE_ROW_OK;
refuse:
    pthread_mutex_unlock(&r->mutex);
    return rc;
}
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
lie_row_status lie_row_reader_submit(lie_row_reader *r, const uint32_t *rows, size_t n, float *out,
    size_t capacity, lie_row_priority priority, uint64_t tag, lie_row_ticket *ticket) {
    return submit_retained(r, rows, n, out, capacity, priority, tag, ticket, (lie_row_retention_hint){0});
}
lie_row_status lie_row_reader_submit_retained(lie_row_reader *r, const uint32_t *rows,
    size_t n, float *out, size_t capacity, lie_row_priority priority, uint64_t tag,
    lie_row_retention_hint hint, lie_row_ticket *ticket) {
    return submit_retained(r, rows, n, out, capacity, priority, tag, ticket, hint);
}
lie_row_status lie_row_reader_retention_limit(const lie_row_reader *r, lie_row_retention_hint hint) {
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    return r && hint.row_end <= r->options.rows && hint.minimum_unique_rows <= r->options.max_rows
        ? LIE_ROW_OK : LIE_ROW_INVALID;
}
lie_row_status lie_row_reader_retention_geometry(lie_row_reader *r,
    lie_row_retention_geometry *out) {
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    if (!r || !out)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    *out = (lie_row_retention_geometry){.rows = r->options.rows, .submitted = r->info.submitted,
        .elements = r->options.elements, .configured_readers = r->options.readers,
        .readers = r->info.readers, .requests = r->options.requests,
        .encoding = r->options.encoding, .io = r->options.io, .direct = r->info.direct,
        .cache_slots = r->cache_count, .cache_payload_bytes = r->cache_count * r->info.row_bytes,
        .requested_cache_bytes = r->options.cache_bytes, .max_rows = r->options.max_rows,
        .max_owned_bytes = r->options.max_owned_bytes};
    pthread_mutex_unlock(&r->mutex);
    return LIE_ROW_OK;
}
lie_row_status lie_row_reader_retention_describe(lie_row_reader *r,
    lie_row_request_retention_info *out) {
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    if (!r || !out)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    *out = r->retention;
    pthread_mutex_unlock(&r->mutex);
    return LIE_ROW_OK;
}
#endif
static lie_row_status collect(lie_row_reader *r, lie_row_ticket t, lie_row_completion *out,
                              bool wait) {
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    if (!r || !out)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    request *q;
    while ((q = lookup(r, t)) && q->state != READY && wait)
        pthread_cond_wait(&r->done, &r->mutex);
    lie_row_status rc = LIE_ROW_STALE;
    if (q && q->state == READY) {
        *out = (lie_row_completion){.tag = q->tag, .rows = q->count,
                                    .elements = q->count * r->options.elements,
                                    .status = q->io_errno ? LIE_ROW_IO
                                            : q->cancelled ? LIE_ROW_CANCELLED : LIE_ROW_OK,
                                    .io_errno = q->io_errno,
                                    .submitted_ns = q->submitted_ns,
                                    .ready_ns = q->ready_ns};
        release_request(q);
        q->state = FREE;
        --r->info.active;
        --r->info.ready;
        ++r->info.collected;
        r->info.owned_bytes -= q->bytes;
        r->info.output_bytes -= q->output_bytes;
        rc = LIE_ROW_OK;
    } else if (q)
        rc = LIE_ROW_PENDING;
    pthread_mutex_unlock(&r->mutex);
    return rc;
}
lie_row_status lie_row_reader_collect(lie_row_reader *r, lie_row_ticket t,
                                      lie_row_completion *out) {
    return collect(r, t, out, false);
}
lie_row_status lie_row_reader_wait(lie_row_reader *r, lie_row_ticket t, lie_row_completion *out) {
    return collect(r, t, out, true);
}
lie_row_status lie_row_reader_cancel(lie_row_reader *r, lie_row_ticket t) {
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    if (!r)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    request *q = lookup(r, t);
    if (!q) {
        pthread_mutex_unlock(&r->mutex);
        return LIE_ROW_STALE;
    }
    if (!q->cancelled && q->state == READY)
        ++r->info.cancelled;
    q->cancelled = true;
    if (q->state == READING) {
        q->pending -= q->job_count - q->next;
        q->next = q->job_count;
        if (!q->pending)
            finish(r, q);
    }
    pthread_mutex_unlock(&r->mutex);
    return LIE_ROW_OK;
}
int lie_row_reader_fd(const lie_row_reader *r) { return r ? r->wake_fd : -1; }
lie_row_status lie_row_reader_drain(lie_row_reader *r) {
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    if (!r)
        return LIE_ROW_INVALID;
    uint64_t value;
    for (;;) {
        ssize_t n = read(r->wake_fd, &value, sizeof(value));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && errno == EAGAIN)
            return LIE_ROW_OK;
        if (n != (ssize_t)sizeof(value))
            return LIE_ROW_IO;
    }
}
lie_row_status lie_row_reader_describe(lie_row_reader *r, lie_row_reader_info *out) {
    if (r && r->closing)
        return LIE_ROW_CLOSED;
    if (!r || !out)
        return LIE_ROW_INVALID;
    pthread_mutex_lock(&r->mutex);
    *out = r->info;
    pthread_mutex_unlock(&r->mutex);
    return LIE_ROW_OK;
}

uint32_t lie_row_reader_elements(const lie_row_reader *r) { return r ? r->options.elements : 0; }

uint32_t lie_row_reader_capacity(const lie_row_reader *r) { return r ? r->options.requests : 0; }
bool lie_row_reader_admits(const lie_row_reader *r, size_t n) {
    if (!r || !n || n > r->options.max_rows ||
        n > r->options.max_output_bytes / sizeof(float) / r->options.elements)
        return false;
    /* max_rows is at most 1M, so all products below fit size_t. The hash
     * allocation is transient but must fit at the admission peak too. */
    size_t hash_count = 1;
    while (hash_count < n * 2) hash_count *= 2;
    size_t budget = r->options.max_owned_bytes - r->base_owned_bytes;
    size_t plan_bytes = n * (sizeof(row_job) + sizeof(row_copy));
    return plan_bytes <= budget && hash_count * sizeof(uint32_t) <= budget - plan_bytes;
}
