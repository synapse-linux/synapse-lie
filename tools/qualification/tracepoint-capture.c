/* SPDX-License-Identifier: MIT */
/* Bounded, FD-owned tracepoint capture for qualification; no tracefs writes. */
#define _GNU_SOURCE 1
#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/perf_event.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { MAX_EVENTS = 8, MAX_CPUS = 256, DATA_PAGES = 32, MAX_RECORD = 65536 };
typedef struct { uint32_t id; const char *filter; } event;
typedef struct {
    int fd;
    uint32_t event_index, cpu;
    size_t mapped, bytes;
    struct perf_event_mmap_page *meta;
    unsigned char *data;
    uint64_t tail;
} ring;
typedef struct { uint64_t bytes, records, samples, lost, throttled; bool malformed; } totals;
static volatile sig_atomic_t stopped;
static void stop(int signal_number) { stopped = signal_number; }
static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
static bool number(const char *s, uint64_t maximum, uint64_t *out) {
    if (!s || !*s || *s < '0' || *s > '9') return false;
    char *end; errno = 0;
    unsigned long long value = strtoull(s, &end, 10);
    if (errno || *end || value > maximum) return false;
    *out = value; return true;
}
static bool cpu_list(const char *s, uint32_t *ids, size_t *count) {
    *count = 0;
    if (!s || !*s || strlen(s) >= 1024) return false;
    char copy[1024]; memcpy(copy, s, strlen(s) + 1);
    char *part = copy;
    while (part) {
        char *next = strchr(part, ',');
        if (next) *next++ = '\0';
        uint64_t id;
        if (*count == MAX_CPUS || !number(part, 65535, &id)) return false;
        for (size_t i = 0; i < *count; ++i) if (ids[i] == id) return false;
        ids[(*count)++] = (uint32_t)id;
        part = next;
    }
    return *count != 0;
}
static void copy_ring(const ring *r, uint64_t at, void *out, size_t size) {
    size_t offset = (size_t)(at & (r->bytes - 1));
    size_t first = r->bytes - offset;
    if (first > size) first = size;
    memcpy(out, r->data + offset, first);
    memcpy((unsigned char *)out + first, r->data, size - first);
}
static bool drain(ring *r, FILE *out, totals *t, uint64_t limit) {
    uint64_t head = __atomic_load_n(&r->meta->data_head, __ATOMIC_ACQUIRE);
    if (head < r->tail || head - r->tail > r->bytes) {
        t->malformed = true; return false;
    }
    unsigned char record[MAX_RECORD];
    while (r->tail != head) {
        struct perf_event_header header;
        if (head - r->tail < sizeof(header)) { t->malformed = true; return false; }
        copy_ring(r, r->tail, &header, sizeof(header));
        if (header.size < sizeof(header) || header.size > head - r->tail ||
            header.size > r->bytes) { t->malformed = true; return false; }
        copy_ring(r, r->tail, record, header.size);
        if (header.type == PERF_RECORD_LOST) {
            uint64_t lost;
            if (header.size < 24) { t->malformed = true; return false; }
            memcpy(&lost, record + 16, sizeof(lost));
            if (UINT64_MAX - t->lost < lost) { t->malformed = true; return false; }
            t->lost += lost;
        } else if (header.type == PERF_RECORD_SAMPLE) {
            /* Fixed TID/TIME/CPU/RAW order. Raw payload semantics are checked
             * against the pinned event schema by the independent decoder. */
            uint32_t raw_bytes;
            if (header.size < 44) { t->malformed = true; return false; }
            memcpy(&raw_bytes, record + 32, sizeof(raw_bytes));
            if (raw_bytes < 8 || raw_bytes > header.size - 36u ||
                header.size - 36u - raw_bytes > 7u) { t->malformed = true; return false; }
            ++t->samples;
        } else if (header.type == PERF_RECORD_THROTTLE || header.type == PERF_RECORD_UNTHROTTLE) {
            if (header.size != 32) { t->malformed = true; return false; }
            ++t->throttled;
        } else {
            t->malformed = true; return false;
        }
        const uint32_t prefix[4] = {r->event_index, r->cpu, header.size, 0};
        uint64_t added = sizeof(prefix) + header.size;
        if (t->bytes > limit || added > limit - t->bytes) return false;
        if (fwrite(prefix, sizeof(prefix), 1, out) != 1 ||
            fwrite(record, header.size, 1, out) != 1) return false;
        t->bytes += added; ++t->records;
        r->tail += header.size;
    }
    __atomic_store_n(&r->meta->data_tail, r->tail, __ATOMIC_RELEASE);
    return true;
}
static bool self_test(void) {
    struct perf_event_mmap_page meta = {0};
    unsigned char data[128] = {0};
    ring r = {.fd = -1, .meta = &meta, .data = data, .bytes = sizeof(data), .tail = 120};
    const struct perf_event_header sample = {.type = PERF_RECORD_SAMPLE, .size = 48};
    memcpy(data + 120, &sample, 8); memset(data, 0, 40);
    uint32_t raw_bytes = 8; memcpy(data + 24, &raw_bytes, 4); meta.data_head = 168;
    FILE *f = tmpfile(); totals t = {0};
    bool ok = f && drain(&r, f, &t, 4096) && t.records == 1 && t.samples == 1 && t.bytes == 64 &&
              r.tail == 168 && meta.data_tail == 168;
    if (f) fclose(f);
    meta.data_head = 168 + 129; t = (totals){0};
    f = tmpfile(); ok = ok && f && !drain(&r, f, &t, 4096) && t.malformed;
    if (f) fclose(f);
    r.tail = meta.data_tail = 0; meta.data_head = 32; t = (totals){0};
    struct perf_event_header throttle = {.type = PERF_RECORD_THROTTLE, .size = 32};
    memcpy(data, &throttle, 8); f = tmpfile();
    ok = ok && f && drain(&r, f, &t, 4096) && t.throttled == 1 && t.samples == 0;
    if (f) fclose(f);
    r.tail = meta.data_tail = 0; meta.data_head = 48; t = (totals){0};
    memcpy(data, &sample, 8); raw_bytes = 65535; memcpy(data + 32, &raw_bytes, 4); f = tmpfile();
    ok = ok && f && !drain(&r, f, &t, 4096) && t.malformed;
    if (f) fclose(f);
    r.tail = meta.data_tail = 0; meta.data_head = 4; t = (totals){0};
    f = tmpfile(); ok = ok && f && !drain(&r, f, &t, 4096) && t.malformed;
    if (f) fclose(f);
    struct perf_event_header lost = {.type = PERF_RECORD_LOST, .size = 24};
    memcpy(data, &lost, 8); uint64_t id = 1, missing = 7;
    memcpy(data + 8, &id, 8); memcpy(data + 16, &missing, 8);
    meta.data_head = 24; t = (totals){0}; f = tmpfile();
    ok = ok && f && drain(&r, f, &t, 4096) && t.lost == 7;
    if (f) fclose(f);
    r.tail = meta.data_tail = 0; meta.data_head = 24; t = (totals){0}; f = tmpfile();
    ok = ok && f && !drain(&r, f, &t, 1);
    if (f) fclose(f);
    uint64_t value;
    ok = ok && number("123", 123, &value) && value == 123 &&
         !number("-1", UINT64_MAX, &value) && !number("124", 123, &value) &&
         !number("1x", 123, &value) && !number("", 123, &value);
    uint32_t ids[MAX_CPUS]; size_t count;
    ok = ok && cpu_list("0,2,7", ids, &count) && count == 3 && ids[2] == 7 &&
         !cpu_list("0,0", ids, &count) && !cpu_list("0,", ids, &count) &&
         !cpu_list("0,-1", ids, &count) && !cpu_list("", ids, &count);
    printf("{\"self_test\":%s,\"GPU_used\":false}\n", ok ? "true" : "false");
    return ok;
}
int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return self_test() ? 0 : 1;
    event events[MAX_EVENTS]; size_t event_count = 0;
    uint64_t seconds = 0, limit = 0, uid = 0, gid = 0;
    uint32_t cpus[MAX_CPUS]; size_t cpu_count = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--event")) {
            uint64_t id;
            if (event_count == MAX_EVENTS || i + 2 >= argc ||
                !number(argv[i + 1], UINT16_MAX, &id) || !id || !argv[i + 2][0] ||
                strlen(argv[i + 2]) > 2048) goto usage;
            events[event_count++] = (event){(uint32_t)id, argv[i + 2]}; i += 2;
        } else if (!strcmp(argv[i], "--cpu-list")) {
            if (cpu_count || ++i >= argc || !cpu_list(argv[i], cpus, &cpu_count)) goto usage;
        } else {
            uint64_t *target = NULL, maximum = 0;
            if (!strcmp(argv[i], "--seconds")) { target = &seconds; maximum = 1800; }
            else if (!strcmp(argv[i], "--max-bytes")) { target = &limit; maximum = UINT64_C(1073741824); }
            else if (!strcmp(argv[i], "--uid")) { target = &uid; maximum = INT_MAX; }
            else if (!strcmp(argv[i], "--gid")) { target = &gid; maximum = INT_MAX; }
            if (!target || *target || ++i >= argc || !number(argv[i], maximum, target)) goto usage;
        }
    }
    if (!seconds || limit < 4096 || !cpu_count || !event_count || !uid || !gid) goto usage;
    ring *rings = calloc(event_count * cpu_count, sizeof(*rings));
    struct pollfd *fds = calloc(event_count * cpu_count, sizeof(*fds));
    if (!rings || !fds) { free(rings); free(fds); return 1; }
    size_t count = 0; int result = 1; totals total = {0};
    uint64_t event_count_read = 0, enabled_ns_sum = 0, running_ns_sum = 0;
    const char *reason = "initialization_error";
    uint64_t start = now(); long page = sysconf(_SC_PAGESIZE);
    uint16_t endian = 1;
    if (*(unsigned char *)&endian != 1) goto cleanup;
    if (!start || page < 4096 || (page & (page - 1))) goto cleanup;
    struct sigaction sa = {.sa_handler = stop}; sigemptyset(&sa.sa_mask);
    if (sigaction(SIGTERM, &sa, NULL) || sigaction(SIGINT, &sa, NULL) ||
        sigaction(SIGALRM, &sa, NULL) || sigaction(SIGUSR1, &sa, NULL)) goto cleanup;
    alarm((unsigned)seconds + 5);
    for (size_t e = 0; e < event_count; ++e) {
        for (size_t c = 0; c < cpu_count; ++c) {
            uint32_t cpu = cpus[c];
            uint64_t at = now();
            if (stopped || !at || at < start || at - start >= seconds * UINT64_C(1000000000))
                goto cleanup;
            struct perf_event_attr attr = {.type = PERF_TYPE_TRACEPOINT,
                .size = sizeof(attr), .config = events[e].id, .sample_period = 1,
                .sample_type = PERF_SAMPLE_TID | PERF_SAMPLE_TIME | PERF_SAMPLE_CPU | PERF_SAMPLE_RAW,
                .read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING,
                .disabled = 1, .wakeup_events = 128, .use_clockid = 1, .clockid = CLOCK_MONOTONIC};
            int fd = (int)syscall(__NR_perf_event_open, &attr, -1, cpu, -1, PERF_FLAG_FD_CLOEXEC);
            if (fd < 0) { perror("perf_event_open"); goto cleanup; }
            ring *r = rings + count++;
            *r = (ring){.fd = fd, .event_index = (uint32_t)e, .cpu = cpu,
                        .mapped = (DATA_PAGES + 1) * (size_t)page};
            if (ioctl(fd, PERF_EVENT_IOC_SET_FILTER, events[e].filter)) {
                perror("PERF_EVENT_IOC_SET_FILTER"); goto cleanup;
            }
            r->meta = mmap(NULL, r->mapped, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (r->meta == MAP_FAILED) { r->meta = NULL; perror("mmap"); goto cleanup; }
            if (r->meta->data_offset != (uint64_t)page ||
                r->meta->data_size != DATA_PAGES * (uint64_t)page) goto cleanup;
            r->data = (unsigned char *)r->meta + r->meta->data_offset;
            r->bytes = r->meta->data_size;
            fds[count - 1] = (struct pollfd){.fd = fd, .events = POLLIN};
        }
    }
    /* The retained FDs carry the capture authority; drop root before enabling. */
    if (geteuid() == 0 && (setgroups(0, NULL) || setgid((gid_t)gid) || setuid((uid_t)uid))) {
        perror("drop credentials"); goto cleanup;
    }
    if (geteuid() != uid || getegid() != gid ||
        prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) goto cleanup;
    if (setvbuf(stdout, NULL, _IOFBF, 65536)) goto cleanup;
    const unsigned char magic[8] = {'L','I','E','T','R','C','E','1'};
    if (fwrite(magic, sizeof(magic), 1, stdout) != 1) goto cleanup;
    total.bytes = sizeof(magic);
    for (size_t i = 0; i < count; ++i)
        if (ioctl(rings[i].fd, PERF_EVENT_IOC_ENABLE, 0)) { perror("enable"); goto cleanup; }
    fprintf(stderr, "{\"ready\":true,\"clock\":\"CLOCK_MONOTONIC\",\"events\":%zu,"
        "\"cpu_count\":%zu,\"pid\":%ld,\"uid\":%lu,\"gid\":%lu,\"start_ns\":%" PRIu64 "}\n",
        event_count, cpu_count, (long)getpid(), (unsigned long)geteuid(), (unsigned long)getegid(), now());
    fflush(stderr); result = 0; reason = "duration";
    while (!stopped) {
        uint64_t at = now();
        if (!at || at < start) { result = 1; reason = "clock_error"; break; }
        if (at - start >= seconds * UINT64_C(1000000000)) break;
        if (poll(fds, count, 20) < 0 && errno != EINTR) { result = 1; reason = "poll_error"; break; }
        for (size_t i = 0; i < count; ++i) {
            if (fds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) {
                result = 1; reason = "poll_descriptor_error"; goto disable;
            }
            if (!drain(rings + i, stdout, &total, limit)) { result = 1; reason = "capture_error"; goto disable; }
        }
    }
    if (stopped == SIGUSR1) reason = "requested";
    else if (stopped) { reason = "cancelled"; result = 1; }
disable:
    for (size_t i = 0; i < count; ++i)
        if (ioctl(rings[i].fd, PERF_EVENT_IOC_DISABLE, 0)) result = 1;
    for (size_t i = 0; i < count; ++i) {
        uint64_t values[3];
        if (read(rings[i].fd, values, sizeof(values)) != (ssize_t)sizeof(values) ||
            UINT64_MAX - event_count_read < values[0] ||
            UINT64_MAX - enabled_ns_sum < values[1] ||
            UINT64_MAX - running_ns_sum < values[2] || values[2] > values[1]) {
            result = 1; reason = "counter_read_error"; continue;
        }
        event_count_read += values[0]; enabled_ns_sum += values[1]; running_ns_sum += values[2];
    }
    for (size_t i = 0; i < count; ++i)
        if (!drain(rings + i, stdout, &total, limit)) result = 1;
    if (fflush(stdout) || ferror(stdout) || !total.samples || total.lost || total.throttled ||
        event_count_read != total.samples || !running_ns_sum || running_ns_sum != enabled_ns_sum ||
        total.malformed) { result = 1; reason = "incomplete_or_output_error"; }
cleanup:
    for (size_t i = 0; i < count; ++i) {
        if (rings[i].meta) munmap(rings[i].meta, rings[i].mapped);
        close(rings[i].fd);
    }
    fprintf(stderr, "{\"exit_code\":%d,\"records\":%" PRIu64 ",\"bytes\":%" PRIu64
        ",\"samples\":%" PRIu64 ",\"lost\":%" PRIu64 ",\"throttled\":%" PRIu64
        ",\"event_count_read\":%" PRIu64 ",\"enabled_ns_sum\":%" PRIu64 ",\"running_ns_sum\":%" PRIu64
        ",\"malformed\":%s,\"reason\":\"%s\",\"end_ns\":%" PRIu64 "}\n",
        result, total.records, total.bytes, total.samples, total.lost, total.throttled,
        event_count_read, enabled_ns_sum, running_ns_sum,
        total.malformed ? "true" : "false", reason, now());
    free(rings); free(fds); return result;
usage:
    fputs("Usage: tracepoint-capture --self-test | --seconds N --max-bytes N --cpu-list ID,ID,... "
          "--uid N --gid N --event ID FILTER [--event ID FILTER ...]\n", stderr);
    return 2;
}
