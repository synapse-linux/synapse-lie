/* SPDX-License-Identifier: MIT */
/* Optional C17 qualification collector; no product link or tracefs mutation. */
#define _GNU_SOURCE 1
#include <bpf/bpf.h>
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <grp.h>
#include <inttypes.h>
#include <limits.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>
#include "read-wait-wire.h"

struct options {
    struct lie_rw_config cfg;
    uint64_t seconds, max_events, uid, gid;
    const char *object;
};
struct output {
    struct lie_rw_config cfg;
    uint64_t samples, reads, waits, ins, wakes, limit, bytes;
    bool failed;
};
static volatile sig_atomic_t stopped;
static void stop(int sig) { stopped = sig; }
static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
static bool number(const char *text, uint64_t max, uint64_t *out) {
    if (!text || !*text || *text < '0' || *text > '9') return false;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(text, &end, 10);
    if (errno || *end || v > max) return false;
    *out = v;
    return true;
}
static bool parse(int argc, char **argv, struct options *o) {
    const char *names[] = {"--seconds", "--max-events", "--inode", "--device",
        "--begin", "--end", "--cookie", "--uid", "--gid", "--root-id", "--tgid", "--object"};
    uint64_t values[11] = {0}, maxima[] = {1800, 8000000, UINT64_MAX,
        UINT32_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, INT_MAX, INT_MAX, UINT64_MAX, INT_MAX};
    unsigned seen = 0;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) return false;
        unsigned key = 0;
        while (key < 12 && strcmp(argv[i], names[key])) ++key;
        if (key == 12 || (seen & (1u << key))) return false;
        seen |= 1u << key;
        if (key == 11) { if (!argv[i + 1][0]) return false; o->object = argv[i + 1]; }
        else if (!number(argv[i + 1], maxima[key], &values[key])) return false;
    }
    if (seen != 4095 || !values[0] || !values[1] || !values[2] ||
        !values[3] || values[4] >= values[5] || !values[6] || !values[7] || !values[8] || !values[9] || !values[10]) return false;
    o->seconds = values[0]; o->max_events = values[1];
    o->uid = values[7]; o->gid = values[8];
    o->cfg = (struct lie_rw_config){.inode = values[2], .device = (__u32)values[3],
        .begin = values[4], .end = values[5], .cookie = values[6], .root_id = values[9], .tgid = (__u32)values[10]};
    return true;
}

static bool valid_event(const struct lie_rw_event *e, size_t size,
                        const struct lie_rw_config *c) {
    size_t expected = e->kind == LIE_RW_SWITCH_OUT ? sizeof(struct lie_rw_stack_event) : sizeof(*e);
    if (size != expected || e->size != expected || e->version != LIE_RW_VERSION ||
        e->cookie != c->cookie || e->tgid != c->tgid || !e->tid || !e->start_ns ||
        e->end_ns < e->start_ns || e->value0)
        return false;
    if (e->kind == LIE_RW_READ)
        return e->start_ns == e->read_start_ns && e->stack_depth == -1 && !e->value1 &&
            e->bytes && e->offset >= c->begin && e->offset <= UINT64_MAX-e->bytes &&
            e->offset+e->bytes <= c->end &&
            (e->result < 0 || (__u64)e->result <= e->bytes);
    if (e->start_ns != e->end_ns || e->read_start_ns || e->offset || e->bytes || e->result)
        return false;
    if (e->kind == LIE_RW_SWITCH_OUT)
        return e->stack_depth > 0 && e->stack_depth <= (int)LIE_RW_STACK_DEPTH;
    return (e->kind == LIE_RW_SWITCH_IN || e->kind == LIE_RW_WAKEUP) && e->stack_depth == -1 && !e->value1;
}

static int sample(void *opaque, void *data, size_t size) {
    struct output *o = opaque;
    struct lie_rw_event e;
    if (size < sizeof(e)) { o->failed = true; return -EINVAL; }
    memcpy(&e, data, sizeof(e));
    if (!valid_event(&e, size, &o->cfg)) {
        fprintf(stderr, "{\"invalid_event\":true,\"kind\":%u,\"tid\":%u,"
            "\"read_start_ns\":%" PRIu64 ",\"start_ns\":%" PRIu64 ",\"end_ns\":%" PRIu64
            ",\"value0\":%" PRIu64 ",\"value1\":%" PRIu64 ",\"offset\":%" PRIu64
            ",\"bytes\":%" PRIu64 ",\"result\":%" PRId64 ",\"stack_depth\":%d}\n",
            e.kind, e.tid, (uint64_t)e.read_start_ns, (uint64_t)e.start_ns, (uint64_t)e.end_ns,
            (uint64_t)e.value0, (uint64_t)e.value1, (uint64_t)e.offset, (uint64_t)e.bytes,
            (int64_t)e.result, e.stack_depth);
        o->failed = true; return -EINVAL;
    }
    if (e.kind == LIE_RW_SWITCH_OUT) {
        __u64 addresses[LIE_RW_STACK_DEPTH];
        memcpy(addresses, (const char *)data+sizeof(e), sizeof(addresses));
        for (unsigned i=0; i<LIE_RW_STACK_DEPTH; ++i)
            if ((i<(unsigned)e.stack_depth) != (addresses[i]!=0)) {
                o->failed = true; return -EINVAL;
            }
    }
    if (o->samples >= o->limit || fwrite(data, size, 1, stdout) != 1) {
        o->failed = true; return -EINVAL;
    }
    ++o->samples; o->bytes += size;
    if (e.kind == LIE_RW_READ) ++o->reads;
    else if (e.kind == LIE_RW_SWITCH_OUT) ++o->waits;
    else if (e.kind == LIE_RW_SWITCH_IN) ++o->ins;
    else ++o->wakes;
    return 0;
}
static bool btf_gate(void) {
    struct btf *b = btf__parse("/sys/kernel/btf/vmlinux", NULL);
    if (libbpf_get_error(b)) return false;
    const char *names[] = {"syscall_trace_enter", "syscall_trace_exit", "task_struct", "files_struct", "fdtable"};
    const char *fields[] = {"args", "ret", "files", "fdt", "fd"};
    bool good=true;
    for (unsigned i=0; i<5; ++i) {
        int id=btf__find_by_name_kind(b,names[i],BTF_KIND_STRUCT);
        const struct btf_type *t=id>0 ? btf__type_by_id(b,(uint32_t)id) : NULL;
        bool found=false;
        if (t) for (unsigned j=0; j<btf_vlen(t); ++j) {
            const struct btf_member *m=btf_members(t)+j;
            const char *name=btf__name_by_offset(b,m->name_off);
            if (name && !strcmp(name,fields[i])) found=true;
        }
        good=good && found;
    }
    btf__free(b);
    return good;
}
static struct bpf_link *attach_syscall(struct bpf_object *obj, const char *name, const char *event) {
    struct bpf_program *p=bpf_object__find_program_by_name(obj,name);
    if (!p) return NULL;
    struct bpf_link *l=bpf_program__attach_tracepoint(p,"syscalls",event);
    return libbpf_get_error(l) ? NULL : l;
}
static bool counts_ok(const struct lie_rw_counts *c, const struct output *o) {
    return o->reads && c->selected == c->completed && c->completed == o->reads &&
        c->off_cpu_events == o->waits && c->switch_in_events == o->ins && c->wakes == o->wakes &&
        o->waits == o->ins && o->samples == o->reads + o->waits + o->ins + o->wakes &&
        !c->lost && !c->map_errors && !c->read_errors && !c->clock_errors &&
        !c->nested_errors && !c->switch_errors && !c->stack_errors && !o->failed;
}
static bool self_test(void) {
    struct lie_rw_config c = {.inode=7, .device=9, .begin=100, .end=200, .cookie=11, .root_id=257, .tgid=41};
    struct lie_rw_event e = {.version=LIE_RW_VERSION, .size=sizeof(e), .kind=LIE_RW_READ,
        .tid=42, .tgid=41, .read_start_ns=10, .start_ns=10, .end_ns=30,
        .offset=100, .bytes=40, .cookie=11, .result=40, .stack_depth=-1};
    bool ok = valid_event(&e, sizeof(e), &c);
    struct lie_rw_event bad = e;
#define BAD(field, value) do { bad = e; bad.field = (value); \
    ok = ok && !valid_event(&bad, sizeof(bad), &c); } while (0)
    BAD(version, 1); BAD(size, 0); BAD(kind, 0); BAD(start_ns, 31); BAD(value0, 21);
    BAD(value1, 11); BAD(tgid, 8); BAD(cookie, 12); BAD(offset, UINT64_MAX);
    BAD(offset, 200); BAD(offset, 99); BAD(bytes, 0); BAD(tid, 0); BAD(stack_depth, 1); BAD(result, 41);
#undef BAD
    e.kind=LIE_RW_SWITCH_OUT; e.start_ns=e.end_ns=12; e.read_start_ns=e.offset=e.bytes=0;
    e.value1=2; e.stack_depth=2; e.result=0; e.size=sizeof(struct lie_rw_stack_event);
    ok = ok && valid_event(&e, e.size, &c);
    e.value0=25; ok = ok && !valid_event(&e, e.size, &c);
    e.value0=0; e.stack_depth=0; ok = ok && !valid_event(&e, e.size, &c);
    e.stack_depth=65; ok = ok && !valid_event(&e, e.size, &c);
    e.kind=LIE_RW_SWITCH_IN; e.value1=0; e.size=sizeof(e); e.stack_depth=-1;
    ok = ok && valid_event(&e,sizeof(e),&c);
    e.kind=LIE_RW_WAKEUP; ok = ok && valid_event(&e,sizeof(e),&c);
    struct lie_rw_counts totals = {.selected=1, .completed=1, .off_cpu_events=1, .switch_in_events=1};
    struct output o = {.samples=3, .reads=1, .waits=1, .ins=1};
    ok = ok && counts_ok(&totals, &o);
    totals.lost=1; ok = ok && !counts_ok(&totals, &o); totals.lost=0;
    totals.stack_errors=1; ok = ok && !counts_ok(&totals, &o); totals.stack_errors=0;
    totals.selected=2; ok = ok && !counts_ok(&totals, &o);
    printf("{\"self_test\":%s,\"GPU_used\":false,\"probe_attached\":false}\n", ok ? "true" : "false");
    return ok;
}
int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return self_test() ? 0 : 1;
    struct options o = {0};
    if (!parse(argc, argv, &o)) {
        fputs("Usage: read-wait-capture --self-test | --object FILE --seconds N "
            "--max-events N --inode N --device N --root-id N --begin N --end N --cookie N --uid N --gid N --tgid N\n", stderr);
        return 2;
    }
    uint16_t endian = 1;
    if (*(unsigned char *)&endian != 1 || geteuid() != 0 || !btf_gate()) {
        fputs("Root, little-endian and compatible same-boot BTF are required.\n", stderr); return 1;
    }
    struct sigaction sa = {.sa_handler = stop}; sigemptyset(&sa.sa_mask);
    if (sigaction(SIGUSR1, &sa, NULL) || sigaction(SIGTERM, &sa, NULL) ||
        sigaction(SIGINT, &sa, NULL) || sigaction(SIGALRM, &sa, NULL)) return 1;
    alarm((unsigned)o.seconds + 15);
    struct bpf_object *obj = bpf_object__open_file(o.object, NULL);
    if (libbpf_get_error(obj)) return 1;
    struct bpf_link *links[4] = {0};
    struct bpf_link_info link_info[4] = {0};
    uint32_t program_ids[4] = {0};
    struct ring_buffer *rb = NULL;
    struct output output = {.cfg = o.cfg, .limit = o.max_events};
    struct lie_rw_counts total = {0};
    uint32_t zero = 0;
    int cfg_fd = -1, count_fd = -1, frames_fd = -1, result = 1;
    bool frames_drained = false;
    const char *reason = "initialization_error";
    uint64_t start = now();
    if (!start || bpf_object__load(obj)) goto cleanup;
    cfg_fd = bpf_object__find_map_fd_by_name(obj, "configuration");
    count_fd = bpf_object__find_map_fd_by_name(obj, "counters");
    frames_fd = bpf_object__find_map_fd_by_name(obj, "frames");
    int event_fd = bpf_object__find_map_fd_by_name(obj, "events");
    if (cfg_fd < 0 || count_fd < 0 || frames_fd < 0 || event_fd < 0 ||
        bpf_map_update_elem(cfg_fd, &zero, &o.cfg, BPF_ANY)) goto cleanup;
    rb = ring_buffer__new(event_fd, sample, &output, NULL);
    if (!rb) goto cleanup;
    struct bpf_program *sched = bpf_object__find_program_by_name(obj, "read_switch");
    if (!sched) goto cleanup;
    links[0] = bpf_program__attach_tracepoint(sched, "sched", "sched_switch");
    if (libbpf_get_error(links[0])) { links[0] = NULL; goto cleanup; }
    struct bpf_program *wakeup = bpf_object__find_program_by_name(obj, "read_wakeup");
    if (!wakeup) goto cleanup;
    links[1] = bpf_program__attach_tracepoint(wakeup, "sched", "sched_wakeup");
    if (libbpf_get_error(links[1])) { links[1]=NULL; goto cleanup; }
    links[2] = attach_syscall(obj, "read_leave", "sys_exit_pread64");
    links[3] = attach_syscall(obj, "read_enter", "sys_enter_pread64");
    if (!links[2] || !links[3]) goto cleanup;
    for (size_t i=0; i<4; ++i) {
        uint32_t info_size=sizeof(link_info[i]);
        if (bpf_obj_get_info_by_fd(bpf_link__fd(links[i]), &link_info[i], &info_size) ||
            !link_info[i].id || !link_info[i].prog_id) goto cleanup;
        program_ids[i]=link_info[i].prog_id;
    }
    if (setgroups(0, NULL) || setgid((gid_t)o.gid) || setuid((uid_t)o.uid) ||
        geteuid() != o.uid || getegid() != o.gid || prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) {
        reason = "credential_drop_failed"; goto cleanup;
    }
    if (setvbuf(stdout, NULL, _IOFBF, 65536) || fwrite("LIERDW03", 8, 1, stdout) != 1) goto cleanup;
    output.bytes = 8;
    o.cfg.accept_new = 1;
    if (bpf_map_update_elem(cfg_fd, &zero, &o.cfg, BPF_ANY)) goto cleanup;
    fprintf(stderr, "{\"ready\":true,\"pid\":%ld,\"uid\":%lu,\"gid\":%lu,"
        "\"start_ns\":%" PRIu64 ",\"clock\":\"CLOCK_MONOTONIC\",\"attach_mode\":\"LINK\","
        "\"program_ids\":[%u,%u,%u,%u],\"link_ids\":[%u,%u,%u,%u]}\n",
        (long)getpid(), (unsigned long)geteuid(), (unsigned long)getegid(), now(),
        program_ids[0], program_ids[1], program_ids[2], program_ids[3],
        link_info[0].id, link_info[1].id, link_info[2].id, link_info[3].id);
    fflush(stderr);
    reason = "duration"; result = 0;
    while (!stopped) {
        uint64_t at = now();
        if (!at || at < start) { reason = "clock_error"; result = 1; break; }
        if (at - start >= o.seconds * UINT64_C(1000000000)) break;
        int n = ring_buffer__poll(rb, 20);
        if (n < 0 && n != -EINTR) { reason = "capture_error"; result = 1; break; }
    }
    if (stopped == SIGUSR1) reason = "requested";
    else if (stopped) { reason = "cancelled"; result = 1; }
    o.cfg.accept_new = 0;
    if (bpf_map_update_elem(cfg_fd, &zero, &o.cfg, BPF_ANY)) result = 1;
    uint64_t drain_start = now();
    for (;;) {
        int n = ring_buffer__poll(rb, 10);
        if (n < 0 && n != -EINTR) { result = 1; break; }
        if (bpf_map_lookup_elem(count_fd, &zero, &total)) { result = 1; break; }
        uint32_t tid = 0;
        errno = 0;
        int next = bpf_map_get_next_key(frames_fd, NULL, &tid);
        if (next && errno != ENOENT) { result = 1; break; }
        if (next && total.selected == total.completed) { frames_drained = true; break; }
        uint64_t at = now();
        if (!at || at < drain_start || at - drain_start > UINT64_C(5000000000)) {
            reason = "inflight_timeout"; result = 1; break;
        }
    }
cleanup:
    /* Closing every owned link prevents attachment persistence on all exits. */
    bool detached = true;
    for (size_t i = 4; i > 0; --i)
        if (bpf_link__destroy(links[i - 1])) { detached = false; result = 1; }
    if (rb && ring_buffer__consume(rb) < 0) result = 1;
    if (count_fd < 0 || bpf_map_lookup_elem(count_fd, &zero, &total) ||
        !frames_drained || !counts_ok(&total, &output) || fflush(stdout) || ferror(stdout)) result = 1;
    fprintf(stderr, "{\"exit_code\":%d,\"reason\":\"%s\",\"samples\":%" PRIu64
        ",\"bytes\":%" PRIu64 ",\"entries\":%llu,\"selected\":%llu,\"completed\":%llu,"
        "\"lost\":%llu,\"map_errors\":%llu,\"read_errors\":%llu,\"clock_errors\":%llu,"
        "\"nested_errors\":%llu,\"off_cpu_events\":%llu,\"switch_errors\":%llu,\"stack_errors\":%llu,\"wakes\":%llu,\"read_events\":%" PRIu64 ",\"switch_out_events\":%" PRIu64 ","
        "\"switch_in_events\":%llu,\"wakeup_events\":%" PRIu64 ","
        "\"links_closed\":%s,\"frames_drained\":%s,\"end_ns\":%" PRIu64 "}\n", result, reason,
        output.samples, output.bytes, total.entries, total.selected, total.completed,
        total.lost, total.map_errors, total.read_errors, total.clock_errors,
        total.nested_errors, total.off_cpu_events, total.switch_errors, total.stack_errors, total.wakes, output.reads, output.waits,
        total.switch_in_events,output.wakes,
        detached ? "true" : "false", frames_drained ? "true" : "false", now());
    ring_buffer__free(rb);
    bpf_object__close(obj);
    return result;
}
