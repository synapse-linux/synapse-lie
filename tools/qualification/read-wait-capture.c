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
#include <stddef.h>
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
enum { PROGRAMS = 4 };
static const char *const program_names[PROGRAMS] = {
    "read_switch", "read_wakeup", "read_leave", "read_enter"
};
#ifdef LIE_RW_FUNCTION_HOOK
#define READ_BOUNDARY "x86_64-syscall-function"
#define WAKEUP_BOUNDARY "raw-sched-wakeup"
#else
#define READ_BOUNDARY "syscall-tracepoint"
#define WAKEUP_BOUNDARY "sched-wakeup-tracepoint"
#endif
static enum bpf_prog_type program_type(unsigned index) {
#ifdef LIE_RW_FUNCTION_HOOK
    if (index >= 2) return BPF_PROG_TYPE_KPROBE;
    if (index == 1) return BPF_PROG_TYPE_RAW_TRACEPOINT;
#else
    (void)index;
#endif
    return BPF_PROG_TYPE_TRACEPOINT;
}
struct program_sample { uint32_t id; uint64_t misses; bool valid; };
static struct program_sample program_sample(struct bpf_object *obj, unsigned index,
                                             uint32_t expected_id) {
    struct bpf_program *p = bpf_object__find_program_by_name(obj, program_names[index]);
    struct bpf_prog_info info = {0};
    uint32_t size = sizeof(info);
    struct program_sample s = {0};
    if (p && expected_id &&
        !bpf_prog_get_info_by_fd(bpf_program__fd(p), &info, &size) &&
        size >= offsetof(struct bpf_prog_info, recursion_misses) + sizeof(info.recursion_misses) &&
        info.id == expected_id && info.type == program_type(index))
        s = (struct program_sample){info.id, info.recursion_misses, true};
    return s;
}
static void print_program_samples(const struct program_sample s[PROGRAMS]) {
    fputc('[', stderr);
    for (unsigned i = 0; i < PROGRAMS; ++i)
        fprintf(stderr, "%s{\"name\":\"%s\",\"id\":%u,\"valid\":%s,\"recursion_misses\":%" PRIu64 "}",
            i ? "," : "", program_names[i], s[i].id, s[i].valid ? "true" : "false", s[i].misses);
    fputc(']', stderr);
}
/* Counters precede the TGID/file filter: a nonzero delta is conservative
 * evidence of incomplete program observation, not proof of a lost target read.
 * Querying these counters does not enable global BPF runtime statistics. */
static bool program_delta(const struct program_sample before[PROGRAMS],
                          const struct program_sample after[PROGRAMS], uint64_t *misses) {
    *misses = 0;
    for (unsigned i = 0; i < PROGRAMS; ++i) {
        if (!before[i].valid || !after[i].valid || !before[i].id ||
            before[i].id != after[i].id || after[i].misses < before[i].misses ||
            after[i].misses - before[i].misses > UINT64_MAX - *misses) return false;
        *misses += after[i].misses - before[i].misses;
    }
    return true;
}
#ifdef LIE_RW_FUNCTION_HOOK
struct hook_sample { uint32_t link, program; uint64_t misses; bool valid; };
static struct hook_sample hook_sample(struct bpf_link *link, unsigned index,
                                      uint32_t expected_link, uint32_t expected_program) {
    char name[64] = {0};
    struct bpf_link_info info = {0};
    info.perf_event.kprobe.func_name = (uint64_t)(uintptr_t)name;
    info.perf_event.kprobe.name_len = sizeof(name);
    uint32_t size = sizeof(info);
    struct hook_sample result = {0};
    if (link && expected_link && expected_program && (index == 2 || index == 3) &&
        !bpf_obj_get_info_by_fd(bpf_link__fd(link), &info, &size) &&
        size >= offsetof(struct bpf_link_info, perf_event.kprobe.missed) + sizeof(info.perf_event.kprobe.missed) &&
        info.id == expected_link && info.prog_id == expected_program &&
        info.type == BPF_LINK_TYPE_PERF_EVENT &&
        info.perf_event.type == (index == 2 ? BPF_PERF_EVENT_KRETPROBE : BPF_PERF_EVENT_KPROBE) &&
        !info.perf_event.kprobe.offset && memchr(name, '\0', sizeof(name)) &&
        !strcmp(name, "__x64_sys_pread64"))
        result = (struct hook_sample){info.id, info.prog_id, info.perf_event.kprobe.missed, true};
    return result;
}
static void print_hook_samples(const struct hook_sample samples[2]) {
    fputs(",\"hook_stats\":[", stderr);
    for (unsigned i=0; i<2; ++i)
        fprintf(stderr, "%s{\"name\":\"%s\",\"link_id\":%u,\"program_id\":%u,"
            "\"valid\":%s,\"missed\":%" PRIu64 "}", i ? "," : "", program_names[i+2],
            samples[i].link, samples[i].program, samples[i].valid ? "true" : "false", samples[i].misses);
    fputc(']', stderr);
}
static bool hooks_complete(const struct hook_sample before[2], const struct hook_sample after[2]) {
    for (unsigned i=0; i<2; ++i)
        if (!before[i].valid || !after[i].valid || !before[i].link || !before[i].program ||
            before[i].link != after[i].link || before[i].program != after[i].program ||
            before[i].misses != after[i].misses) return false;
    return true;
}
#endif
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

static bool has_stack(__u32 kind) {
#ifdef LIE_RW_WAKE_STACK
    return kind == LIE_RW_SWITCH_OUT || kind == LIE_RW_WAKEUP;
#else
    return kind == LIE_RW_SWITCH_OUT;
#endif
}
static bool valid_event(const struct lie_rw_event *e, size_t size,
                        const struct lie_rw_config *c) {
    size_t expected = has_stack(e->kind) ? sizeof(struct lie_rw_stack_event) : sizeof(*e);
    bool current_task = false;
#ifdef LIE_RW_WAKE_STACK
    current_task = e->kind == LIE_RW_WAKEUP;
#endif
    if (size != expected || e->size != expected || e->version != LIE_RW_VERSION ||
        e->cookie != c->cookie || e->tgid != c->tgid || !e->tid || !e->start_ns ||
        e->end_ns < e->start_ns || (!current_task && e->value0) || e->reserved ||
        e->enter_cpu == UINT32_MAX || e->exit_cpu == UINT32_MAX)
        return false;
    if (current_task && ((!(__u32)e->value0) != (!(e->value0 >> 32))))
        return false;
    if (e->kind == LIE_RW_READ)
        return e->fd >= 0 && e->start_ns == e->read_start_ns && e->stack_depth == -1 && !e->value1 &&
            e->bytes && e->offset >= c->begin && e->offset <= UINT64_MAX-e->bytes &&
            e->offset+e->bytes <= c->end &&
            (e->result < 0 || (__u64)e->result <= e->bytes);
    if (e->fd != -1 || e->enter_cpu != e->exit_cpu ||
        e->start_ns != e->end_ns || e->read_start_ns || e->offset || e->bytes || e->result)
        return false;
    if (e->kind == LIE_RW_SWITCH_OUT)
        return e->stack_depth > 0 && e->stack_depth <= (int)LIE_RW_STACK_DEPTH;
#ifdef LIE_RW_WAKE_STACK
    if (e->kind == LIE_RW_WAKEUP)
        return !e->value1 && e->stack_depth > 0 && e->stack_depth <= (int)LIE_RW_STACK_DEPTH;
#endif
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
    if (has_stack(e.kind)) {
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
#ifdef LIE_RW_FUNCTION_HOOK
/* A raw tracepoint receives task* in args[0]; the BTF typedef includes the
 * trace infrastructure's leading void*. Reject a different callback ABI. */
static bool wakeup_btf_gate(const struct btf *b) {
    int id = btf__find_by_name_kind(b, "btf_trace_sched_wakeup", BTF_KIND_TYPEDEF);
    const struct btf_type *t = id > 0 ? btf__type_by_id(b, (uint32_t)id) : NULL;
    t = t ? btf__type_by_id(b, t->type) : NULL;
    if (!t || !btf_is_ptr(t)) return false;
    t = btf__type_by_id(b, t->type);
    if (!t || !btf_is_func_proto(t) || t->type || btf_vlen(t) != 2) return false;
    const struct btf_param *p = btf_params(t);
    const struct btf_type *context = btf__type_by_id(b, p[0].type);
    const struct btf_type *task = btf__type_by_id(b, p[1].type);
    if (!context || !btf_is_ptr(context) || context->type || !task || !btf_is_ptr(task)) return false;
    task = btf__type_by_id(b, task->type);
    if (!task || !btf_is_struct(task)) return false;
    const char *name = btf__name_by_offset(b, task->name_off);
    return name && !strcmp(name, "task_struct");
}
#endif
static bool btf_gate(void) {
    struct btf *b = btf__parse("/sys/kernel/btf/vmlinux", NULL);
    if (libbpf_get_error(b)) return false;
#ifdef LIE_RW_FUNCTION_HOOK
    const char *names[] = {"pt_regs", "pt_regs", "pt_regs", "pt_regs", "task_struct", "files_struct", "fdtable", "task_struct"};
    const char *fields[] = {"di", "dx", "r10", "ax", "files", "fdt", "fd", "pid"};
#else
    const char *names[] = {"syscall_trace_enter", "syscall_trace_exit", "task_struct", "files_struct", "fdtable"};
    const char *fields[] = {"args", "ret", "files", "fdt", "fd"};
#endif
    bool good=true;
    for (unsigned i=0; i<sizeof(names)/sizeof(*names); ++i) {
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
#ifdef LIE_RW_FUNCTION_HOOK
    good = good && btf__find_by_name_kind(b, "__x64_sys_pread64", BTF_KIND_FUNC) > 0 && wakeup_btf_gate(b);
#endif
    btf__free(b);
    return good;
}
static struct bpf_link *attach_syscall(struct bpf_object *obj, const char *name, const char *event) {
    struct bpf_program *p=bpf_object__find_program_by_name(obj,name);
    if (!p) return NULL;
#ifdef LIE_RW_FUNCTION_HOOK
    (void)event;
    struct bpf_kprobe_opts opts = {.sz = sizeof(opts),
        .retprobe = !strcmp(name, "read_leave"), .attach_mode = PROBE_ATTACH_MODE_LINK};
    struct bpf_link *l=bpf_program__attach_kprobe_opts(p,"__x64_sys_pread64",&opts);
#else
    struct bpf_link *l=bpf_program__attach_tracepoint(p,"syscalls",event);
#endif
    return libbpf_get_error(l) ? NULL : l;
}
static bool counts_ok(const struct lie_rw_counts *c, const struct output *o) {
    uint64_t remainder = c->entries;
    const uint64_t outcomes[] = {c->selected, c->rejected_stopping, c->rejected_fd,
        c->rejected_file, c->rejected_inode, c->rejected_device, c->rejected_root,
        c->rejected_empty, c->rejected_range, c->entry_errors};
    for (unsigned i = 0; i < sizeof(outcomes)/sizeof(*outcomes); ++i) {
        if (outcomes[i] > remainder) return false;
        remainder -= outcomes[i];
    }
    if (remainder) return false;
    return o->reads && c->selected == c->completed && c->completed == o->reads &&
        c->off_cpu_events == o->waits && c->switch_in_events == o->ins && c->wakes == o->wakes &&
        o->waits == o->ins && o->samples == o->reads + o->waits + o->ins + o->wakes &&
        !c->lost && !c->map_errors && !c->read_errors && !c->clock_errors &&
        !c->nested_errors && !c->switch_errors && !c->stack_errors && !c->entry_errors && !o->failed;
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
    BAD(fd, -1); BAD(reserved, 1); BAD(enter_cpu, UINT32_MAX); BAD(exit_cpu, UINT32_MAX);
#undef BAD
    e.kind=LIE_RW_SWITCH_OUT; e.start_ns=e.end_ns=12; e.read_start_ns=e.offset=e.bytes=0;
    e.value1=2; e.stack_depth=2; e.result=0; e.size=sizeof(struct lie_rw_stack_event); e.fd=-1;
    ok = ok && valid_event(&e, e.size, &c);
    e.value0=25; ok = ok && !valid_event(&e, e.size, &c);
    e.value0=0; e.stack_depth=0; ok = ok && !valid_event(&e, e.size, &c);
    e.stack_depth=65; ok = ok && !valid_event(&e, e.size, &c);
    e.kind=LIE_RW_SWITCH_IN; e.value1=0; e.size=sizeof(e); e.stack_depth=-1;
    ok = ok && valid_event(&e,sizeof(e),&c);
    e.kind=LIE_RW_WAKEUP;
#ifdef LIE_RW_WAKE_STACK
    ok = ok && !valid_event(&e,sizeof(e),&c);
    e.size=sizeof(struct lie_rw_stack_event); e.stack_depth=2;
    e.value0=(UINT64_C(90)<<32)|91;
    ok = ok && valid_event(&e,e.size,&c);
    e.value0=UINT64_C(90)<<32; ok = ok && !valid_event(&e,e.size,&c);
    e.value0=91; ok = ok && !valid_event(&e,e.size,&c);
    e.value0=0; ok = ok && valid_event(&e,e.size,&c);
    e.value1=1; ok = ok && !valid_event(&e,e.size,&c);
#else
    ok = ok && valid_event(&e,sizeof(e),&c);
#endif
    struct lie_rw_counts totals = {.entries=1, .selected=1, .completed=1, .off_cpu_events=1, .switch_in_events=1};
    struct output o = {.samples=3, .reads=1, .waits=1, .ins=1};
    ok = ok && counts_ok(&totals, &o);
    totals.lost=1; ok = ok && !counts_ok(&totals, &o); totals.lost=0;
    totals.stack_errors=1; ok = ok && !counts_ok(&totals, &o); totals.stack_errors=0;
    totals.selected=2; ok = ok && !counts_ok(&totals, &o);
    totals.selected=1; totals.entries=2; ok = ok && !counts_ok(&totals, &o);
    totals.rejected_inode=1; ok = ok && counts_ok(&totals, &o);
    totals.rejected_inode=UINT64_MAX; ok = ok && !counts_ok(&totals, &o);
    struct program_sample a[PROGRAMS], b[PROGRAMS]; uint64_t misses=0;
    for (unsigned i=0; i<PROGRAMS; ++i) a[i]=b[i]=(struct program_sample){i+1,2,true};
    ok = ok && program_delta(a,b,&misses) && misses==0;
    b[3].misses=5; ok = ok && program_delta(a,b,&misses) && misses==3;
    b[3].misses=1; ok = ok && !program_delta(a,b,&misses);
    b[3]=a[3]; b[2].id=99; ok = ok && !program_delta(a,b,&misses);
#ifdef LIE_RW_FUNCTION_HOOK
    struct hook_sample h0[2] = {{1,11,0,true},{2,12,0,true}}, h1[2];
    memcpy(h1,h0,sizeof(h0)); ok = ok && hooks_complete(h0,h1);
    h1[0].misses=1; ok = ok && !hooks_complete(h0,h1);
    h1[0]=h0[0]; h1[1].valid=false; ok = ok && !hooks_complete(h0,h1);
    h1[1]=h0[1]; h1[0].link=3; ok = ok && !hooks_complete(h0,h1);
    h1[0]=h0[0]; h1[1].program=13; ok = ok && !hooks_complete(h0,h1);
#endif
    b[2]=a[2]; b[1].valid=false; ok = ok && !program_delta(a,b,&misses);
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
    struct program_sample program_before[PROGRAMS] = {0}, program_after[PROGRAMS] = {0};
#ifdef LIE_RW_FUNCTION_HOOK
    struct hook_sample hook_before[2] = {0}, hook_after[2] = {0};
#endif
    uint64_t recursion_misses = 0;
    bool program_stats_ok = false;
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
#ifdef LIE_RW_FUNCTION_HOOK
    links[1] = bpf_program__attach_raw_tracepoint(wakeup, "sched_wakeup");
#else
    links[1] = bpf_program__attach_tracepoint(wakeup, "sched", "sched_wakeup");
#endif
    if (libbpf_get_error(links[1])) { links[1]=NULL; goto cleanup; }
    links[2] = attach_syscall(obj, "read_leave", "sys_exit_pread64");
    links[3] = attach_syscall(obj, "read_enter", "sys_enter_pread64");
    if (!links[2] || !links[3]) goto cleanup;
    for (size_t i=0; i<4; ++i) {
        uint32_t info_size=sizeof(link_info[i]);
        if (bpf_obj_get_info_by_fd(bpf_link__fd(links[i]), &link_info[i], &info_size) ||
            !link_info[i].id || !link_info[i].prog_id) goto cleanup;
        program_ids[i]=link_info[i].prog_id;
        program_before[i]=program_sample(obj, (unsigned)i, program_ids[i]);
        if (!program_before[i].valid) { reason="program_stats_unavailable"; goto cleanup; }
#ifdef LIE_RW_FUNCTION_HOOK
        if (i >= 2) {
            hook_before[i-2]=hook_sample(links[i], (unsigned)i, link_info[i].id, program_ids[i]);
            if (!hook_before[i-2].valid) { reason="hook_stats_unavailable"; goto cleanup; }
        }
#endif
    }
    if (setgroups(0, NULL) || setgid((gid_t)o.gid) || setuid((uid_t)o.uid) ||
        geteuid() != o.uid || getegid() != o.gid || prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) {
        reason = "credential_drop_failed"; goto cleanup;
    }
    if (setvbuf(stdout, NULL, _IOFBF, 65536) || fwrite(LIE_RW_MAGIC, 8, 1, stdout) != 1) goto cleanup;
    output.bytes = 8;
    o.cfg.accept_new = 1;
    if (bpf_map_update_elem(cfg_fd, &zero, &o.cfg, BPF_ANY)) goto cleanup;
    fprintf(stderr, "{\"ready\":true,\"pid\":%ld,\"uid\":%lu,\"gid\":%lu,"
        "\"start_ns\":%" PRIu64 ",\"clock\":\"CLOCK_MONOTONIC\",\"attach_mode\":\"LINK\","
        "\"program_ids\":[%u,%u,%u,%u],\"link_ids\":[%u,%u,%u,%u],\"program_stats\":",
        (long)getpid(), (unsigned long)geteuid(), (unsigned long)getegid(), now(),
        program_ids[0], program_ids[1], program_ids[2], program_ids[3],
        link_info[0].id, link_info[1].id, link_info[2].id, link_info[3].id);
    print_program_samples(program_before);
    fprintf(stderr, ",\"read_boundary\":\"%s\"", READ_BOUNDARY);
    fprintf(stderr, ",\"wakeup_boundary\":\"%s\"", WAKEUP_BOUNDARY);
#ifdef LIE_RW_WAKE_STACK
    fputs(",\"wakeup_stacks\":true", stderr);
#endif
#ifdef LIE_RW_FUNCTION_HOOK
    fputs(",\"ring_notification\":\"periodic-consume\"", stderr);
    print_hook_samples(hook_before);
#endif
    fputs("}\n", stderr);
    fflush(stderr);
    reason = "duration"; result = 0;
    while (!stopped) {
        uint64_t at = now();
        if (!at || at < start) { reason = "clock_error"; result = 1; break; }
        if (at - start >= o.seconds * UINT64_C(1000000000)) break;
        int n = ring_buffer__poll(rb, 20);
        if (n < 0 && n != -EINTR) { reason = "capture_error"; result = 1; break; }
#ifdef LIE_RW_FUNCTION_HOOK
        /* NO_WAKEUP records need explicit consumption even on epoll timeout. */
        if (ring_buffer__consume(rb) < 0) { reason = "capture_error"; result = 1; break; }
#endif
    }
    if (stopped == SIGUSR1) reason = "requested";
    else if (stopped) { reason = "cancelled"; result = 1; }
    o.cfg.accept_new = 0;
    if (bpf_map_update_elem(cfg_fd, &zero, &o.cfg, BPF_ANY)) result = 1;
    uint64_t drain_start = now();
    for (;;) {
        int n = ring_buffer__poll(rb, 10);
        if (n < 0 && n != -EINTR) { result = 1; break; }
#ifdef LIE_RW_FUNCTION_HOOK
        if (ring_buffer__consume(rb) < 0) { result = 1; break; }
#endif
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
    /* Sample return-instance exhaustion and missed kprobe hits after drain and
     * before closing the link FD. A matching program recursion count alone
     * cannot establish that the kernel invoked every return probe. */
#ifdef LIE_RW_FUNCTION_HOOK
    for (unsigned i=2; i<4; ++i)
        hook_after[i-2]=hook_sample(links[i],i,link_info[i].id,program_ids[i]);
    if (!hooks_complete(hook_before,hook_after)) {
        if (!result) reason="hook_observation_incomplete";
        result=1;
    }
#endif
    /* Closing every owned link prevents attachment persistence on all exits. */
    bool detached = true;
    for (size_t i = 4; i > 0; --i)
        if (bpf_link__destroy(links[i - 1])) { detached = false; result = 1; }
    for (unsigned i=0; i<PROGRAMS; ++i)
        program_after[i]=program_sample(obj,i,program_ids[i]);
    program_stats_ok=program_delta(program_before,program_after,&recursion_misses);
    if (!program_stats_ok || recursion_misses) {
        if (!result) reason=program_stats_ok ? "program_recursion_misses" : "program_stats_unavailable";
        result=1;
    }
    if (rb && ring_buffer__consume(rb) < 0) result = 1;
    if (count_fd < 0 || bpf_map_lookup_elem(count_fd, &zero, &total) ||
        !frames_drained || !counts_ok(&total, &output) || fflush(stdout) || ferror(stdout)) result = 1;
    fprintf(stderr, "{\"exit_code\":%d,\"reason\":\"%s\",\"samples\":%" PRIu64
        ",\"bytes\":%" PRIu64 ",\"entries\":%llu,\"selected\":%llu,\"completed\":%llu,"
        "\"lost\":%llu,\"map_errors\":%llu,\"read_errors\":%llu,\"clock_errors\":%llu,"
        "\"nested_errors\":%llu,\"off_cpu_events\":%llu,\"switch_errors\":%llu,\"stack_errors\":%llu,\"wakes\":%llu,\"read_events\":%" PRIu64 ",\"switch_out_events\":%" PRIu64 ","
        "\"switch_in_events\":%llu,\"wakeup_events\":%" PRIu64 ","
        "\"links_closed\":%s,\"frames_drained\":%s,\"end_ns\":%" PRIu64, result, reason,
        output.samples, output.bytes, total.entries, total.selected, total.completed,
        total.lost, total.map_errors, total.read_errors, total.clock_errors,
        total.nested_errors, total.off_cpu_events, total.switch_errors, total.stack_errors, total.wakes, output.reads, output.waits,
        total.switch_in_events,output.wakes,
        detached ? "true" : "false", frames_drained ? "true" : "false", now());
    fprintf(stderr, ",\"rejected_stopping\":%llu,\"rejected_fd\":%llu,\"rejected_file\":%llu,"
        "\"rejected_inode\":%llu,\"rejected_device\":%llu,\"rejected_root\":%llu,"
        "\"rejected_empty\":%llu,\"rejected_range\":%llu,\"entry_errors\":%llu,"
        "\"program_stats_complete\":%s,\"program_recursion_misses\":%" PRIu64 ",\"program_stats\":",
        total.rejected_stopping,total.rejected_fd,total.rejected_file,total.rejected_inode,
        total.rejected_device,total.rejected_root,total.rejected_empty,total.rejected_range,total.entry_errors,
        program_stats_ok ? "true" : "false",recursion_misses);
    print_program_samples(program_after);
    fprintf(stderr, ",\"read_boundary\":\"%s\"", READ_BOUNDARY);
    fprintf(stderr, ",\"wakeup_boundary\":\"%s\"", WAKEUP_BOUNDARY);
#ifdef LIE_RW_WAKE_STACK
    fputs(",\"wakeup_stacks\":true", stderr);
#endif
#ifdef LIE_RW_FUNCTION_HOOK
    print_hook_samples(hook_after);
#endif
    fputs("}\n", stderr);
    ring_buffer__free(rb);
    bpf_object__close(obj);
    return result;
}
