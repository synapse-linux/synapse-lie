/* SPDX-License-Identifier: MIT */
/* Observe only one owned TGID and its frozen file identity/byte interval.
 * Scheduler stacks explain waits inside the actual pread64 syscall, not userspace locks,
 * physical I/O bytes or elapsed model critical-path time by themselves. */
#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include "read-wait-wire.h"

#define CORE __attribute__((preserve_access_index))
struct super_block { __u32 s_dev; } CORE;
struct inode { struct super_block *i_sb; unsigned long i_ino; } CORE;
struct file { struct inode *f_inode; } CORE;
struct btrfs_key { __u64 objectid; } CORE;
struct btrfs_root { struct btrfs_key root_key; } CORE;
struct btrfs_inode { struct btrfs_root *root; struct inode vfs_inode; } CORE;
struct fdtable { unsigned int max_fds; struct file **fd; } CORE;
struct files_struct { struct fdtable *fdt; } CORE;
struct task_struct { struct files_struct *files; int pid; } CORE;
struct syscall_trace_enter { unsigned long args[4]; } CORE;
struct syscall_trace_exit { long ret; } CORE;
#ifdef LIE_RW_FUNCTION_HOOK
/* The x86 syscall wrapper receives its userspace register frame in %rdi.
 * CO-RE resolves both pt_regs layouts; no hard-coded register offset is used.
 * ksys_pread64 is not the target: this kernel inlines it into the wrapper. */
struct pt_regs { unsigned long di, dx, r10, ax; } CORE;
/* A notification can invoke sched_wakeup while a kprobe owns the global
 * tracing recursion guard. Poll the ring instead of observing our own wake. */
#define RW_RING_FLAGS BPF_RB_NO_WAKEUP
#else
#define RW_RING_FLAGS 0
#endif
struct trace_event_raw_sched_switch { int prev_pid, next_pid; long prev_state; } CORE;
struct trace_event_raw_sched_wakeup_template { int pid; } CORE;

struct frame {
    __u32 depth, selected_depth;
    struct lie_rw_event read;
};
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __uint(map_flags, BPF_F_RDONLY_PROG);
    __type(key, __u32);
    __type(value, struct lie_rw_config);
} configuration SEC(".maps");
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct lie_rw_counts);
} counters SEC(".maps");
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, LIE_RW_ACTIVE_MAX);
    __type(key, __u32);
    __type(value, struct frame);
} frames SEC(".maps");
struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, LIE_RW_RING_BYTES);
} events SEC(".maps");

static __always_inline struct lie_rw_counts *counts(void) {
    __u32 zero = 0;
    return bpf_map_lookup_elem(&counters, &zero);
}
#define INC(c, field) __sync_fetch_and_add(&(c)->field, 1)
#define READ(c, dst, field) do { \
    if (bpf_core_read(&(dst), sizeof(dst), &(field))) { \
        INC(c, read_errors); return 0; \
    } \
} while (0)
#define READ_ENTRY(c, dst, field) do { \
    if (bpf_core_read(&(dst), sizeof(dst), &(field))) { \
        INC(c, read_errors); INC(c, entry_errors); return 0; \
    } \
} while (0)
#define REJECT(c, reason) do { INC(c, rejected_##reason); return 0; } while (0)

#ifdef LIE_RW_FUNCTION_HOOK
SEC("kprobe/__x64_sys_pread64")
int read_enter(struct pt_regs *ctx) {
#else
SEC("tracepoint/syscalls/sys_enter_pread64")
int read_enter(struct syscall_trace_enter *ctx) {
#endif
    __u32 zero = 0;
    const volatile struct lie_rw_config *cfg = bpf_map_lookup_elem(&configuration, &zero);
    struct lie_rw_counts *c = counts();
    __u64 id = bpf_get_current_pid_tgid();
    if (!cfg || !c || (id >> 32) != cfg->tgid) return 0;
    INC(c, entries);
    __u32 tid = (__u32)id;
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    if (!f) {
        if (!cfg->accept_new) REJECT(c, stopping);
        struct frame empty = {};
        if (bpf_map_update_elem(&frames, &tid, &empty, BPF_NOEXIST)) {
            INC(c, map_errors); INC(c, entry_errors); return 0;
        }
        f = bpf_map_lookup_elem(&frames, &tid);
        if (!f) { INC(c, map_errors); INC(c, entry_errors); return 0; }
    }
    if (f->depth == 0xffffffffu) { INC(c, nested_errors); INC(c, entry_errors); return 0; }
    ++f->depth;
    if (!cfg->accept_new) REJECT(c, stopping);
    unsigned long fd = 0, arg_count = 0, offset = 0;
#ifdef LIE_RW_FUNCTION_HOOK
    unsigned long pointer = 0;
    READ_ENTRY(c, pointer, ctx->di);
    struct pt_regs *args = (void *)pointer;
    READ_ENTRY(c, fd, args->di);
    READ_ENTRY(c, arg_count, args->dx);
    READ_ENTRY(c, offset, args->r10);
#else
    READ_ENTRY(c, fd, ctx->args[0]);
    READ_ENTRY(c, arg_count, ctx->args[2]);
    READ_ENTRY(c, offset, ctx->args[3]);
#endif
    struct task_struct *task = (void *)bpf_get_current_task();
    struct files_struct *files = 0;
    struct fdtable *fdt = 0;
    struct file **array = 0, *file = 0;
    unsigned int max_fds = 0;
    READ_ENTRY(c, files, task->files);
    READ_ENTRY(c, fdt, files->fdt);
    READ_ENTRY(c, max_fds, fdt->max_fds);
    if (fd >= max_fds) REJECT(c, fd);
    READ_ENTRY(c, array, fdt->fd);
    if (bpf_probe_read_kernel(&file, sizeof(file), array + fd)) {
        INC(c, read_errors); INC(c, entry_errors); return 0;
    }
    if (!file) REJECT(c, file);
    struct inode *inode = 0;
    struct super_block *sb = 0;
    unsigned long ino = 0;
    __u32 device = 0;
    READ_ENTRY(c, inode, file->f_inode);
    READ_ENTRY(c, ino, inode->i_ino);
    if (ino != cfg->inode) REJECT(c, inode);
    READ_ENTRY(c, sb, inode->i_sb);
    READ_ENTRY(c, device, sb->s_dev);
    if (device != cfg->device) REJECT(c, device);
    /* CO-RE container offset, never a host-layout or cross-boot constant. */
    struct btrfs_inode *owner = (void *)((char *)inode -
        bpf_core_field_offset(struct btrfs_inode, vfs_inode));
    struct btrfs_root *root = 0;
    __u64 root_id = 0;
    READ_ENTRY(c, root, owner->root);
    READ_ENTRY(c, root_id, root->root_key.objectid);
    if (root_id != cfg->root_id) REJECT(c, root);
    if (!arg_count) REJECT(c, empty);
    if (offset > ~(__u64)0 - arg_count || offset < cfg->begin ||
        offset + arg_count > cfg->end) REJECT(c, range);
    if (f->selected_depth) { INC(c, nested_errors); INC(c, entry_errors); return 0; }
    /* Scheduler events use only the active key/config, not mutable read fields.
     * Publish selection before the read timestamp: any observer preemption is
     * retained as raw edges and clipped to actual read bounds offline. */
    f->selected_depth = f->depth;
    __u64 at = bpf_ktime_get_ns();
    f->read = (struct lie_rw_event){
        .version = LIE_RW_VERSION, .size = sizeof(f->read), .kind = LIE_RW_READ,
        .tid = tid, .tgid = id >> 32, .cookie = cfg->cookie,
        .read_start_ns = at, .start_ns = at, .offset = offset,
        .bytes = arg_count, .stack_depth = -1,
        .fd = (__s32)fd, .enter_cpu = bpf_get_smp_processor_id()
    };
    INC(c, selected);
    return 0;
}

#ifdef LIE_RW_FUNCTION_HOOK
SEC("kretprobe/__x64_sys_pread64")
int read_leave(struct pt_regs *ctx) {
#else
SEC("tracepoint/syscalls/sys_exit_pread64")
int read_leave(struct syscall_trace_exit *ctx) {
#endif
    struct lie_rw_counts *c = counts();
    if (!c) return 0;
    __u32 tid = (__u32)bpf_get_current_pid_tgid();
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    /* Untracked/unselected calls do not become missing target records. */
    if (!f) return 0;
    if (!f->depth) { INC(c, nested_errors); bpf_map_delete_elem(&frames, &tid); return 0; }
    if (f->depth == f->selected_depth) {
        /* This program may itself be preempted after this timestamp. Do not
         * combine later scheduler updates into an earlier end timestamp. */
        struct lie_rw_event e = f->read;
        e.end_ns = bpf_ktime_get_ns();
        e.exit_cpu = bpf_get_smp_processor_id();
        long result = 0;
#ifdef LIE_RW_FUNCTION_HOOK
        if (bpf_core_read(&result, sizeof(result), &ctx->ax)) INC(c, read_errors);
#else
        if (bpf_core_read(&result, sizeof(result), &ctx->ret)) INC(c, read_errors);
#endif
        e.result = (__s64)result;
        if (e.end_ns < e.start_ns) INC(c, clock_errors);
        if (bpf_ringbuf_output(&events, &e, sizeof(e), RW_RING_FLAGS)) INC(c, lost);
        INC(c, completed);
        f->selected_depth = 0;
    }
    --f->depth;
    if (!f->depth && bpf_map_delete_elem(&frames, &tid)) INC(c, map_errors);
    return 0;
}

static __always_inline void scheduling(void *ctx, __u32 tid, __u32 kind,
                                       __u64 at, __u64 state, struct lie_rw_counts *c) {
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    if (!f || !f->selected_depth) return;
    __u32 zero = 0;
    const struct lie_rw_config *cfg = bpf_map_lookup_elem(&configuration, &zero);
    if (!cfg) { INC(c, map_errors); return; }
    struct lie_rw_event e = {.version=LIE_RW_VERSION, .size=sizeof(e), .kind=kind,
        .tid=tid, .tgid=cfg->tgid, .cookie=cfg->cookie, .start_ns=at, .end_ns=at,
        .value1=state, .stack_depth=-1, .fd=-1,
        .enter_cpu=bpf_get_smp_processor_id(), .exit_cpu=bpf_get_smp_processor_id()};
    int with_stack = kind == LIE_RW_SWITCH_OUT;
#ifdef LIE_RW_WAKE_STACK
    with_stack = with_stack || kind == LIE_RW_WAKEUP;
    if (kind == LIE_RW_WAKEUP) e.value0 = bpf_get_current_pid_tgid();
#endif
    if (kind == LIE_RW_SWITCH_OUT) INC(c,off_cpu_events);
    else if (kind == LIE_RW_SWITCH_IN) INC(c,switch_in_events);
    else INC(c,wakes);
    if (with_stack) {
        /* Carry the complete bounded stack with this event. Stack-map hashes
         * can collide; reusing their IDs would silently relabel old samples. */
        struct lie_rw_stack_event *out = bpf_ringbuf_reserve(&events, sizeof(*out), 0);
        if (!out) { INC(c,lost); return; }
        out->event = e;
        out->event.size = sizeof(*out);
        __builtin_memset(out->addresses, 0, sizeof(out->addresses));
        long bytes = bpf_get_stack(ctx, out->addresses, sizeof(out->addresses), 0);
        if (bytes <= 0 || bytes > (long)sizeof(out->addresses) || bytes % (long)sizeof(__u64)) {
            INC(c,stack_errors);
            bpf_ringbuf_discard(out,RW_RING_FLAGS);
            return;
        }
        out->event.stack_depth = bytes / sizeof(__u64);
        bpf_ringbuf_submit(out,RW_RING_FLAGS);
        return;
    }
    if (bpf_ringbuf_output(&events,&e,sizeof(e),RW_RING_FLAGS)) INC(c,lost);
}

SEC("tracepoint/sched/sched_switch")
int read_switch(struct trace_event_raw_sched_switch *ctx) {
    struct lie_rw_counts *c = counts();
    if (!c) return 0;
    int prev = 0, next = 0;
    long state = 0;
    READ(c, prev, ctx->prev_pid);
    READ(c, next, ctx->next_pid);
    READ(c, state, ctx->prev_state);
    __u64 at = bpf_ktime_get_ns();
    scheduling(ctx,(__u32)prev,LIE_RW_SWITCH_OUT,at,(__u64)state,c);
    scheduling(ctx,(__u32)next,LIE_RW_SWITCH_IN,at,0,c);
    return 0;
}

#ifdef LIE_RW_FUNCTION_HOOK
/* Raw wakeup has a per-program recursion guard. A normal perf tracepoint
 * shares the kprobe guard and loses unrelated interrupt-context wakeups. */
SEC("raw_tp/sched_wakeup")
int read_wakeup(struct bpf_raw_tracepoint_args *ctx) {
#else
SEC("tracepoint/sched/sched_wakeup")
int read_wakeup(struct trace_event_raw_sched_wakeup_template *ctx) {
#endif
    struct lie_rw_counts *c = counts();
    if (!c) return 0;
    int pid = 0;
#ifdef LIE_RW_FUNCTION_HOOK
    struct task_struct *task = (void *)ctx->args[0];
    READ(c, pid, task->pid);
#else
    READ(c, pid, ctx->pid);
#endif
    scheduling(ctx,(__u32)pid,LIE_RW_WAKEUP,bpf_ktime_get_ns(),0,c);
    return 0;
}

/* First-party MIT; this kernel ABI label permits GPL-only BPF helpers. */
char LICENSE[] SEC("license") = "Dual MIT/GPL";
