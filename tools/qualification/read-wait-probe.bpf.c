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
struct task_struct { struct files_struct *files; } CORE;
struct syscall_trace_enter { unsigned long args[4]; } CORE;
struct syscall_trace_exit { long ret; } CORE;
struct trace_event_raw_sched_switch { int prev_pid, next_pid; long prev_state; } CORE;
struct trace_event_raw_sched_wakeup_template { int pid; } CORE;

struct frame {
    __u32 depth, selected_depth;
    __u64 running_since, off_since, wake_ns, raw_state, off_ns;
    __s32 stack_id;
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
    __uint(type, BPF_MAP_TYPE_STACK_TRACE);
    __uint(max_entries, LIE_RW_STACK_MAX);
    __type(key, __u32);
    __type(value, __u64[LIE_RW_STACK_DEPTH]);
} stacks SEC(".maps");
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

SEC("tracepoint/syscalls/sys_enter_pread64")
int read_enter(struct syscall_trace_enter *ctx) {
    __u32 zero = 0;
    const volatile struct lie_rw_config *cfg = bpf_map_lookup_elem(&configuration, &zero);
    struct lie_rw_counts *c = counts();
    __u64 id = bpf_get_current_pid_tgid();
    if (!cfg || !c || (id >> 32) != cfg->tgid) return 0;
    __u32 tid = (__u32)id;
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    if (!f) {
        if (!cfg->accept_new) return 0;
        struct frame empty = {};
        if (bpf_map_update_elem(&frames, &tid, &empty, BPF_NOEXIST)) {
            INC(c, map_errors); return 0;
        }
        f = bpf_map_lookup_elem(&frames, &tid);
        if (!f) { INC(c, map_errors); return 0; }
    }
    INC(c, entries);
    if (f->depth == 0xffffffffu) { INC(c, nested_errors); return 0; }
    ++f->depth;
    if (!cfg->accept_new) return 0;
    unsigned long fd = 0, arg_count = 0, offset = 0;
    READ(c, fd, ctx->args[0]);
    READ(c, arg_count, ctx->args[2]);
    READ(c, offset, ctx->args[3]);
    struct task_struct *task = (void *)bpf_get_current_task();
    struct files_struct *files = 0;
    struct fdtable *fdt = 0;
    struct file **array = 0, *file = 0;
    unsigned int max_fds = 0;
    READ(c, files, task->files);
    READ(c, fdt, files->fdt);
    READ(c, max_fds, fdt->max_fds);
    if (fd >= max_fds) return 0;
    READ(c, array, fdt->fd);
    if (bpf_probe_read_kernel(&file, sizeof(file), array + fd)) { INC(c, read_errors); return 0; }
    if (!file) return 0;
    struct inode *inode = 0;
    struct super_block *sb = 0;
    unsigned long ino = 0;
    __u32 device = 0;
    READ(c, inode, file->f_inode);
    READ(c, ino, inode->i_ino);
    if (ino != cfg->inode) return 0;
    READ(c, sb, inode->i_sb);
    READ(c, device, sb->s_dev);
    if (device != cfg->device) return 0;
    /* CO-RE container offset, never a host-layout or cross-boot constant. */
    struct btrfs_inode *owner = (void *)((char *)inode -
        bpf_core_field_offset(struct btrfs_inode, vfs_inode));
    struct btrfs_root *root = 0;
    __u64 root_id = 0;
    READ(c, root, owner->root);
    READ(c, root_id, root->root_key.objectid);
    if (root_id != cfg->root_id) return 0;
    if (!arg_count) return 0;
    if (offset > ~(__u64)0 - arg_count || offset < cfg->begin ||
        offset + arg_count > cfg->end) return 0;
    if (f->selected_depth) { INC(c, nested_errors); return 0; }
    __u64 at = bpf_ktime_get_ns();
    f->read = (struct lie_rw_event){
        .version = LIE_RW_VERSION, .size = sizeof(f->read), .kind = LIE_RW_READ,
        .tid = tid, .tgid = id >> 32, .cookie = cfg->cookie,
        .read_start_ns = at, .start_ns = at, .offset = offset,
        .bytes = arg_count, .stack_id = -1
    };
    f->off_ns = f->off_since = f->wake_ns = 0;
    f->running_since = at;
    f->selected_depth = f->depth;
    INC(c, selected);
    return 0;
}

static __always_inline void account(struct frame *f, __u64 at, struct lie_rw_counts *c) {
    if (!f->running_since || at < f->running_since) { INC(c, clock_errors); return; }
    f->read.value0 += at - f->running_since;
    f->running_since = 0;
}

SEC("tracepoint/syscalls/sys_exit_pread64")
int read_leave(struct syscall_trace_exit *ctx) {
    struct lie_rw_counts *c = counts();
    if (!c) return 0;
    __u32 tid = (__u32)bpf_get_current_pid_tgid();
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    /* Untracked/unselected calls do not become missing target records. */
    if (!f) return 0;
    if (!f->depth) { INC(c, nested_errors); bpf_map_delete_elem(&frames, &tid); return 0; }
    if (f->depth == f->selected_depth) {
        __u64 at = bpf_ktime_get_ns();
        account(f, at, c);
        f->read.end_ns = at;
        f->read.value1 = f->off_ns;
        long result = 0;
        if (bpf_core_read(&result, sizeof(result), &ctx->ret)) INC(c, read_errors);
        f->read.result = (__s64)result;
        if (f->off_since || at < f->read.start_ns ||
            f->read.value0 + f->off_ns != at - f->read.start_ns) INC(c, clock_errors);
        if (bpf_ringbuf_output(&events, &f->read, sizeof(f->read), 0)) INC(c, lost);
        INC(c, completed);
        f->selected_depth = 0;
    }
    --f->depth;
    if (!f->depth && bpf_map_delete_elem(&frames, &tid)) INC(c, map_errors);
    return 0;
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
    __u32 tid = (__u32)prev;
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    if (f && f->selected_depth) {
        account(f, at, c);
        if (f->off_since) INC(c, switch_errors);
        f->wake_ns = 0;
        f->off_since = at;
        f->raw_state = (__u64)state;
        f->stack_id = bpf_get_stackid(ctx, &stacks, 0);
        if (f->stack_id < 0) INC(c, stack_errors);
    }
    tid = (__u32)next;
    f = bpf_map_lookup_elem(&frames, &tid);
    if (f && f->selected_depth) {
        if (f->running_since || !f->off_since || at < f->off_since) {
            INC(c, switch_errors); return 0;
        }
        struct lie_rw_event e = f->read;
        e.kind = LIE_RW_OFF_CPU;
        e.start_ns = f->off_since;
        e.end_ns = at;
        e.value0 = f->wake_ns;
        e.value1 = f->raw_state;
        e.stack_id = f->stack_id;
        e.result = 0;
        if (e.value0 && (e.value0 < e.start_ns || e.value0 > at)) INC(c, clock_errors);
        if (bpf_ringbuf_output(&events, &e, sizeof(e), 0)) INC(c, lost);
        INC(c, off_cpu_events);
        f->off_ns += at - f->off_since;
        f->off_since = f->wake_ns = 0;
        f->running_since = at;
    }
    return 0;
}

SEC("tracepoint/sched/sched_wakeup")
int read_wakeup(struct trace_event_raw_sched_wakeup_template *ctx) {
    struct lie_rw_counts *c = counts();
    if (!c) return 0;
    int pid = 0;
    READ(c, pid, ctx->pid);
    __u32 tid = (__u32)pid;
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    if (f && f->selected_depth && f->off_since) {
        __u64 at = bpf_ktime_get_ns();
        if (!__sync_val_compare_and_swap(&f->wake_ns, 0, at)) INC(c, wakes);
    }
    return 0;
}

/* First-party MIT; this kernel ABI label permits GPL-only BPF helpers. */
char LICENSE[] SEC("license") = "Dual MIT/GPL";
