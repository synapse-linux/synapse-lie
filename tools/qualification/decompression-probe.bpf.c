/* SPDX-License-Identifier: MIT */
/* Metadata-only, FD-owned zstd callback observation. Never read file payloads.
 * Minimal CO-RE types describe fields, not assumed target structure offsets.
 * Target function/prototype/fields must also pass the loader's BTF gate. */
#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include "decompression-wire.h"

#define CORE __attribute__((preserve_access_index))
struct super_block { __u32 s_dev; } CORE;
struct inode { struct super_block *i_sb; unsigned long i_ino; } CORE;
struct btrfs_key { __u64 objectid; } CORE;
struct btrfs_root { struct btrfs_key root_key; } CORE;
struct btrfs_inode { struct btrfs_root *root; struct inode vfs_inode; } CORE;
struct bvec_iter { __u32 bi_size; } CORE;
struct bio { struct bvec_iter bi_iter; } CORE;
struct btrfs_bio {
    struct btrfs_inode *inode;
    __u64 file_offset;
    struct bio bio;
} CORE;
struct compressed_bio {
    __u8 compress_type;
    struct btrfs_bio *orig_bbio;
    struct btrfs_bio bbio;
} CORE;
struct pt_regs { unsigned long ax, si; } CORE;
struct trace_event_raw_sched_switch { int prev_pid, next_pid; } CORE;

struct frame {
    __u32 depth, selected_depth;
    __u64 running_since;
    struct lie_decomp_event event;
};
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __uint(map_flags, BPF_F_RDONLY_PROG);
    __type(key, __u32);
    __type(value, struct lie_decomp_config);
} configuration SEC(".maps");
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct lie_decomp_counts);
} counters SEC(".maps");
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, LIE_DECOMP_ACTIVE_MAX);
    __type(key, __u32);
    __type(value, struct frame);
} frames SEC(".maps");
struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, LIE_DECOMP_RING_BYTES);
} events SEC(".maps");

static __always_inline struct lie_decomp_counts *counts(void) {
    __u32 zero = 0;
    return bpf_map_lookup_elem(&counters, &zero);
}
#define INC(c, field) __sync_fetch_and_add(&(c)->field, 1)
#define READ(c, dst, expression) do { \
    if (bpf_core_read(&(dst), sizeof(dst), &(expression))) { \
        INC(c, read_errors); return 0; \
    } \
} while (0)

SEC("kprobe/zstd_decompress_bio")
int decomp_enter(struct pt_regs *ctx) {
    __u32 zero = 0;
    struct lie_decomp_counts *c = counts();
    /* User-space can close admission while an entry probe is still running. */
    const volatile struct lie_decomp_config *cfg = bpf_map_lookup_elem(&configuration, &zero);
    if (!c || !cfg) return 0;
    __u64 id = bpf_get_current_pid_tgid();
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
    /* Track nesting even after accepting new target callbacks has stopped. */
    if (!cfg->accept_new) return 0;
    unsigned long argument = 0;
    READ(c, argument, ctx->si); /* Same-boot BTF: cb is the SECOND argument. */
    struct compressed_bio *cb = (void *)argument;
    struct btrfs_bio *original = 0;
    struct btrfs_inode *owner = 0;
    struct super_block *sb = 0;
    struct btrfs_root *root = 0;
    unsigned long inode = 0;
    __u32 device = 0, bytes = 0;
    __u64 offset = 0, root_id = 0;
    __u8 compression = 0;
    READ(c, original, cb->orig_bbio);
    if (!original) { INC(c, read_errors); return 0; }
    READ(c, owner, original->inode);
    READ(c, inode, owner->vfs_inode.i_ino);
    if (inode != cfg->inode) return 0;
    READ(c, sb, owner->vfs_inode.i_sb);
    READ(c, device, sb->s_dev);
    if (device != cfg->device) return 0;
    READ(c, root, owner->root);
    READ(c, root_id, root->root_key.objectid);
    if (root_id != cfg->root_id) return 0;
    READ(c, offset, original->file_offset);
    /* Original logical request bytes, NOT the compressed BIO/storage bytes. */
    READ(c, bytes, original->bio.bi_iter.bi_size);
    READ(c, compression, cb->compress_type);
    if (!bytes || offset > ~(__u64)0 - bytes) { INC(c, read_errors); return 0; }
    if (offset >= cfg->end || offset + bytes <= cfg->begin) return 0;
    if (f->selected_depth) { INC(c, nested_errors); return 0; }
    __u64 at = bpf_ktime_get_ns();
    f->event = (struct lie_decomp_event){
        .version = LIE_DECOMP_VERSION, .size = sizeof(f->event),
        .start_ns = at, .offset = offset, .bytes = bytes, .inode = inode,
        .cookie = cfg->cookie, .device = device, .tid = tid,
        .tgid = id >> 32, .compression = compression, .root_id = root_id
    };
    f->running_since = at;
    f->selected_depth = f->depth;
    INC(c, selected);
    return 0;
}

static __always_inline void account(struct frame *f, __u64 at,
                                    struct lie_decomp_counts *c) {
    if (!f->running_since || at < f->running_since) { INC(c, clock_errors); return; }
    f->event.cpu_ns += at - f->running_since;
    f->running_since = 0;
}

SEC("kretprobe/zstd_decompress_bio")
int decomp_leave(struct pt_regs *ctx) {
    struct lie_decomp_counts *c = counts();
    if (!c) return 0;
    __u32 tid = (__u32)bpf_get_current_pid_tgid();
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    /* Calls already active when probes attach are outside the capture. */
    if (!f) { INC(c, unmatched_returns); return 0; }
    if (!f->depth) { INC(c, nested_errors); bpf_map_delete_elem(&frames, &tid); return 0; }
    if (f->selected_depth == f->depth) {
        __u64 at = bpf_ktime_get_ns();
        account(f, at, c);
        f->event.end_ns = at;
        unsigned long result = 0;
        if (bpf_core_read(&result, sizeof(result), &ctx->ax)) INC(c, read_errors);
        f->event.result = (__s32)result;
        if (at < f->event.start_ns || f->event.cpu_ns > at - f->event.start_ns)
            INC(c, clock_errors);
        if (bpf_ringbuf_output(&events, &f->event, sizeof(f->event), 0)) INC(c, lost);
        INC(c, completed);
        f->selected_depth = 0;
    }
    --f->depth;
    if (!f->depth && bpf_map_delete_elem(&frames, &tid)) INC(c, map_errors);
    return 0;
}

SEC("tracepoint/sched/sched_switch")
int decomp_switch(struct trace_event_raw_sched_switch *ctx) {
    struct lie_decomp_counts *c = counts();
    if (!c) return 0;
    int prev = 0, next = 0;
    READ(c, prev, ctx->prev_pid);
    READ(c, next, ctx->next_pid);
    __u64 at = bpf_ktime_get_ns();
    __u32 tid = (__u32)prev;
    struct frame *f = bpf_map_lookup_elem(&frames, &tid);
    if (f && f->selected_depth) account(f, at, c);
    tid = (__u32)next;
    f = bpf_map_lookup_elem(&frames, &tid);
    if (f && f->selected_depth) {
        if (f->running_since) INC(c, switch_errors);
        f->running_since = at;
    }
    return 0;
}

/* First-party MIT source; this kernel ABI label permits GPL-only BPF helpers.
 * System libbpf headers/library retain their own BSD/LGPL licensing. */
char LICENSE[] SEC("license") = "Dual MIT/GPL";
