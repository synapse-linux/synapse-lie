/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_READ_WAIT_WIRE_H
#define LIE_QUALIFICATION_READ_WAIT_WIRE_H
#include <linux/types.h>

/* Private little-endian observation ABI. No file contents are recorded. */
#ifdef LIE_RW_WAKE_STACK
#ifndef LIE_RW_FUNCTION_HOOK
#error "Wakeup stacks require the qualified raw wakeup/function boundary"
#endif
#define LIE_RW_VERSION 5u
#define LIE_RW_MAGIC "LIERDW05"
#else
#define LIE_RW_VERSION 4u
#define LIE_RW_MAGIC "LIERDW04"
#endif
#define LIE_RW_READ 1u
#define LIE_RW_SWITCH_OUT 2u
#define LIE_RW_SWITCH_IN 3u
#define LIE_RW_WAKEUP 4u
#define LIE_RW_ACTIVE_MAX 1024u
#define LIE_RW_STACK_DEPTH 64u
#define LIE_RW_RING_BYTES (8u * 1024u * 1024u)
struct lie_rw_config {
    __u64 inode, begin, end, cookie, root_id;
    __u32 device, tgid, accept_new, reserved;
};
struct lie_rw_event {
    __u32 version, size, kind, tid;
    __u64 cookie, read_start_ns, start_ns, end_ns, offset, bytes;
    /* READ: values zero. SWITCH_OUT value1 is raw prev_state. In v5 WAKEUP
     * value0 holds the observed current TGID/TID, and an inline kernel stack
     * follows. In interrupt context this is the interrupted task, not a claim
     * that its userspace code caused completion. PID zero is valid for idle.
     * Intervals are joined offline. No file contents are recorded. */
    __u64 value0, value1;
    __s64 result;
    /* SWITCH_OUT carries this many inline PCs; other events use -1. */
    __s32 stack_depth;
    __u32 tgid;
    /* Read identity and observed CPUs, not a claim about physical I/O. */
    __s32 fd;
    __u32 enter_cpu, exit_cpu, reserved;
};
struct lie_rw_stack_event {
    struct lie_rw_event event;
    __u64 addresses[LIE_RW_STACK_DEPTH];
};
struct lie_rw_counts {
    __u64 entries, selected, completed, off_cpu_events;
    __u64 lost, map_errors, read_errors, clock_errors, nested_errors;
    __u64 switch_errors, stack_errors, wakes, switch_in_events;
    /* Every observed target-TGID entry has exactly one selection outcome.
     * Calls skipped before BPF entry are accounted separately by prog_info. */
    __u64 rejected_stopping, rejected_fd, rejected_file, rejected_inode;
    __u64 rejected_device, rejected_root, rejected_empty, rejected_range;
    __u64 entry_errors;
};
#ifndef __BPF__
_Static_assert(sizeof(struct lie_rw_config) == 56, "read-wait config ABI");
_Static_assert(sizeof(struct lie_rw_event) == 112, "read-wait event ABI");
_Static_assert(sizeof(struct lie_rw_stack_event) == 624, "read-wait stack event ABI");
_Static_assert(sizeof(struct lie_rw_counts) == 176, "read-wait counts ABI");
#endif
#endif
