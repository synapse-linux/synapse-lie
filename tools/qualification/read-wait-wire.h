/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_READ_WAIT_WIRE_H
#define LIE_QUALIFICATION_READ_WAIT_WIRE_H
#include <linux/types.h>

/* Private little-endian observation ABI. No file contents are recorded. */
#define LIE_RW_VERSION 1u
#define LIE_RW_READ 1u
#define LIE_RW_OFF_CPU 2u
#define LIE_RW_ACTIVE_MAX 1024u
#define LIE_RW_STACK_MAX 4096u
#define LIE_RW_STACK_DEPTH 64u
#define LIE_RW_RING_BYTES (8u * 1024u * 1024u)
struct lie_rw_config {
    __u64 inode, begin, end, cookie, root_id;
    __u32 device, tgid, accept_new, reserved;
};
struct lie_rw_event {
    __u32 version, size, kind, tid;
    __u64 cookie, read_start_ns, start_ns, end_ns, offset, bytes;
    /* READ: scheduled CPU and cumulative off-CPU; OFF_CPU: wakeup and raw
     * sched_switch prev_state. A missing wakeup is unclassified, not zero wait. */
    __u64 value0, value1;
    __s64 result;
    __s32 stack_id;
    __u32 tgid;
};
struct lie_rw_counts {
    __u64 entries, selected, completed, off_cpu_events;
    __u64 lost, map_errors, read_errors, clock_errors, nested_errors;
    __u64 switch_errors, stack_errors, wakes;
};
#ifndef __BPF__
_Static_assert(sizeof(struct lie_rw_config) == 56, "read-wait config ABI");
_Static_assert(sizeof(struct lie_rw_event) == 96, "read-wait event ABI");
_Static_assert(sizeof(struct lie_rw_counts) == 96, "read-wait counts ABI");
#endif
#endif
