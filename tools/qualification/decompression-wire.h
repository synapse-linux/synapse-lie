/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_DECOMPRESSION_WIRE_H
#define LIE_QUALIFICATION_DECOMPRESSION_WIRE_H
#include <linux/types.h>

/* Private, little-endian qualification ABI, not a product/backend contract. */
#define LIE_DECOMP_VERSION 2u
#define LIE_DECOMP_ACTIVE_MAX 4096u
#define LIE_DECOMP_RING_BYTES (4u * 1024u * 1024u)
struct lie_decomp_config {
    __u64 inode, begin, end, cookie;
    __u32 device, accept_new;
    __u64 root_id;
};
struct lie_decomp_event {
    __u32 version, size;
    __u64 start_ns, end_ns, cpu_ns, offset, bytes, inode, cookie;
    __u32 device, tid, tgid;
    __s32 result;
    __u32 compression, reserved;
    __u64 root_id;
};
struct lie_decomp_counts {
    __u64 entries, selected, completed, lost, map_errors, read_errors;
    __u64 clock_errors, nested_errors, unmatched_returns, switch_errors;
};
#ifndef __BPF__
_Static_assert(sizeof(struct lie_decomp_config) == 48, "config ABI");
_Static_assert(sizeof(struct lie_decomp_event) == 96, "event ABI");
_Static_assert(sizeof(struct lie_decomp_counts) == 80, "count ABI");
#endif
#endif
