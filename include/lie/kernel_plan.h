/* SPDX-License-Identifier: MIT */
#ifndef LIE_KERNEL_PLAN_H
#define LIE_KERNEL_PLAN_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_KERNEL_PLAN_ABI 2u
#define LIE_KERNEL_PLAN_MAX_ENTRIES 128u
#define LIE_KERNEL_PLAN_NAME_BYTES 40u
/* Admitted selection plus owner-thread host launcher observations. A returned
 * launcher call is not proof of GPU execution; a device trace is still needed
 * for that claim. Numeric role/variant/reason/path IDs are provider-scoped. */
typedef struct {
    uint32_t role, phase, storage_type, k, m, experts;
    uint32_t selected_variant, fallback_reason;
    bool requested; /* Specialized route requested by the bound profile. */
    bool compiled; /* Selected implementation is present in this binary. */
    uint64_t dispatch_count; /* Successful owner-thread launcher returns. */
    uint64_t observed_route_mask; /* Provider-scoped host launcher path IDs. */
    char name[LIE_KERNEL_PLAN_NAME_BYTES];
} lie_kernel_plan_entry;
typedef struct {
    uint32_t abi_version, struct_bytes;
    bool supported;
    uint32_t count;
    uint64_t fingerprint; /* Stable selection fingerprint, not a model hash. */
    char provider[16];
    lie_kernel_plan_entry entries[LIE_KERNEL_PLAN_MAX_ENTRIES];
} lie_kernel_plan_info;
static inline void lie_kernel_plan_info_init(lie_kernel_plan_info *info) {
    if(!info)return;
    memset(info,0,sizeof(*info));
    info->abi_version=LIE_KERNEL_PLAN_ABI;
    info->struct_bytes=sizeof(*info);
}
#ifdef __cplusplus
}
#endif
#endif
