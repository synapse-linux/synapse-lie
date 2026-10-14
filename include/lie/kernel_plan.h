/* SPDX-License-Identifier: MIT */
#ifndef LIE_KERNEL_PLAN_H
#define LIE_KERNEL_PLAN_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_KERNEL_PLAN_ABI 1u
#define LIE_KERNEL_PLAN_MAX_ENTRIES 128u
#define LIE_KERNEL_PLAN_NAME_BYTES 40u
/* An admitted, static selection. This is not an observed GPU launch. Numeric
 * role/variant/reason IDs are scoped to the named provider. */
typedef struct {
    uint32_t role, phase, storage_type, k, m, experts;
    uint32_t selected_variant, fallback_reason;
    bool requested; /* Specialized route requested by the bound profile. */
    bool compiled; /* Selected implementation is present in this binary. */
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
