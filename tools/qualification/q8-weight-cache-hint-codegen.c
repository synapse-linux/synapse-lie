/* SPDX-License-Identifier: MIT */
/* Freestanding gfx1151 load sentinels, compiled but never executed. These
 * are not the HIP numerical kernel, its resources, or performance evidence. */
#include "q8-weight-cache-hint-loads.h"
typedef const unsigned char __attribute__((address_space(1))) lie_hint_global_byte;
typedef uint32_t __attribute__((address_space(1))) lie_hint_global_u32;

__attribute__((amdgpu_kernel,amdgpu_flat_work_group_size(64,64)))
void lie_q8_hint_code_probe(lie_hint_global_byte *weights, lie_hint_global_u32 *out) {
    const unsigned lane=__builtin_amdgcn_workitem_id_x();
    const void *address=(const void *)(weights+34u*lane+2u);
    out[lane]=lie_q8_hint_word_bits(address,0);
}

__attribute__((amdgpu_kernel,amdgpu_flat_work_group_size(64,64)))
void lie_q8_hint_scale_probe(lie_hint_global_byte *weights, lie_hint_global_u32 *out) {
    const unsigned lane=__builtin_amdgcn_workitem_id_x();
    out[lane]=lie_q8_hint_scale_bits((const void *)(weights+34u*lane));
}

__attribute__((amdgpu_kernel,amdgpu_flat_work_group_size(64,64)))
void lie_q8_hint_input_probe(lie_hint_global_u32 const *input, lie_hint_global_u32 *out) {
    const unsigned lane=__builtin_amdgcn_workitem_id_x();
    out[lane]=input[lane]; /* The activation input retains its native load. */
}
