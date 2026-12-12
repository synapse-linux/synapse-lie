// SPDX-License-Identifier: MIT
#pragma once
/* Each original8-byte grid contains four naturally aligned magnitude pairs.
 * Load the selected pair from the same immutable table. The byte address is
 * legal for any object representation; explicit PTX avoids a C++ U16 alias
 * over the U64 array and prevents rematerializing an unused64-bit value.
 * Production callers guarantee code<256 and byte in{0,2,4,6}. */
__device__ __forceinline__ uint32_t load_iq2_grid_pair(uint32_t code,uint32_t byte) {
    const uint8_t *p=reinterpret_cast<const uint8_t *>(lie_qwen4exp_iq2xxs_grid)+
        (size_t)code*8u+byte;
    uint16_t value;
    asm volatile("ld.global.nc.u16 %0,[%1];" : "=h"(value) : "l"(p) : "memory");
    return value;
}
