/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_UP_SUBWAVE_MAP_H
#define LIE_QUALIFICATION_HC_UP_SUBWAVE_MAP_H
#include <stdbool.h>
#include <stdint.h>

/* Private C1 HC-up scheduling hypothesis. No production selection is added.
 * Each 16-lane group owns one output and two original logical lane chains.
 * Combining those chains is the original first XOR16 addition; XOR8..1
 * then remains inside the group. Original F16 weights and F32 math stay put.
 */
enum {
    LIE_HCU_HIDDEN = 2560,
    LIE_HCU_RANK = 320,
    LIE_HCU_STREAMS = 4,
    LIE_HCU_THREADS = 256,
    LIE_HCU_BLOCKS = 160
};
#if defined(__HIPCC__)
#define LIE_HCU_MAP_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_HCU_MAP_INLINE static inline
#endif

typedef struct lie_hcu_subwave_map {
    uint32_t hidden;
    uint32_t low_lane;
    uint32_t high_lane;
    bool store_owner;
} lie_hcu_subwave_map;

LIE_HCU_MAP_INLINE bool lie_hcu_subwave_map_make(
    uint32_t block, uint32_t thread, lie_hcu_subwave_map *out) {
    if (block >= LIE_HCU_BLOCKS || thread >= LIE_HCU_THREADS || !out)
        return false;
    const uint32_t lane = thread & 31U;
    const lie_hcu_subwave_map value = {
        block * 16U + (thread >> 5U) * 2U + (lane >> 4U),
        lane & 15U, (lane & 15U) + 16U, (lane & 15U) == 0U
    };
    *out = value;
    return true;
}

LIE_HCU_MAP_INLINE bool lie_hcu_subwave_element(
    const lie_hcu_subwave_map *map, uint32_t chain, uint32_t step,
    uint32_t component, uint32_t *index) {
    if (!map || !index || chain > 1U || component > 3U ||
        map->hidden >= LIE_HCU_HIDDEN || map->low_lane >= 16U ||
        map->high_lane != map->low_lane + 16U ||
        step >= (chain ? 2U : 3U))
        return false;
    const uint32_t lane = chain ? map->high_lane : map->low_lane;
    *index = step * 128U + lane * 4U + component;
    return true;
}
#undef LIE_HCU_MAP_INLINE
#endif
