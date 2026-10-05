/* SPDX-License-Identifier: MIT */
#include "lie/cache_extent.h"
#include <stdio.h>
lie_status lie_cache_extent_plan(uint32_t logical,uint32_t reserve,uint32_t minimum,
    uint32_t block_rows,lie_cache_extent *out,lie_error *e) {
    uint64_t physical=(uint64_t)logical+reserve;
    if(!logical || !block_rows || !out || physical>UINT32_MAX) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid cache extent or position overflow");
        return LIE_INVALID;
    }
    if(physical<minimum)physical=minimum;
    *out=(lie_cache_extent){(uint32_t)physical,(uint32_t)((physical+block_rows-1)/block_rows)};
    return LIE_OK;
}
