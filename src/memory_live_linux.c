/* SPDX-License-Identifier: MIT */
#include "lie/memory_live.h"
#include <stdio.h>
lie_status lie_memory_live_read_host(uint64_t *total,uint64_t *available,uint32_t *known,lie_error *e) {
    if(!total || !available || !known || total==available)return LIE_INVALID;
    FILE *file=fopen("/proc/meminfo","r");
    if(!file) { *total=*available=0;*known=0;return LIE_OK; }
    char text[65537];size_t bytes=fread(text,1,sizeof(text),file);int failed=ferror(file);int closed=fclose(file);
    if(failed || closed || bytes==sizeof(text)) { *total=*available=0;*known=0;return LIE_OK; }
    return lie_memory_live_meminfo(text,bytes,total,available,known,e);
}
