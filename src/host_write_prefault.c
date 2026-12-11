/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE 1
#include "host_write_prefault.h"
#include <errno.h>
#include <stdio.h>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

lie_status lie_host_write_prefault_if_cold(void *payload,size_t bytes,
    const void *copy_span,size_t copy_bytes,lie_host_prefault_result *out,lie_error *e) {
    lie_host_prefault_result r={.reason=LIE_PREFAULT_REFUSED};
    uintptr_t start=(uintptr_t)payload,probe=(uintptr_t)copy_span;
    if(out)*out=r;
    if(!payload||!bytes||bytes>UINTPTR_MAX-start||!copy_span||!copy_bytes||
       probe<start||probe-start>=bytes||copy_bytes>bytes-(probe-start)) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid writable checkpoint prefault span");
        return LIE_INVALID;
    }
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    long system_page=sysconf(_SC_PAGESIZE);
    if(system_page<=0||(uint64_t)system_page>UINT32_MAX) {
        r.reason=LIE_PREFAULT_QUERY_UNAVAILABLE;r.system_error=ENOSYS;
        if(out)*out=r;
        return LIE_OK;
    }
    size_t page=(size_t)system_page,offset=start%page;
    if(bytes>SIZE_MAX-offset-(page-1u))return LIE_INVALID;
    size_t covered=((bytes+offset+page-1u)/page)*page;
    if(covered>UINTPTR_MAX-(start-offset))return LIE_INVALID;
    r.page_bytes=(uint32_t)page;
    probe+=copy_bytes/2u;
    unsigned char resident=0;
    if(mincore((void *)(probe-probe%page),page,&resident)) {
        r.reason=LIE_PREFAULT_QUERY_UNAVAILABLE;r.system_error=errno;
        if(out)*out=r;
        return LIE_OK;
    }
    if(resident&1u) {
        r.reason=LIE_PREFAULT_RESIDENT_HINT;
        if(out)*out=r;
        return LIE_OK;
    }
    /* The range is the existing payload, never a new allocation or a cache
     * size policy. The advice cost belongs to the completed read operation. */
    if(madvise((void *)(start-offset),covered,MADV_POPULATE_WRITE)) {
        r.system_error=errno;
        int unavailable=r.system_error==EINVAL||r.system_error==ENOSYS;
        r.reason=unavailable?LIE_PREFAULT_ADVICE_UNAVAILABLE:LIE_PREFAULT_REFUSED;
        if(out)*out=r;
        if(unavailable)return LIE_OK;
        if(e)snprintf(e->message,sizeof(e->message),"Checkpoint writable prefault failed (errno %d)",r.system_error);
        return r.system_error==ENOMEM||r.system_error==EAGAIN?LIE_RESOURCE_LIMIT:LIE_BACKEND_FAILED;
    }
    r.reason=LIE_PREFAULT_PREPARED;r.advised_bytes=covered;
#else
    (void)e;r.reason=LIE_PREFAULT_ADVICE_UNAVAILABLE;r.system_error=ENOSYS;
#endif
    if(out)*out=r;
    return LIE_OK;
}
