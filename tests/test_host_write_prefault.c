/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE 1
#include "host_write_prefault.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum { REAL=0,QUERY_FAILURE,NO_MEMORY,UNSUPPORTED,PARTIAL,HARD_ERROR,PAGE_FAILURE };
static unsigned mode,queries,advices;
extern int __real_mincore(void *,size_t,unsigned char *);
extern int __real_madvise(void *,size_t,int);
extern long __real_sysconf(int);
long __wrap_sysconf(int name) {
    if(mode==PAGE_FAILURE&&name==_SC_PAGESIZE){errno=EINVAL;return -1;}
    return __real_sysconf(name);
}
int __wrap_mincore(void *p,size_t bytes,unsigned char *v) {
    ++queries;
    if(mode==QUERY_FAILURE){errno=ENOMEM;return -1;}
    return __real_mincore(p,bytes,v);
}
int __wrap_madvise(void *p,size_t bytes,int advice) {
    ++advices;assert(advice==MADV_POPULATE_WRITE);
    if(mode==PARTIAL) {
        long page=__real_sysconf(_SC_PAGESIZE);assert(page>0&&bytes>(size_t)page);
        assert(!__real_madvise(p,(size_t)page,advice));
    }
    if(mode==NO_MEMORY||mode==PARTIAL||mode==UNSUPPORTED||mode==HARD_ERROR) {
        errno=mode==UNSUPPORTED?EINVAL:mode==HARD_ERROR?EFAULT:ENOMEM;return -1;
    }
    return __real_madvise(p,bytes,advice);
}
int main(void) {
    long n=__real_sysconf(_SC_PAGESIZE);assert(n>0);size_t page=(size_t)n;
    unsigned scenarios=0;
    for(unsigned m=REAL;m<=PAGE_FAILURE;++m) {
        mode=REAL;queries=advices=0;
        unsigned char *region=mmap(NULL,5u*page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        assert(region!=MAP_FAILED&&!mprotect(region+page,3u*page,PROT_READ|PROT_WRITE));
        void *payload=region+page+1u;size_t bytes=2u*page+17u;
        lie_error e={0};lie_host_prefault_result info={0};mode=m;
        lie_status status=lie_host_write_prefault_if_cold(payload,bytes,payload,bytes,&info,&e);
        if(m==REAL) {
            assert(status==LIE_OK&&info.reason==LIE_PREFAULT_PREPARED&&info.advised_bytes==3u*page);
            assert(queries==1&&advices==1);
            for(size_t i=0;i<bytes;++i)assert(((unsigned char *)payload)[i]==0);
            for(size_t i=0;i<bytes;++i)((unsigned char *)payload)[i]=(unsigned char)(i*7u+3u);
            assert(lie_host_write_prefault_if_cold(payload,bytes,payload,bytes,&info,&e)==LIE_OK);
            assert(info.reason==LIE_PREFAULT_RESIDENT_HINT&&!info.advised_bytes&&queries==2&&advices==1);
            for(size_t i=0;i<bytes;++i)assert(((unsigned char *)payload)[i]==(unsigned char)(i*7u+3u));
            unsigned char guard[2];
            assert(!__real_mincore(region,page,&guard[0])&&!__real_mincore(region+4u*page,page,&guard[1]));
            assert(!(guard[0]&1u)&&!(guard[1]&1u));
        } else if(m==QUERY_FAILURE||m==PAGE_FAILURE) {
            assert(status==LIE_OK&&info.reason==LIE_PREFAULT_QUERY_UNAVAILABLE&&!advices);
            assert(queries==(m==QUERY_FAILURE?1u:0u));
        } else if(m==UNSUPPORTED) {
            assert(status==LIE_OK&&info.reason==LIE_PREFAULT_ADVICE_UNAVAILABLE&&advices==1);
        } else {
            assert(status==(m==HARD_ERROR?LIE_BACKEND_FAILED:LIE_RESOURCE_LIMIT));
            assert(info.reason==LIE_PREFAULT_REFUSED&&queries==1&&advices==1);
            if(m==PARTIAL) {
                unsigned char resident[3]={0};assert(!__real_mincore(region+page,3u*page,resident));
                assert((resident[0]&1u)&&!(resident[1]&1u)&&!(resident[2]&1u));
            }
        }
        assert(!munmap(region,5u*page));++scenarios;
    }
    /* A resident middle page is a hint, not proof that the entire range is
     * warm. It must keep the existing provider without whole-range work. */
    mode=REAL;queries=advices=0;
    unsigned char *p=mmap(NULL,3u*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    assert(p!=MAP_FAILED);p[page]=0x5a;
    lie_error e={0};lie_host_prefault_result info={0};
    assert(lie_host_write_prefault_if_cold(p,3u*page,p,3u*page,&info,&e)==LIE_OK);
    assert(info.reason==LIE_PREFAULT_RESIDENT_HINT&&queries==1&&!advices&&p[page]==0x5a);
    assert(!munmap(p,3u*page));++scenarios;
    queries=advices=0;
    unsigned char memory[16];
    assert(lie_host_write_prefault_if_cold(NULL,16,memory,1,&info,&e)==LIE_INVALID);
    assert(lie_host_write_prefault_if_cold(memory,0,memory,1,&info,&e)==LIE_INVALID);
    assert(lie_host_write_prefault_if_cold(memory,16,NULL,1,&info,&e)==LIE_INVALID);
    assert(lie_host_write_prefault_if_cold(memory,16,memory,0,&info,&e)==LIE_INVALID);
    assert(lie_host_write_prefault_if_cold(memory,16,memory+16,1,&info,&e)==LIE_INVALID);
    assert(lie_host_write_prefault_if_cold(memory,16,memory,17,&info,&e)==LIE_INVALID);
    assert(lie_host_write_prefault_if_cold((void *)(UINTPTR_MAX-1u),8,memory,1,&info,&e)==LIE_INVALID);
    assert(!queries&&!advices);++scenarios;
    printf("Writable prefault memory, fallback and error scenarios: %u PASS (HOST ONLY)\n",scenarios);
    return 0;
}
