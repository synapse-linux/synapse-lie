/* SPDX-License-Identifier: MIT */
/* HOST byte/capacity controls only; never a model forward. */
#include "lie/memory_live.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define GIB UINT64_C(1073741824)
static lie_error error;
static const char *file_text;static size_t file_bytes;static unsigned file_open,open_failure,read_failure,close_failure;
FILE *__wrap_fopen(const char *path,const char *mode) { assert(!strcmp(path,"/proc/meminfo") && !strcmp(mode,"r") && !file_open);if(open_failure)return NULL;file_open=1;return (FILE*)(uintptr_t)0x1000; }
size_t __wrap_fread(void *out,size_t item,size_t count,FILE *file) { assert(file==(FILE*)(uintptr_t)0x1000 && file_open && item==1 && count==65537);size_t n=file_bytes<count?file_bytes:count;memcpy(out,file_text,n);return n; }
int __wrap_ferror(FILE *file) { assert(file==(FILE*)(uintptr_t)0x1000 && file_open);return (int)read_failure; }
int __wrap_fclose(FILE *file) { assert(file==(FILE*)(uintptr_t)0x1000 && file_open);file_open=0;return close_failure?EOF:0; }
static lie_memory_live_options defaults(void) { lie_memory_live_options o;assert(lie_memory_live_options_parse(NULL,&o,&error)==LIE_OK);return o; }
static uint64_t number(const char *v) {
    uint64_t n=0;assert(*v);for(;*v;++v) { assert(*v>='0' && *v<='9' && n<=(UINT64_MAX-(unsigned)(*v-'0'))/10u);n=n*10u+(unsigned)(*v-'0'); }return n;
}
static int oracle(int argc,char **argv) {
    assert(argc==9);lie_memory_live_observation v={.device_free_bytes=number(argv[2]),.device_total_bytes=number(argv[3]),
        .reserved_bytes=number(argv[4]),.allocated_bytes=number(argv[5]),.integrated=(uint32_t)number(argv[6])};
    lie_memory_live_options o;lie_memory_live_result r={17,19,23,29,31};
    lie_status s=lie_memory_live_options_parse(argv[7],&o,&error);
    if(s==LIE_OK)s=lie_memory_live_meminfo(argv[8],strlen(argv[8]),&v.host_total_bytes,&v.host_available_bytes,&v.host_known,&error);
    if(s==LIE_OK)s=lie_memory_live_calculate(&o,&v,&r,&error);
    printf("{\"status\":%u,\"available\":%"PRIu64",\"live\":%"PRIu64",\"device_reserve\":%"PRIu64",\"selected_reserve\":%"PRIu64",\"uses_host\":%u}\n",(unsigned)s,r.available_bytes,r.live_bytes,r.device_reserve_bytes,r.selected_reserve_bytes,r.uses_host);
    return 0;
}
int main(int argc,char **argv) {
    if(argc>1)return oracle(argc,argv);
    lie_memory_live_options o=defaults();lie_memory_live_observation v={.device_free_bytes=12*GIB,.device_total_bytes=16*GIB,.reserved_bytes=2*GIB,.allocated_bytes=GIB};
    lie_memory_live_result r;assert(lie_memory_live_calculate(&o,&v,&r,&error)==LIE_OK);
    assert(r.available_bytes==8*GIB && r.live_bytes==9*GIB && r.device_reserve_bytes==4*GIB && !r.uses_host);
    v.device_total_bytes=128*GIB+1;v.device_free_bytes=3*GIB;v.host_known=v.integrated=1;v.host_total_bytes=128*GIB+1;v.host_available_bytes=100*GIB;
    assert(lie_memory_live_calculate(&o,&v,&r,&error)==LIE_OK && r.uses_host && r.live_bytes==r.available_bytes+GIB);
    assert(r.selected_reserve_bytes==v.host_total_bytes/10 && r.device_reserve_bytes==v.device_total_bytes/10+1);
    assert(lie_memory_live_options_parse(" \t+2.5e0\r\n",&o,&error)==LIE_OK && o.has_reserve && o.reserve_gib==2.5);
    assert(lie_memory_live_calculate(&o,&v,&r,&error)==LIE_OK && r.selected_reserve_bytes==5*GIB/2);
    lie_memory_live_result saved=r;
    v.allocated_bytes=v.reserved_bytes+1;assert(lie_memory_live_calculate(&o,&v,&r,&error)==LIE_INVALID && !memcmp(&r,&saved,sizeof(r)));v.allocated_bytes=GIB;
    v.host_total_bytes=GIB;assert(lie_memory_live_calculate(&o,&v,&r,&error)==LIE_INVALID && !memcmp(&r,&saved,sizeof(r)));
    v.host_known=0;assert(lie_memory_live_calculate(&o,&v,&r,&error)==LIE_OK && !r.uses_host && r.available_bytes==GIB/2);
    saved=r;v.device_total_bytes=GIB;assert(lie_memory_live_calculate(&o,&v,&r,&error)==LIE_INVALID && !memcmp(&r,&saved,sizeof(r)));
    o=defaults();v=(lie_memory_live_observation){.device_total_bytes=UINT64_MAX,.device_free_bytes=UINT64_MAX,.reserved_bytes=UINT64_MAX};
    assert(lie_memory_live_calculate(&o,&v,&r,&error)==LIE_RESOURCE_LIMIT && !memcmp(&r,&saved,sizeof(r)));
    const char *invalid[]={"1.999","nan","inf","0x1p2","2,5","2e","2e+","2 0","--2","+","2.5junk","-4","1e9999","2__0","2_e0","2e_0"};
    for(unsigned i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i) {
        lie_memory_live_options keep=o;assert(lie_memory_live_options_parse(invalid[i],&o,&error)==LIE_INVALID && !memcmp(&o,&keep,sizeof(o)));
    }
    char huge[258];memset(huge,'2',257);huge[257]=0;assert(lie_memory_live_options_parse(huge,&o,&error)==LIE_RESOURCE_LIMIT);
    assert(lie_memory_live_options_parse("\t\n  ",&o,&error)==LIE_OK && !o.has_reserve);
    assert(lie_memory_live_options_parse("2_0e-1",&o,&error)==LIE_OK && o.has_reserve && o.reserve_gib==2);
    uint64_t total=17,available=19;uint32_t known=23;
    const char *text="MemTotal: 10 kB\nOther: 42 kB ignored\nMemAvailable: 3 kB\nMemTotal: 12 kB\n";
    assert(lie_memory_live_meminfo(text,strlen(text),&total,&available,&known,&error)==LIE_OK && known && total==12288 && available==3072);
    const char *bad[]={"","MemTotal: 10 kB\n","MemTotal: 10 kB\nMemAvailable: xx kB\n","MemTotal: 10 kB\n\nMemAvailable: 2 kB\n","MemTotal: 10 kB\nOther\nMemAvailable: 2 kB\n"};
    for(unsigned i=0;i<sizeof(bad)/sizeof(bad[0]);++i)assert(lie_memory_live_meminfo(bad[i],strlen(bad[i]),&total,&available,&known,&error)==LIE_OK && !known && !total && !available);
    total=17;available=19;known=23;text="MemTotal: 18446744073709551615 kB\nMemAvailable: 3 kB\n";
    assert(lie_memory_live_meminfo(text,strlen(text),&total,&available,&known,&error)==LIE_RESOURCE_LIMIT && total==17 && available==19 && known==23);
    assert(lie_memory_live_meminfo(NULL,1,&total,&available,&known,&error)==LIE_INVALID && total==17 && available==19 && known==23);
    file_text="MemTotal: 1_024 kB\n::: 0\nMemAvailable: 5_12 kB\n";file_bytes=strlen(file_text);
    assert(lie_memory_live_read_host(&total,&available,&known,&error)==LIE_OK && known && total==1048576 && available==524288 && !file_open);
    for(unsigned failure=0;failure<3;++failure) {
        open_failure=failure==0;read_failure=failure==1;close_failure=failure==2;
        assert(lie_memory_live_read_host(&total,&available,&known,&error)==LIE_OK && !known && !total && !available && !file_open);
    }
    open_failure=read_failure=close_failure=0;
    char *large=malloc(65537);assert(large);memset(large,'x',65537);file_text=large;file_bytes=65537;
    assert(lie_memory_live_read_host(&total,&available,&known,&error)==LIE_OK && !known && !file_open);free(large);
    file_text=text;file_bytes=strlen(text);total=17;available=19;known=23;
    assert(lie_memory_live_read_host(&total,&available,&known,&error)==LIE_RESOURCE_LIMIT && total==17 && available==19 && known==23 && !file_open);
    puts("Live memory default/override reserves, host/discrete selection, rounding, retained blocks, malformed/bounded meminfo and unchanged refusal outputs PASS (HOST ONLY)");return 0;
}
