/* SPDX-License-Identifier: MIT */
/* Pure host resource/parser fixtures. No model or GPU. */
#define _GNU_SOURCE
#include "prefix_cache.h"
#include "lie/memory_live.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define GIB UINT64_C(1073741824)
static const char *group="0::/a/b\n",*leaf="max\n",*parent="max\n";
static const char *used="0\n";
static bool host_known=true,denied=false;
static uint64_t available=10*GIB;
lie_status __wrap_lie_memory_live_read_host(uint64_t *t,uint64_t *a,uint32_t *k,lie_error *e){
    (void)e;*t=16*GIB;*a=available;*k=host_known;return LIE_OK;
}
FILE *__wrap_fopen(const char *path,const char *mode){
    assert(!strcmp(mode,"r"));const char *s=NULL;
    if(!strcmp(path,"/proc/self/cgroup"))s=group;
    else if(!strcmp(path,"/sys/fs/cgroup/cgroup.controllers"))s="memory cpu\n";
    else if(!strcmp(path,"/sys/fs/cgroup/a/b/memory.max"))s=leaf;
    else if(!strcmp(path,"/sys/fs/cgroup/a/memory.max"))s=parent;
    else if(strstr(path,"/memory.current"))s=used;
    if(denied&&strstr(path,"memory.max")){errno=EACCES;return NULL;}
    if(!s){errno=ENOENT;return NULL;}
    FILE *f=tmpfile();assert(f);assert(fwrite(s,1,strlen(s),f)==strlen(s));rewind(f);return f;
}
int main(void){
    uint64_t n=17;
    assert(lie_cache_ram_parse_mb("auto",&n)&&n==LIE_CACHE_RAM_AUTO);
    assert(lie_cache_ram_parse_mb("+0",&n)&&!n);
    assert(lie_cache_ram_parse_mb("1048576",&n)&&n==UINT64_C(1099511627776));
    const char *bad[]={"","+","-0","AUTO","1.0","1MiB"," 1","1048577","999999999999999999999999999999999999"};
    for(unsigned i=0;i<sizeof(bad)/sizeof(bad[0]);++i){n=17;assert(!lie_cache_ram_parse_mb(bad[i],&n)&&n==17);}
    lie_cache_ram_budget b=lie_cache_ram_resolve(100,2,1000,true);
    assert(b.desired_bytes==600&&b.budget_bytes==600&&b.status==LIE_CACHE_RAM_SIZED);
    b=lie_cache_ram_resolve(100,2,500,true);assert(b.budget_bytes==500&&b.status==LIE_CACHE_RAM_PRESSURE);
    b=lie_cache_ram_resolve(100,2,1000,false);assert(!b.budget_bytes&&b.status==LIE_CACHE_RAM_UNKNOWN);
    b=lie_cache_ram_resolve(UINT64_MAX,8,UINT64_MAX,true);assert(!b.budget_bytes&&b.status==LIE_CACHE_RAM_OVERFLOW);
    b=lie_cache_ram_resolve(0,1,1000,true);assert(!b.budget_bytes&&b.status==LIE_CACHE_RAM_WAITING);
    assert(lie_cache_ram_host_room(0,&n)&&n==8*GIB);
    assert(lie_cache_ram_host_room(GIB,&n)&&n==9*GIB);
    available=GIB;assert(lie_cache_ram_host_room(2*GIB,&n)&&n==GIB);available=10*GIB;
    leaf="4294967296\n";used="2147483648\n";
    assert(lie_cache_ram_host_room(0,&n)&&n==2*GIB-4*GIB/10);
    parent="3221225472\n";assert(lie_cache_ram_host_room(0,&n)&&n==GIB-3*GIB/10);
    /* Existing excess usage must reduce retained allocation, not grant credit. */
    used="5368709120\n";assert(lie_cache_ram_host_room(GIB,&n)&&!n);
    parent="max";leaf=NULL;assert(lie_cache_ram_host_room(0,&n)&&n==8*GIB);
    denied=true;n=17;assert(!lie_cache_ram_host_room(0,&n)&&n==17);denied=false;
    leaf="not-a-counter\n";assert(!lie_cache_ram_host_room(0,&n));
    leaf="18446744073709551616\n";assert(!lie_cache_ram_host_room(0,&n));
    leaf="1\n";used="invalid\n";assert(!lie_cache_ram_host_room(0,&n));
    leaf="max\n";host_known=false;assert(!lie_cache_ram_host_room(0,&n));host_known=true;
    const char *paths[]={"0::/a/../b\n","0::/a//b\n","0::relative\n","1:memory:/a\n","0::/a\n0::/b\n"};
    for(unsigned i=0;i<sizeof(paths)/sizeof(paths[0]);++i){group=paths[i];assert(!lie_cache_ram_host_room(0,&n));}
    group="0::/\n";assert(lie_cache_ram_host_room(0,&n)&&n==8*GIB);
    puts("Automatic RAM cache sizing, parser, pressure and cgroup ancestry PASS (HOST ONLY)");
}
