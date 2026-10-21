/* SPDX-License-Identifier: MIT */
/* Optional RAM retention admission. No model calls, allocations or host tuning.
 * Linux cgroup v2 at the standard mount is supported; an unreadable/ambiguous
 * domain declines automatic retention rather than guessing an unlimited one. */
#include "prefix_cache.h"
#include "lie/memory_live.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>

static int read_text(const char *path,char *out,size_t size) {
    FILE *f=fopen(path,"r");
    if(!f)return errno==ENOENT?0:-1;
    size_t n=fread(out,1,size,f);int bad=ferror(f),closed=fclose(f);
    if(bad||closed||n==size||memchr(out,0,n))return -1;
    out[n]=0;return 1;
}
static bool counter(const char *s,uint64_t *out) {
    uint64_t n=0;size_t i=0;
    for(;s[i]>='0'&&s[i]<='9';++i){
        unsigned d=(unsigned)(s[i]-'0');
        if(n>(UINT64_MAX-d)/10)return false;
        n=n*10+d;
    }
    if(!i||!(!s[i]||(s[i]=='\n'&&!s[i+1])))return false;
    *out=n;return true;
}
static bool group_path(char *out,size_t capacity) {
    char text[16385];
    if(read_text("/proc/self/cgroup",text,sizeof(text)-1)!=1)return false;
    char *found=NULL;
    for(char *line=text;*line;){
        char *end=strchr(line,'\n');if(end)*end=0;
        if(!strncmp(line,"0::",3)){if(found)return false;found=line+3;}
        if(!end)break;
        line=end+1;
    }
    if(!found||*found!='/'||strlen(found)>=capacity)return false;
    if(found[1])for(char *at=found+1;*at;){
        char *end=strchr(at,'/');size_t n=end?(size_t)(end-at):strlen(at);
        if(!n||(n==1&&at[0]=='.')||(n==2&&!memcmp(at,"..",2)))return false;
        if(!end)break;
        at=end+1;if(!*at)return false;
    }
    strcpy(out,found);return true;
}
bool lie_cache_ram_host_room(uint64_t retained,uint64_t *out) {
    if(!out)return false;
    uint64_t total=0,available=0,room=0;uint32_t known=0;
    lie_error error={0};
    lie_memory_live_options options={LIE_MEMORY_LIVE_ABI,sizeof(options),0,0};
    if(lie_memory_live_read_host(&total,&available,&known,&error)!=LIE_OK||!known||
       !total||available>total)return false;
    uint64_t reclaimable=available>UINT64_MAX-retained?UINT64_MAX:available+retained;
    if(reclaimable>total)reclaimable=total;
    if(lie_memory_live_host_staging(&options,total,reclaimable,&room,&error)!=LIE_OK)return false;
    char group[4096],path[4160],value[64];
    if(!group_path(group,sizeof(group))||
       read_text("/sys/fs/cgroup/cgroup.controllers",value,sizeof(value)-1)!=1)return false;
    for(;;){
        int n=snprintf(path,sizeof(path),"/sys/fs/cgroup%s%smemory.max",
            !strcmp(group,"/")?"":group,"/");
        if(n<0||(size_t)n>=sizeof(path))return false;
        int status=read_text(path,value,sizeof(value)-1);
        if(status<0)return false;
        if(status&&!(!strcmp(value,"max\n")||!strcmp(value,"max"))){
            uint64_t limit=0,current=0;
            if(!counter(value,&limit))return false;
            n=snprintf(path,sizeof(path),"/sys/fs/cgroup%s/memory.current",
                       !strcmp(group,"/")?"":group);
            if(n<0||(size_t)n>=sizeof(path)||read_text(path,value,sizeof(value)-1)!=1||
               !counter(value,&current))return false;
            /* Subtract non-cache consumption BEFORE the reserve: crediting
             * retained bytes to max(limit-current,0) hides an existing deficit. */
            uint64_t other=current>retained?current-retained:0;
            uint64_t freeable=limit>other?limit-other:0;
            uint64_t reserve=limit/10;
            if(reserve>UINT64_C(2147483648))reserve=UINT64_C(2147483648);
            uint64_t cap=freeable>reserve?freeable-reserve:0;
            if(cap<room)room=cap;
        }
        if(!strcmp(group,"/"))break;
        char *slash=strrchr(group,'/');if(slash==group)group[1]=0;else *slash=0;
    }
    *out=room;return true;
}
