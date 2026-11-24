/* SPDX-License-Identifier: MIT */
/* Bounded C17 ownership/wire format. No HIP calls or model forward. */
#define _POSIX_C_SOURCE 200809L
#include "attention-mask-observer.h"
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static pthread_mutex_t mutex=PTHREAD_MUTEX_INITIALIZER;
static struct {
    bool live,inflight;
    unsigned error,phase;
    pthread_t owner;
    int directory;
    FILE *file;
    lie_attn_mask_config config;
    lie_attn_mask_ticket ticket;
    uint32_t *storage,depth_counts[4],written;
    uint64_t generation,bytes,budget;
    uintptr_t original_function,counter_function,device_output;
} state={.directory=-1};

static void fail(unsigned error) { if(!state.error)state.error=error; }
static bool write_bytes(const void *p,size_t n) {
    if(!state.file||state.bytes>state.budget||n>state.budget-state.bytes||
       fwrite(p,1,n,state.file)!=n){fail(LIE_ATTN_MASK_IO);return false;}
    state.bytes+=n;return true;
}
static bool u32(uint32_t x) {
    unsigned char b[4];for(unsigned i=0;i<4;++i)b[i]=(unsigned char)(x>>(8*i));
    return write_bytes(b,sizeof(b));
}
static bool u64(uint64_t x) {
    unsigned char b[8];for(unsigned i=0;i<8;++i)b[i]=(unsigned char)(x>>(8*i));
    return write_bytes(b,sizeof(b));
}
static bool equal_view(lie_attn_mask_view a,lie_attn_mask_view b) {
    return a.q==b.q&&a.gate==b.gate&&a.k==b.k&&a.v==b.v&&a.mask==b.mask&&
        a.out==b.out&&a.stream==b.stream&&a.rows==b.rows&&a.start==b.start&&
        a.mask_words==b.mask_words&&a.heads==b.heads&&a.kv_heads==b.kv_heads&&
        a.dim==b.dim&&a.ratio==b.ratio&&a.last_only==b.last_only;
}
static bool owns(uint64_t token) {
    if(!state.live||!state.inflight||token!=state.ticket.sequence){fail(LIE_ATTN_MASK_TOKEN);return false;}
    if(!pthread_equal(state.owner,pthread_self())){fail(LIE_ATTN_MASK_OWNER);return false;}
    return true;
}
static bool geometry(const unsigned g[3],const unsigned b[3],unsigned y,unsigned threads) {
    return g&&b&&g[0]==state.ticket.groups&&g[1]==y&&g[2]==1&&
        b[0]==threads&&b[1]==1&&b[2]==1;
}
lie_attn_mask_config lie_attn_mask_production_config(void) {
    return (lie_attn_mask_config){2048,2050,12,4,{8192,32768,131072,262144}};
}
bool lie_attn_mask_start(const char *directory,lie_attn_mask_config c) {
    pthread_mutex_lock(&mutex);
    if(state.live){fail(LIE_ATTN_MASK_SCOPE);pthread_mutex_unlock(&mutex);return false;}
    unsigned error=0;uint32_t one=1;
    if(!directory||!directory[0]||sizeof(uintptr_t)!=8||*(unsigned char*)&one!=1||
       !c.rows||c.rows>2048||!c.mask_words||c.mask_words>2050||!c.layers||c.layers>48||
       !c.depth_count||c.depth_count>4)error=LIE_ATTN_MASK_SCOPE;
    for(unsigned i=0;i<4&&!error;++i) {
        if(i<c.depth_count) {
            if(c.depths[i]<c.rows||c.depths[i]>262144||(i&&c.depths[i]<=c.depths[i-1])||
               (c.depths[i]+127)/128>c.mask_words)error=LIE_ATTN_MASK_SCOPE;
        } else if(c.depths[i])error=LIE_ATTN_MASK_SCOPE;
    }
    if(error){state.error=error;pthread_mutex_unlock(&mutex);return false;}
    size_t mask_bytes=(size_t)c.rows*c.mask_words*4;
    size_t count_entries=(size_t)((c.rows+3)/4)*7+2;
    size_t host_bytes=mask_bytes*2+count_entries*4;
    int fd=open(directory,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
    int output=fd<0?-1:openat(fd,"masks.bin",O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    FILE *file=output<0?NULL:fdopen(output,"wb");
    uint32_t *storage=file?calloc(1,host_bytes):NULL;
    if(!file||!storage) {
        if(file)fclose(file);else if(output>=0)close(output);
        if(fd>=0)close(fd);
        free(storage);state.error=LIE_ATTN_MASK_IO;pthread_mutex_unlock(&mutex);return false;
    }
    const uint64_t previous_generation=state.generation;
    memset(&state,0,sizeof(state));state.generation=previous_generation;
    state.directory=fd;state.file=file;state.storage=storage;
    state.config=c;state.live=true;
    state.budget=48+(uint64_t)c.layers*c.depth_count*(4+64+80+host_bytes)+16;
    state.ticket.mask_bytes=mask_bytes;state.ticket.count_entries=count_entries;
    state.ticket.before=storage;state.ticket.after=storage+mask_bytes/4;
    state.ticket.counts=storage+mask_bytes/2;
    write_bytes("LIEAMO1\0",8);u32(1);u32(c.rows);u32(c.mask_words);u32(c.layers);u32(c.depth_count);
    for(unsigned i=0;i<4;++i)u32(c.depths[i]);
    u32(c.layers*c.depth_count);
    bool ok=!state.error;pthread_mutex_unlock(&mutex);
    if(!ok)(void)lie_attn_mask_finish(1);
    return ok;
}
bool lie_attn_mask_enabled(void) {
    pthread_mutex_lock(&mutex);bool yes=state.live;pthread_mutex_unlock(&mutex);return yes;
}
bool lie_attn_mask_begin(lie_attn_mask_view v,lie_attn_mask_ticket *out) {
    pthread_mutex_lock(&mutex);
    if(!state.live||state.error){pthread_mutex_unlock(&mutex);return false;}
    unsigned depth=0;uint64_t end=(uint64_t)v.start+v.rows;
    while(depth<state.config.depth_count&&end!=state.config.depths[depth])++depth;
    if(v.rows!=state.config.rows||depth==state.config.depth_count){pthread_mutex_unlock(&mutex);return false;}
    if(state.inflight){fail(LIE_ATTN_MASK_OWNER);pthread_mutex_unlock(&mutex);return false;}
    if(!out||!v.mask||v.mask_words!=state.config.mask_words||v.heads!=24||v.kv_heads!=2||v.dim!=256||
       v.ratio!=4||v.last_only||!v.q||!v.gate||!v.k||!v.v||!v.out||
       v.q%4||v.gate%4||v.out%4||v.mask%4||v.k%2||v.v%2||
       v.mask>UINTPTR_MAX-state.ticket.mask_bytes||state.generation==UINT64_MAX||
       state.depth_counts[depth]>=state.config.layers) {
        fail(LIE_ATTN_MASK_SCOPE);pthread_mutex_unlock(&mutex);return false;
    }
    for(unsigned i=0;i<depth;++i)if(state.depth_counts[i]!=state.config.layers)fail(LIE_ATTN_MASK_INCOMPLETE);
    if(state.error){pthread_mutex_unlock(&mutex);return false;}
    state.ticket.sequence=++state.generation;state.ticket.view=v;
    state.ticket.depth_index=depth;state.ticket.ordinal=state.depth_counts[depth];state.ticket.groups=(v.rows+3)/4;
    memset(state.storage,0,state.ticket.mask_bytes*2+state.ticket.count_entries*4);
    for(size_t i=0;i<state.ticket.count_entries;++i)state.ticket.counts[i]=LIE_ATTN_MASK_GUARD_WORD;
    state.phase=LIE_ATTN_MASK_WAIT_ORIGINAL;state.inflight=true;state.owner=pthread_self();
    state.original_function=state.counter_function=state.device_output=0;
    *out=state.ticket;pthread_mutex_unlock(&mutex);return true;
}
bool lie_attn_mask_current(lie_attn_mask_ticket *out,unsigned *phase) {
    pthread_mutex_lock(&mutex);
    bool ok=out&&phase&&state.live&&state.inflight&&pthread_equal(state.owner,pthread_self());
    if(ok){*out=state.ticket;*phase=state.phase;}
    pthread_mutex_unlock(&mutex);return ok;
}
void lie_attn_mask_fail(unsigned error) {
    pthread_mutex_lock(&mutex);fail(error?error:LIE_ATTN_MASK_SCOPE);pthread_mutex_unlock(&mutex);
}
bool lie_attn_mask_original(uint64_t token,uintptr_t fn,lie_attn_mask_view actual,
        uint32_t first,const unsigned grid[3],const unsigned block[3],size_t lds,
        bool symbol_ok,int status) {
    pthread_mutex_lock(&mutex);bool ok=owns(token);
    if(ok&&(state.phase!=LIE_ATTN_MASK_WAIT_ORIGINAL||!fn||!symbol_ok||status||first||lds||
            !geometry(grid,block,2,256)||!equal_view(actual,state.ticket.view))) {
        fail(LIE_ATTN_MASK_LAUNCH);ok=false;
    }
    if(ok){state.phase=LIE_ATTN_MASK_ORIGINAL_SEEN;state.original_function=fn;}
    pthread_mutex_unlock(&mutex);return ok;
}
bool lie_attn_mask_expect_counter(uint64_t token,uintptr_t output) {
    pthread_mutex_lock(&mutex);bool ok=owns(token);
    const uintptr_t mask=state.ticket.view.mask;
    const size_t bytes=ok?(state.ticket.count_entries-2)*4:0;
    if(ok&&(state.error||state.phase!=LIE_ATTN_MASK_ORIGINAL_SEEN||!output||output%4||
       output>UINTPTR_MAX-bytes||!(output+bytes<=mask||mask+state.ticket.mask_bytes<=output))) {
        fail(LIE_ATTN_MASK_LAUNCH);ok=false;
    }
    if(ok){state.phase=LIE_ATTN_MASK_WAIT_COUNTER;state.device_output=output;}
    pthread_mutex_unlock(&mutex);return ok;
}
bool lie_attn_mask_counter(uint64_t token,uintptr_t fn,uintptr_t mask,uintptr_t output,
        lie_diag_attention_union_plan p,const unsigned grid[3],const unsigned block[3],
        size_t lds,bool symbol_ok,int status) {
    pthread_mutex_lock(&mutex);bool ok=owns(token);lie_attn_mask_view v=state.ticket.view;
    if(ok&&(state.phase!=LIE_ATTN_MASK_WAIT_COUNTER||!fn||!symbol_ok||status||lds||
       !geometry(grid,block,1,32)||mask!=v.mask||output!=state.device_output||
       p.rows!=v.rows||p.start_pos!=v.start||p.mask_words!=v.mask_words||
       p.groups!=state.ticket.groups||p.output_bytes!=(state.ticket.count_entries-2)*4)) {
        fail(LIE_ATTN_MASK_LAUNCH);ok=false;
    }
    if(ok){state.phase=LIE_ATTN_MASK_COUNTER_SEEN;state.counter_function=fn;}
    pthread_mutex_unlock(&mutex);return ok;
}
bool lie_attn_mask_complete(uint64_t token,int status) {
    pthread_mutex_lock(&mutex);
    if(!owns(token)){pthread_mutex_unlock(&mutex);return false;}
    lie_attn_mask_ticket t=state.ticket;lie_attn_mask_view v=t.view;
    if(status)fail(LIE_ATTN_MASK_TRANSPORT);
    if(state.phase!=LIE_ATTN_MASK_COUNTER_SEEN)fail(LIE_ATTN_MASK_LAUNCH);
    if(memcmp(t.before,t.after,t.mask_bytes))fail(LIE_ATTN_MASK_CHANGED);
    if(t.counts[0]!=LIE_ATTN_MASK_GUARD_WORD||
       t.counts[t.count_entries-1]!=LIE_ATTN_MASK_GUARD_WORD)fail(LIE_ATTN_MASK_GUARD);
    write_bytes("ROW1",4);
    uint32_t fields[]={state.written,t.depth_index,t.ordinal,v.rows,v.start,v.mask_words,
        v.heads,v.kv_heads,v.dim,v.ratio,2048,v.start>=65536,0,t.groups,
        state.original_function!=0,state.counter_function!=0};
    for(unsigned i=0;i<16;++i)u32(fields[i]);
    uintptr_t addresses[]={v.q,v.gate,v.k,v.v,v.mask,v.out,v.stream,
        state.original_function,state.counter_function,state.device_output};
    for(unsigned i=0;i<10;++i)u64(addresses[i]);
    write_bytes(t.before,t.mask_bytes);write_bytes(t.after,t.mask_bytes);write_bytes(t.counts,t.count_entries*4);
    ++state.written;++state.depth_counts[t.depth_index];state.inflight=false;state.phase=0;
    bool ok=!state.error;pthread_mutex_unlock(&mutex);return ok;
}
int lie_attn_mask_finish(int actual) {
    pthread_mutex_lock(&mutex);
    if(!state.live){pthread_mutex_unlock(&mutex);return actual;}
    if(state.inflight){fail(LIE_ATTN_MASK_INCOMPLETE);pthread_mutex_unlock(&mutex);return actual?actual:1;}
    if(state.written!=state.config.layers*state.config.depth_count)fail(LIE_ATTN_MASK_INCOMPLETE);
    for(unsigned i=0;i<state.config.depth_count;++i)
        if(state.depth_counts[i]!=state.config.layers)fail(LIE_ATTN_MASK_INCOMPLETE);
    write_bytes("END1",4);u32(state.written);u32((uint32_t)actual);u32(!state.error&&actual==0);
    if(fflush(state.file)||fsync(fileno(state.file)))fail(LIE_ATTN_MASK_IO);
    if(fclose(state.file))fail(LIE_ATTN_MASK_IO);
    state.file=NULL;
    int fd=openat(state.directory,"masks.meta.json",O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    FILE *meta=fd<0?NULL:fdopen(fd,"w");
    if(!meta){if(fd>=0)close(fd);fail(LIE_ATTN_MASK_IO);}
    else {
        if(fprintf(meta,"{\"complete\":%s,\"records\":%u,\"expected_records\":%u,\"actual_client_exit\":%d,\"first_error\":%u,\"diagnostic_only\":true,\"model_timing_usable\":false}\n",
            !state.error&&actual==0?"true":"false",state.written,state.config.layers*state.config.depth_count,actual,state.error)<0||
            fflush(meta)||fsync(fileno(meta)))fail(LIE_ATTN_MASK_IO);
        if(fclose(meta))fail(LIE_ATTN_MASK_IO);
    }
    if(close(state.directory))fail(LIE_ATTN_MASK_IO);
    free(state.storage);state.storage=NULL;state.directory=-1;state.live=false;
    int result=actual?actual:state.error?1:0;pthread_mutex_unlock(&mutex);return result;
}
unsigned lie_attn_mask_error(void) {
    pthread_mutex_lock(&mutex);unsigned e=state.error;pthread_mutex_unlock(&mutex);return e;
}
