/* SPDX-License-Identifier: MIT */
#include "lie/stream.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void *__real_calloc(size_t,size_t);
static unsigned allocations,fail_allocate;
void *__wrap_calloc(size_t n,size_t size){++allocations;return fail_allocate?NULL:__real_calloc(n,size);}
static lie_stream *active;
static int stopped;static int32_t emitted[64];static uint32_t emitted_n,emit_calls;
static int emit(void *user,const int32_t *v,uint32_t n) {
    assert(user==(void *)(uintptr_t)7 && n && n<=7);lie_error e={0};lie_stream_status s;
    assert(lie_stream_snapshot(active,&s,&e)==LIE_INVALID);assert(lie_stream_close(&active,&e)==LIE_INVALID && active);
    memcpy(emitted+emitted_n,v,(size_t)n*4);emitted_n+=n;++emit_calls;return stopped;
}
static void require(lie_status r,lie_error *e){if(r!=LIE_OK){fprintf(stderr,"%s\n",e->message);abort();}}
static void ids(const int32_t *p,uint32_t n){putchar('[');for(uint32_t i=0;i<n;++i)printf("%s%d",i?",":"",p[i]);putchar(']');}
static void record(lie_stream *p,unsigned c,unsigned stage){lie_error e={0};lie_stream_status s;const int32_t *v;uint32_t n;
    require(lie_stream_snapshot(p,&s,&e),&e);printf("{\"case\":%u,\"stage\":%u,\"out\":",c,stage);require(lie_stream_outputs(p,&v,&n,&e),&e);ids(v,n);
    printf(",\"context\":");require(lie_stream_context(p,&v,&n,&e),&e);ids(v,n);printf(",\"committed\":");require(lie_stream_committed(p,&v,&n,&e),&e);ids(v,n);
    printf(",\"owed\":%u,\"done\":%u,\"error\":%u,\"rounds\":%llu,\"min_rows\":%u,\"drafted\":%llu,\"accepted\":%llu,\"decode_ns\":%llu,\"emitted\":",s.owed,s.done,s.error,(unsigned long long)s.stats.rounds,s.stats.min_rows,(unsigned long long)s.stats.drafted,(unsigned long long)s.stats.accepted,(unsigned long long)s.stats.decode_ns);ids(emitted,emitted_n);puts("}");}
int main(int argc,char **argv){unsigned traces=argc==2 && !strcmp(argv[1],"--traces");lie_error e={0};
    const int32_t prompt[]={10,11,12},first[]={21},next[]={22,23,24},eos[]={24};
    for(unsigned c=0;c<8;++c){emitted_n=emit_calls=0;stopped=0;lie_stream *p=NULL;
        lie_stream_options o={1,sizeof(o),3,c==0?1:c==1?4:8,6,256,c!=4,c!=5,prompt,emit,(void *)(uintptr_t)7,SIZE_MAX};
        require(lie_stream_create(&o,&p,&e),&e);active=p;require(lie_stream_start(p,100,&e),&e);unsigned before=allocations;
        require(lie_stream_take(p,first,1,eos,1,200,&e),&e);if(traces)record(p,c,0);
        if(c==0){assert(emit_calls==1);require(lie_stream_close(&p,&e),&e);active=NULL;continue;}
        require(lie_stream_counted(p,3,&e),&e);require(lie_stream_commit(p,first,1,&e),&e);
        int32_t proposals[]={22,23};require(lie_stream_propose(p,proposals,2,&e),&e);const int32_t *window;uint32_t wn;
        require(lie_stream_window(p,&window,&wn,&e),&e);assert(wn==(c==4?1:3) && window[0]==21);
        int32_t copied[7];memcpy(copied,window,(size_t)wn*4);
        const int32_t *context;uint32_t context_n;require(lie_stream_context(p,&context,&context_n,&e),&e);assert(context_n>=4);
        assert(lie_stream_continued(p,SIZE_MAX,(lie_stream **)(void *)context,&e)==LIE_INVALID);
        assert(lie_stream_propose(p,window,wn,&e)==LIE_INVALID);require(lie_stream_hold(p,&e),&e);assert(lie_stream_close(&p,&e)==LIE_INVALID && p);require(lie_stream_release(p,&e),&e);
        if(c==2)stopped=1;
        if(c==3){require(lie_stream_fail(p,&e),&e);}
        else require(lie_stream_take(p,next,3,eos,1,600,&e),&e);
        assert(allocations==before);if(traces)record(p,c,1);
        if(c==6 || c==7){lie_stream *replay=NULL;require(lie_stream_continued(p,SIZE_MAX,&replay,&e),&e);active=replay;emitted_n=emit_calls=0;stopped=0;
            require(lie_stream_start(replay,1000,&e),&e);require(lie_stream_take(replay,first,1,eos,1,1100,&e),&e);
            require(lie_stream_counted(replay,4,&e),&e);int32_t again[]={22,c==7?99:23,24,25};
            require(lie_stream_take(replay,again,4,eos,1,1600,&e),&e);assert(emitted_n==1 && emitted[0]==25);if(traces)record(replay,c,2);
            lie_stream_status s;require(lie_stream_snapshot(replay,&s,&e),&e);assert(s.error==(c==7) && s.done==(c==7) && s.stats.rounds==2 && s.stats.drafted==5 && s.stats.accepted==5);
            require(lie_stream_close(&replay,&e),&e);active=p;}
        require(lie_stream_close(&p,&e),&e);active=NULL;
    }
    lie_stream *p=NULL;lie_stream_options o={1,sizeof(o),3,8,6,256,1,1,prompt,NULL,NULL,0};size_t unchanged=17;
    assert(lie_stream_plan(&o,&unchanged,&e)==LIE_INVALID && unchanged==17);o.metadata_budget_bytes=SIZE_MAX;fail_allocate=1;assert(lie_stream_create(&o,&p,&e)==LIE_INVALID && !p);fail_allocate=0;
    if(!traces)puts("Original Stream: take/count/commit/window/replay, fresh-only emit, EOS/stop/error, callback/retained close and no hot allocation PASS (HOST ONLY)");
    return 0;
}
