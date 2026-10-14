/* SPDX-License-Identifier: MIT */
/* Exercise the actual benchmark client with a synthetic checkpoint. */
#include "lie/cuda_qwen_execution.h"
static unsigned io_creates,execution_creates,interrupt_after_closes;
static lie_io *observed_io;
static lie_io_status bench_io_create(const lie_io_options *,lie_io **);
static lie_status bench_execution_create(lie_cuda_qwen_weights *,lie_io *,const lie_cuda_qwen_session_options *,lie_cuda_qwen_execution **,lie_execution *,lie_error *);
static lie_status bench_execution_close(lie_cuda_qwen_execution **,lie_error *);
#define lie_io_create bench_io_create
#define lie_cuda_qwen_execution_create bench_execution_create
#define lie_cuda_qwen_execution_close bench_execution_close
#define main cuda_bench_main
#include "../tools/cuda-bench.c"
#undef main
#undef lie_io_create
#undef lie_cuda_qwen_execution_create
#undef lie_cuda_qwen_execution_close
#include "qwen_model_fixture.h"
#include <assert.h>
#include <sys/wait.h>

static lie_io_status bench_io_create(const lie_io_options *o,lie_io **out) {
    ++io_creates;lie_io_status r=lie_io_create(o,out);if(r==LIE_IO_OK)observed_io=*out;return r;
}
static lie_status bench_execution_create(lie_cuda_qwen_weights *w,lie_io *io,const lie_cuda_qwen_session_options *o,lie_cuda_qwen_execution **owner,lie_execution *execution,lie_error *e) {
    assert(io==observed_io);lie_io_state s;assert(lie_io_snapshot(io,&s)==LIE_IO_OK);
    assert(!s.queued && !s.running && !s.ready && !s.borrowed && !s.stopping);
    ++execution_creates;return lie_cuda_qwen_execution_create(w,io,o,owner,execution,e);
}
static lie_status bench_execution_close(lie_cuda_qwen_execution **owner,lie_error *e) {
    lie_status r=lie_cuda_qwen_execution_close(owner,e);
    if(r==LIE_OK && interrupt_after_closes && !--interrupt_after_closes)interrupted=1;
    return r;
}

static void token_file(const char *path,const char *text,size_t bytes) {
    FILE *f=fopen(path,"wb");assert(f);assert(fwrite(text,1,bytes,f)==bytes);assert(!fclose(f));
}
static void parsers(const char *path) {
    uint64_t u=77;double d=77;
    assert(integer("18446744073709551615",UINT64_MAX,&u) && u==UINT64_MAX);
    assert(!integer("18446744073709551616",UINT64_MAX,&u) && u==UINT64_MAX);
    assert(!integer("-1",UINT64_MAX,&u) && !integer("+1",UINT64_MAX,&u));
    assert(!integer(" 1",UINT64_MAX,&u) && !integer("1x",UINT64_MAX,&u));
    assert(!real("nan",&d) && !real("inf",&d) && !real("0x1p1",&d) && !real("1,5",&d) && d==77);
    char *argv[]={"bench","--model","model","--tokens","tokens","--plan-only","--context","64","--chunk","7",NULL};
    struct bench_options o;assert(options(10,argv,&o) && o.context==64 && o.plan_only);
    assert(!o.ple_on_ssd);
    char *ssd[]={"bench","--model","model","--tokens","tokens","--plan-only","--ple-on-ssd","--gdn-flow","original","--io-workers","16",NULL};
    assert(options(11,ssd,&o) && o.ple_on_ssd && o.io_workers==16);
    ssd[10]="4";assert(!options(11,ssd,&o));ssd[10]="16";
    ssd[8]="eager";assert(!options(11,ssd,&o));
    char *original[]={"bench","--model","model","--tokens","tokens","--plan-only","--gdn-flow","original",NULL};
    assert(options(8,original,&o) && o.ple_on_ssd && o.io_workers==64);
    char *ram[]={"bench","--model","model","--tokens","tokens","--plan-only","--gdn-flow","original","--ple-on-ram",NULL};
    assert(options(9,ram,&o) && !o.ple_on_ssd);
    char *conflict[]={"bench","--model","model","--tokens","tokens","--plan-only","--gdn-flow","original","--ple-on-ram","--ple-on-ssd",NULL};
    assert(!options(10,conflict,&o));
    char *wrong_workers[]={"bench","--model","model","--tokens","tokens","--plan-only","--gdn-flow","original","--io-workers","4",NULL};
    assert(!options(10,wrong_workers,&o));
    char *kv[]={"bench","--model","model","--tokens","tokens","--plan-only","--kv-bits","4",NULL};
    assert(options(8,kv,&o) && o.kv_bits==4);
    kv[7]="8";assert(options(8,kv,&o) && o.kv_bits==8);
    kv[7]="16";assert(options(8,kv,&o) && o.kv_bits==16);
    kv[7]="2";assert(!options(8,kv,&o));kv[7]="0";assert(!options(8,kv,&o));
    char *share[]={"bench","--model","model","--tokens","tokens","--plan-only","--decode-share","0.5",NULL};
    assert(!options(8,share,&o));share[7]="0";assert(!options(8,share,&o));
    share[7]="nan";assert(!options(8,share,&o));share[7]="-1";assert(!options(8,share,&o));
    argv[9]="65";assert(!options(10,argv,&o));argv[9]="7";
    argv[5]="--unknown";assert(!options(10,argv,&o));
    char *repeat[]={"bench","--model","model","--tokens","tokens","--plan-only","--warmups","1","--repetitions","3",NULL};
    assert(options(10,repeat,&o) && o.resident && o.warmups==1 && o.repetitions==3);
    repeat[9]="127";assert(options(10,repeat,&o));repeat[9]="128";assert(!options(10,repeat,&o));
    repeat[7]="4294967295";repeat[9]="4294967295";assert(!options(10,repeat,&o));
    repeat[7]="0";repeat[9]="0";assert(!options(10,repeat,&o));repeat[9]="1";assert(options(10,repeat,&o));
    int32_t *ids=NULL;uint32_t n=99;
    const char *valid=" 0\t128\r\n1\f2\v";token_file(path,valid,strlen(valid));
    assert(read_tokens(path,4,129,&ids,&n) && n==4 && ids[0]==0 && ids[1]==128 && ids[3]==2);free(ids);ids=NULL;
    const char *bad[]={"","  ","-1","+1","1,2","129","4294967296","1.0","1x","1 2 3 4 5","00000000000","1\n2\0003"};
    for(unsigned i=0;i<sizeof(bad)/sizeof(*bad);++i) {
        token_file(path,bad[i],i==11?5:strlen(bad[i]));n=99;
        assert(!read_tokens(path,4,129,&ids,&n) && !ids && n==99);
    }
    assert(!unlink(path));
}
static char *read_output(FILE *f) {
    assert(!fflush(f) && !fseek(f,0,SEEK_END));long size=ftell(f);assert(size>0 && size<65536);
    rewind(f);char *text=malloc((size_t)size+1);assert(text && fread(text,1,(size_t)size,f)==(size_t)size);text[size]=0;return text;
}
static unsigned occurrences(const char *text,const char *pattern) {
    unsigned count=0;for(const char *at=text;(at=strstr(at,pattern));++at)++count;return count;
}
int main(void) {
    qwen_model_fixture fixture;qwen_model_fixture_create(&fixture);fixture.config.context=2048;
    char path[128];snprintf(path,sizeof(path),"%s/tokens",fixture.directory);parsers(path);
    lie_weight_index *index=NULL;lie_qwen_model_weights *host=NULL;lie_error error={0};
    assert(lie_weight_index_open(fixture.directory,&index,&error)==LIE_OK);
    assert(lie_qwen_model_weights_bind(index,&fixture.config,&host,&error)==LIE_OK);
    int32_t ids[15];for(unsigned i=0;i<15;++i)ids[i]=(int32_t)(i%7+1);
    struct bench_options o={.context=64,.chunk=7,.outputs=5,.users=2,.kv_bits=8,.timeout=60,.plan_only=1,.io_workers=4,.sampling={1234,1,.95,20}};
    struct bench_plan p;assert(plan(&o,host,15,&p,&error)==LIE_OK && p.resident && p.accounted>p.resident && p.io.slots==2);
    {
        struct bench_plan packed,plain;
        o.kv_bits=4;assert(plan(&o,host,15,&packed,&error)==LIE_OK && packed.session.kv_bits==4);
        o.kv_bits=16;assert(plan(&o,host,15,&plain,&error)==LIE_OK && plain.session.kv_bits==0);
        assert(packed.sizes.device_bytes<p.sizes.device_bytes && p.sizes.device_bytes<plain.sizes.device_bytes);
        o.kv_bits=8;
    }
    snprintf(path,sizeof(path),"%s/output",fixture.directory);
    FILE *out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==0);
    char *text=read_output(out);assert(strstr(text,"\"metadata_only\":true") && !strstr(text,"\"event\":\"run\""));free(text);assert(!fclose(out));
#ifdef LIE_SESSION_STUB
    extern unsigned session_test_resources;assert(!session_test_resources);
#endif
    o.plan_only=0;o.budget=p.accounted-1;
    out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==2);assert(!fclose(out));
    o.budget=p.accounted;
#ifdef LIE_SESSION_STUB
    extern unsigned session_test_fault;
    session_test_fault=2; /* Refuse an owned calloc after weight setup. */
    out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==3);assert(!fclose(out));
    assert(!session_test_resources && !session_test_fault);
#endif
    for(unsigned keep=0;keep<2;++keep)for(unsigned users=1;users<=2;++users) {
        o.keep_prefill_logits=keep;o.users=users;out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==0);
        text=read_output(out);assert(strstr(text,"\"status\":0") && strstr(text,"\"outputs\":5,\"position\":19") && strstr(text,"\"decode_windows\":4"));
        unsigned count=0;for(char *at=text;(at=strstr(at,"\"event\":\"request\""));++at)++count;
        assert(strstr(text,keep?"\"prefill_logits\":\"each\"":"\"prefill_logits\":\"last\""));
        assert(count==users && strstr(text,"\"event\":\"complete\",\"exit_code\":0"));fputs(text,stdout);assert(!fflush(stdout));free(text);assert(!fclose(out));
#ifdef LIE_SESSION_STUB
        assert(!session_test_resources);
#endif
    }
    interrupted=1;out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==130);interrupted=0;assert(!fclose(out));
    o.resident=1;o.warmups=1;o.repetitions=3;o.keep_prefill_logits=0;
    unsigned before_io=io_creates,before_exec=execution_creates;
#ifdef LIE_SESSION_STUB
    extern unsigned session_test_weight_creates,session_test_weight_loads,session_test_state_creates;
    unsigned before_weights=session_test_weight_creates,before_loads=session_test_weight_loads,before_states=session_test_state_creates;
#endif
    out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==0);text=read_output(out);
    assert(occurrences(text,"\"event\":\"loaded\"")==1 && occurrences(text,"\"event\":\"trial\"")==4);
    assert(occurrences(text,"\"warmup\":true")==1 && occurrences(text,"\"load_ns\"")==1);
    assert(occurrences(text,"\"outputs\":5,\"position\":19")==4*o.users);
    assert(strstr(text,"\"trial\":3,\"exit_code\":0") && strstr(text,"\"trials\":4"));
    assert(io_creates==before_io+1 && execution_creates==before_exec+4*o.users);
    fputs(text,stdout);assert(!fflush(stdout));free(text);assert(!fclose(out));
#ifdef LIE_SESSION_STUB
    assert(session_test_weight_creates==before_weights+1 && session_test_weight_loads==before_loads+1+fixture.config.layers+fixture.config.ple_count);
    assert(session_test_state_creates==before_states+4*o.users && !session_test_resources);
    extern unsigned session_test_skip;
    session_test_fault=5;session_test_skip=o.users; /* Fail the first session of the second trial. */
    out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==3);text=read_output(out);
    assert(occurrences(text,"\"event\":\"trial\"")==2 && strstr(text,"\"trials\":2") && !session_test_resources);
    free(text);assert(!fclose(out));
    pid_t child=fork();assert(child>=0);
    if(!child) {
        session_test_fault=22; /* Graph close failure must retain the pinned weight owner. */
        FILE *failed=tmpfile();assert(failed && execute(&o,host,ids,15,failed)==4);
        assert(session_test_resources);_exit(0);
    }
    int child_status;assert(waitpid(child,&child_status,0)==child && WIFEXITED(child_status) && WEXITSTATUS(child_status)==0);
#endif
    interrupt_after_closes=o.users;out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==130);text=read_output(out);
    assert(occurrences(text,"\"event\":\"trial\"")==1 && strstr(text,"\"trials\":1"));
    free(text);assert(!fclose(out));interrupted=0;
#ifdef LIE_SESSION_STUB
    assert(!session_test_resources);
#endif
    /* Actual shared generator/client with delayed acceptance stubs. This is
     * protocol/lifetime evidence only; there is no numerical CPU model. */
    o.original_gdn=1;o.mtp_depth=6;o.resident=0;o.warmups=0;o.repetitions=1;o.keep_prefill_logits=0;o.budget=UINT64_MAX;
#ifdef LIE_SESSION_STUB
    extern unsigned session_test_queue_creates,session_test_queue_destroys,session_test_shared_graphs;
    extern unsigned session_test_live_queries,session_test_live_query_states[512];
    unsigned queues_before=session_test_queue_creates,closes_before=session_test_queue_destroys,graphs_before=session_test_shared_graphs;
    unsigned live_before=session_test_live_queries;before_states=session_test_state_creates;
#endif
    out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==0);text=read_output(out);
    assert(strstr(text,"\"cache_reserve_positions\":7") && strstr(text,"\"cache_physical_positions\":71") && strstr(text,"\"qsa_block_stride\":18"));
    assert(strstr(text,"\"gdn_flow\":\"original-pending\"") && occurrences(text,"\"outputs\":5,\"position\":19")==o.users);
    assert(strstr(text,"\"cache_policy\":\"native-dynamic\"") && strstr(text,"\"cache_initial_positions\":71") && strstr(text,"\"cache_growth_positions\":8192") && strstr(text,"\"cache_admission_extra_positions\":8"));
    assert(strstr(text,"\"memory_policy\":\"shared-native-pool\"") && strstr(text,"\"compute_queue\":\"shared-ordered\""));
    assert(occurrences(text,"\"event\":\"native_memory\",\"allocated_bytes\":0")==1 && strstr(text,"\"queue_pins\":0,\"failed\":0"));
    assert(occurrences(text,"\"event\":\"native_memory_live\",\"scope\":\"current-owned-arenas\"")==1 && strstr(text,"\"uses_host_memavailable\":false"));
    free(text);assert(!fclose(out));
#ifdef LIE_SESSION_STUB
    assert(session_test_queue_creates==queues_before+1 && session_test_queue_destroys==closes_before+1);
    assert(session_test_shared_graphs==graphs_before+o.users && !session_test_resources);
    assert(session_test_live_queries==live_before+1 && session_test_live_query_states[live_before]==before_states+o.users);
#endif
    /* Resident original trials retain one actual slot/user. Verify complete
     * output sequences, creators and teardown across repeat requests. */
    o.resident=1;o.warmups=1;o.repetitions=3;o.sampling.temperature=0;
#ifdef LIE_SESSION_STUB
    before_states=session_test_state_creates;
    queues_before=session_test_queue_creates;closes_before=session_test_queue_destroys;graphs_before=session_test_shared_graphs;
    live_before=session_test_live_queries;
#endif
    out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==0);text=read_output(out);
    assert(strstr(text,"\"state_policy\":\"reusable-slot-per-user\"") && occurrences(text,"\"outputs\":5,\"position\":19")==4*o.users);
    assert(occurrences(text,"\"ids\":[0,0,0,0,0]")==4*o.users);
    assert(strstr(text,"\"trial\":3,\"exit_code\":0") && strstr(text,"\"trials\":4"));
    assert(occurrences(text,"\"event\":\"native_memory\",\"allocated_bytes\":0")==1 && strstr(text,"\"queue_pins\":0,\"failed\":0"));
    assert(occurrences(text,"\"event\":\"native_memory_live\",\"scope\":\"current-owned-arenas\"")==4);
    free(text);assert(!fclose(out));
#ifdef LIE_SESSION_STUB
    assert(session_test_state_creates==before_states+o.users && !session_test_resources);
    assert(session_test_queue_creates==queues_before+1 && session_test_queue_destroys==closes_before+1 && session_test_shared_graphs==graphs_before+o.users);
    assert(session_test_live_queries==live_before+4);
    for(unsigned i=0;i<4;++i)assert(session_test_live_query_states[live_before+i]==before_states+o.users);
    child=fork();assert(child>=0);
    if(!child) {
        session_test_fault=29;
        FILE *failed=tmpfile();assert(failed && execute(&o,host,ids,15,failed)==4);
        assert(session_test_resources);_exit(0);
    }
    assert(waitpid(child,&child_status,0)==child && WIFEXITED(child_status) && WEXITSTATUS(child_status)==0);
#endif
    o.resident=0;o.warmups=0;o.repetitions=1;
    /* Actual original-plan arithmetic through the maximum logical context;
     * this remains header/shape metadata, without allocating a model cache. */
    for(unsigned context=262144;context<=1048576;context*=4) {
        fixture.config.context=context;lie_qwen_model_weights_close(&host);
        assert(lie_qwen_model_weights_bind(index,&fixture.config,&host,&error)==LIE_OK);
        o.context=context;o.chunk=7;assert(plan(&o,host,15,&p,&error)==LIE_OK);
        assert(p.session.capacity==context && p.cache_reserve==7 && p.cache_capacity==context+7 && p.qsa_blocks==(context+10)/4);
    }
    assert(!unlink(path));lie_qwen_model_weights_close(&host);lie_weight_index_close(&index);qwen_model_fixture_close(&fixture);
#ifdef LIE_SESSION_STUB
    assert(!session_test_resources);puts("CUDA benchmark input, planning, budget refusal, C1/C2 lifecycle and cancellation: PASS (CPU STUB ONLY)");
#else
    puts("CUDA benchmark input, planning, budget refusal, C1/C2 lifecycle and cancellation: PASS (SYNTHETIC GPU ONLY)");
#endif
    return 0;
}
