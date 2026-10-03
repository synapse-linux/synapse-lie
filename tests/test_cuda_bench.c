/* SPDX-License-Identifier: MIT */
/* Exercise the actual benchmark client with a synthetic checkpoint. */
#define main cuda_bench_main
#include "../tools/cuda-bench.c"
#undef main
#include "qwen_model_fixture.h"
#include <assert.h>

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
    argv[9]="65";assert(!options(10,argv,&o));argv[9]="7";
    argv[5]="--unknown";assert(!options(10,argv,&o));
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
int main(void) {
    qwen_model_fixture fixture;qwen_model_fixture_create(&fixture);fixture.config.context=2048;
    char path[128];snprintf(path,sizeof(path),"%s/tokens",fixture.directory);parsers(path);
    lie_weight_index *index=NULL;lie_qwen_model_weights *host=NULL;lie_error error={0};
    assert(lie_weight_index_open(fixture.directory,&index,&error)==LIE_OK);
    assert(lie_qwen_model_weights_bind(index,&fixture.config,&host,&error)==LIE_OK);
    int32_t ids[15];for(unsigned i=0;i<15;++i)ids[i]=(int32_t)(i%7+1);
    struct bench_options o={.context=64,.chunk=7,.outputs=5,.users=2,.kv_bits=8,.timeout=60,.plan_only=1,.io_workers=4,.sampling={1234,1,.95,20}};
    struct bench_plan p;assert(plan(&o,host,15,&p,&error)==LIE_OK && p.resident && p.accounted>p.resident && p.io.slots==2);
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
        assert(count==users && strstr(text,"\"event\":\"complete\",\"exit_code\":0"));fputs(text,stdout);free(text);assert(!fclose(out));
#ifdef LIE_SESSION_STUB
        assert(!session_test_resources);
#endif
    }
    interrupted=1;out=fopen(path,"w+");assert(out && execute(&o,host,ids,15,out)==130);interrupted=0;assert(!fclose(out));
    assert(!unlink(path));lie_qwen_model_weights_close(&host);lie_weight_index_close(&index);qwen_model_fixture_close(&fixture);
#ifdef LIE_SESSION_STUB
    assert(!session_test_resources);puts("CUDA benchmark input, planning, budget refusal, C1/C2 lifecycle and cancellation: PASS (CPU STUB ONLY)");
#else
    puts("CUDA benchmark input, planning, budget refusal, C1/C2 lifecycle and cancellation: PASS (SYNTHETIC GPU ONLY)");
#endif
    return 0;
}
