/* SPDX-License-Identifier: MIT */
#include "lie/tensorfold_path.h"
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <time.h>
static int integer(const char *s,uint64_t max,uint64_t *out) {
    if(!s || !*s || *s=='-' || *s=='+')return 0;
    char *end;errno=0;unsigned long long n=strtoull(s,&end,10);
    if(errno || *end || n>max)return 0;
    *out=(uint64_t)n;return 1;
}
static int real(const char *s,double *out) {
    char *end;errno=0;double v=strtod(s,&end);if(errno || end==s || *end || !isfinite(v))return 0;*out=v;return 1;
}
static int report(FILE *f,const char *s,size_t n) { return fwrite(s,1,n,f)==n && fputc('\n',f)!=EOF && fflush(f)==0; }
static int load_tokens(const char *path,int32_t *ids,uint32_t capacity,uint32_t limit,uint32_t *total) {
    FILE *input=fopen(path,"r");if(!input)return 0;
    *total=0;char word[64];int okay=1;
    while(fscanf(input,"%63s",word)==1) {
        uint64_t n;if(*total==capacity || !integer(word,INT32_MAX,&n)) { okay=0;break; }
        ids[(*total)++]=(int32_t)n;
    }
    if(ferror(input) || !*total || limit>capacity-*total)okay=0;
    if(fclose(input)!=0)okay=0;
    return okay;
}
static int token_sequence(const char *path,char **paths,uint32_t expected) {
    FILE *input=fopen(path,"r");if(!input)return 0;
    char *line=NULL;size_t capacity=0;uint32_t count=0;int okay=1;ssize_t bytes;
    while((bytes=getline(&line,&capacity,input))>=0) {
        if(memchr(line,0,(size_t)bytes)) { okay=0;break; }
        while(bytes && (line[bytes-1]=='\n' || line[bytes-1]=='\r'))line[--bytes]=0;
        if(!bytes || bytes>4096 || count==expected || line[0]!='/') { okay=0;break; }
        paths[count]=strdup(line);if(!paths[count]) { okay=0;break; }++count;
    }
    if(ferror(input) || count!=expected)okay=0;
    free(line);if(fclose(input)!=0)okay=0;return okay;
}
typedef struct { char *label,*path;uint32_t count,width,warmup,idle_ms;lie_sampling sampling; } bench_case;
static int workload_plan(const char *path,bench_case *cases,uint32_t *total) {
    FILE *input=fopen(path,"r");if(!input)return 0;
    char *line=NULL;size_t capacity=0;ssize_t bytes;int okay=1;*total=0;
    while((bytes=getline(&line,&capacity,input))>=0) {
        if(*total==200 || bytes>8192 || memchr(line,0,(size_t)bytes)) { okay=0;break; }
        while(bytes && (line[bytes-1]=='\n' || line[bytes-1]=='\r'))line[--bytes]=0;
        char *fields[8],*cursor=line;unsigned n=0;
        while(n<8) { fields[n++]=cursor;if(n==8)break;char *tab=strchr(cursor,'\t');if(!tab)break;*tab=0;cursor=tab+1; }
        if(n!=8 || strchr(fields[7],'\t') || !*fields[0] || strlen(fields[0])>63 || fields[1][0]!='/' || strlen(fields[1])>4096) { okay=0;break; }
        for(const char *s=fields[0];*s;++s)
            if(!((*s>='a' && *s<='z') || (*s>='A' && *s<='Z') || (*s>='0' && *s<='9') || *s=='_' || *s=='-' || *s=='.'))okay=0;
        uint64_t count,width,seed,warmup,idle;double temperature;
        if(!okay || !integer(fields[2],UINT32_MAX,&count) || !count || !integer(fields[3],8,&width) || !width ||
           !real(fields[4],&temperature) || !integer(fields[5],UINT64_MAX,&seed) || !integer(fields[6],1,&warmup) ||
           !integer(fields[7],60000,&idle)) { okay=0;break; }
        bench_case *c=&cases[(*total)++];c->label=strdup(fields[0]);c->path=strdup(fields[1]);
        c->count=(uint32_t)count;c->width=(uint32_t)width;c->warmup=(uint32_t)warmup;c->idle_ms=(uint32_t)idle;
        c->sampling=(lie_sampling){seed,temperature,.95,20};
        if(!c->label || !c->path) { okay=0;break; }
    }
    if(ferror(input) || !*total)okay=0;
    free(line);if(fclose(input)!=0)okay=0;return okay;
}
int main(int argc,char **argv) {
    lie_tensorfold_path_options o={.context=262144,.slots=5,.depth=6,.confidence=.6,.kv="int8",.version="v0.6.1",.vision=1};
    lie_sampling sampling={1234,1,.95,20};const char *tokens=NULL,*sequence=NULL,*plan=NULL,*output=NULL,*reactive=NULL;uint32_t count=32,width=1,warmups=1,repetitions=5,idle_ms=0,credit=8,hold=0;int drafts=1;
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--help")) { puts("Usage: synapse-lie-bench --root PATH --model PATH (--tokens FILE | --token-sequence FILE | --workload-plan FILE) --output FILE [--source-root PATH --engine-version v0.6.1|v0.3.6.3 --vision on|off --context N --slots N --depth N --drafts on|off --concurrency N --output-tokens N --warmups N --repetitions N --idle-ms N --temperature T --top-k K --top-p P --seed N --reactive-library PATH --reactive-credit N --reactive-hold-ms N]");return 0; }
        if(i+1==argc) { fputs("Missing option value\n",stderr);return 2; }
        const char *key=argv[i],*v=argv[++i];uint64_t n;
        if(!strcmp(key,"--root"))o.root=v;
        else if(!strcmp(key,"--source-root"))o.source_root=v;
        else if(!strcmp(key,"--engine-version")) {
            if(strcmp(v,"v0.6.1") && strcmp(v,"v0.3.6.3"))return 2;
            o.version=v;
        }
        else if(!strcmp(key,"--vision")) {
            if(!strcmp(v,"on"))o.vision=1;
            else if(!strcmp(v,"off"))o.vision=0;
            else return 2;
        }
        else if(!strcmp(key,"--model"))o.model=v;
        else if(!strcmp(key,"--tokens"))tokens=v;
        else if(!strcmp(key,"--token-sequence"))sequence=v;
        else if(!strcmp(key,"--workload-plan"))plan=v;
        else if(!strcmp(key,"--output"))output=v;
        else if(!strcmp(key,"--reactive-library"))reactive=v;
        else if(!strcmp(key,"--drafts")) {
            if(!strcmp(v,"on"))drafts=1;
            else if(!strcmp(v,"off"))drafts=0;
            else { fputs("Drafts must be on or off\n",stderr);return 2; }
        }
        else if(!strcmp(key,"--temperature")) { if(!real(v,&sampling.temperature))return 2; }
        else if(!strcmp(key,"--top-p")) { if(!real(v,&sampling.top_p) || sampling.top_p<0 || sampling.top_p>1)return 2; }
        else if(!strcmp(key,"--seed")) { if(!integer(v,UINT64_MAX,&sampling.seed))return 2; }
        else {
            if(!integer(v,UINT32_MAX,&n))return 2;
            if(!strcmp(key,"--context"))o.context=(uint32_t)n;
            else if(!strcmp(key,"--slots"))o.slots=(uint32_t)n;
            else if(!strcmp(key,"--depth"))o.depth=(uint32_t)n;
            else if(!strcmp(key,"--concurrency"))width=(uint32_t)n;
            else if(!strcmp(key,"--output-tokens"))count=(uint32_t)n;
            else if(!strcmp(key,"--warmups"))warmups=(uint32_t)n;
            else if(!strcmp(key,"--repetitions"))repetitions=(uint32_t)n;
            else if(!strcmp(key,"--idle-ms"))idle_ms=(uint32_t)n;
            else if(!strcmp(key,"--top-k"))sampling.top_k=(uint32_t)n;
            else if(!strcmp(key,"--reactive-credit"))credit=(uint32_t)n;
            else if(!strcmp(key,"--reactive-hold-ms"))hold=(uint32_t)n;
            else { fputs("Unknown option\n",stderr);return 2; }
        }
    }
    if(!o.root || !o.model || ((!!tokens)+(!!sequence)+(!!plan)!=1) || !output || !o.context || !o.slots || o.slots>8 || !width || width>o.slots ||
       !count || !repetitions || repetitions>100 || warmups>100 || o.depth>15 || (drafts && !o.depth) ||
       (o.vision && o.slots<2) || (o.source_root && o.source_root[0]!='/') || idle_ms>60000 || credit>64 || hold>60000 ||
       (reactive && (reactive[0]!='/' || strcmp(o.version,"v0.6.1") || o.slots<2 || (!credit && !hold))) ||
       (!reactive && (credit!=8 || hold)))return 2;
    if((uint64_t)o.context*sizeof(int32_t)>SIZE_MAX)return 2;
    char *paths[200]={0};bench_case cases[200]={0};uint32_t trials=warmups+repetitions;
    int result=2;int32_t *ids=malloc((size_t)o.context*sizeof(*ids));if(!ids)return 2;uint32_t total=0;
    if(plan && !workload_plan(plan,cases,&trials))goto cleanup;
    if(sequence && !token_sequence(sequence,paths,warmups+repetitions))goto cleanup;
    for(uint32_t i=0;i<(plan || sequence?trials:1);++i) {
        if(plan && cases[i].width>o.slots)goto cleanup;
        if(plan) { cases[i].sampling.top_k=sampling.top_k;cases[i].sampling.top_p=sampling.top_p; }
        if(!load_tokens(plan?cases[i].path:sequence?paths[i]:tokens,ids,o.context,plan?cases[i].count:count,&total))goto cleanup;
    }
    FILE *log=fopen(output,"wx");if(!log) { perror("Cannot create benchmark output");goto cleanup; }
    lie_tensorfold_path *engine=NULL;lie_error error={0};lie_status status=lie_tensorfold_path_open(&o,&engine,&error);
    if(status==LIE_OK && reactive)status=lie_tensorfold_path_enable_reactive(engine,reactive,credit,hold,&error);
    const char *text=NULL;size_t bytes=0;
    if(status==LIE_OK)status=lie_tensorfold_path_header(engine,&text,&bytes,&error);
    if(status==LIE_OK && !report(log,text,bytes))status=LIE_BACKEND_FAILED;
    for(uint32_t trial=0;status==LIE_OK && trial<trials;++trial) {
        uint32_t is_warmup=plan?cases[trial].warmup:trial<warmups;
        if(plan) { count=cases[trial].count;width=cases[trial].width;sampling=cases[trial].sampling;idle_ms=cases[trial].idle_ms; }
        if(!load_tokens(plan?cases[trial].path:sequence?paths[trial]:tokens,ids,o.context,count,&total)) { status=LIE_INVALID;break; }
        if(fprintf(log,"{\"event\":\"trial_begin\",\"trial\":%u,\"warmup\":%s,\"mode\":\"c17-embedded\",\"workload\":\"%s\"}\n",trial,is_warmup?"true":"false",plan?cases[trial].label:"single")<0) { status=LIE_BACKEND_FAILED;break; }
        status=lie_tensorfold_path_run(engine,ids,total,count,width,&sampling,drafts,&text,&bytes,&error);
        if(status==LIE_OK && !report(log,text,bytes))status=LIE_BACKEND_FAILED;
        if(status==LIE_OK)printf("Completed trial %u (%s)\n",trial,is_warmup?"warmup":"measured");
        fflush(stdout);
        if(status==LIE_OK && idle_ms && trial+1<trials) {
            struct timespec pause={idle_ms/1000,(long)(idle_ms%1000)*1000000L};
            while(nanosleep(&pause,&pause)!=0)if(errno!=EINTR) { status=LIE_BACKEND_FAILED;break; }
        }
    }
    int write_failed=fprintf(log,"{\"event\":\"complete\",\"exit_code\":%u}\n",status==LIE_OK?0:1)<0;
    if(fclose(log)!=0 || write_failed)status=LIE_BACKEND_FAILED;
    if(status!=LIE_OK)fprintf(stderr,"Complete-path benchmark failed: %s\n",error.message);
    lie_status closed=lie_tensorfold_path_close(&engine,&error);result=status==LIE_OK && closed==LIE_OK?0:1;
cleanup:
    for(uint32_t i=0;i<200;++i) { free(paths[i]);free(cases[i].label);free(cases[i].path); }
    free(ids);return result;
}
