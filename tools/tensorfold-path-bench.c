/* SPDX-License-Identifier: MIT */
#include "lie/tensorfold_path.h"
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
int main(int argc,char **argv) {
    lie_tensorfold_path_options o={.context=262144,.slots=5,.depth=6,.confidence=.6,.kv="int8"};
    lie_sampling sampling={1234,0,.95,20};const char *tokens=NULL,*output=NULL;uint32_t count=32,width=1,warmups=1,repetitions=5;int drafts=0;
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--help")) { puts("Usage: synapse-lie-bench --root PATH --model PATH --tokens FILE --output FILE [--context N --slots N --depth N --drafts on|off --concurrency N --output-tokens N --warmups N --repetitions N --temperature T --top-k K --top-p P --seed N]");return 0; }
        if(i+1==argc) { fputs("Missing option value\n",stderr);return 2; }
        const char *key=argv[i],*v=argv[++i];uint64_t n;
        if(!strcmp(key,"--root"))o.root=v;
        else if(!strcmp(key,"--model"))o.model=v;
        else if(!strcmp(key,"--tokens"))tokens=v;
        else if(!strcmp(key,"--output"))output=v;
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
            else if(!strcmp(key,"--top-k"))sampling.top_k=(uint32_t)n;
            else { fputs("Unknown option\n",stderr);return 2; }
        }
    }
    if(!o.root || !o.model || !tokens || !output || !o.context || !o.slots || o.slots>8 || !width || width>o.slots ||
       !count || !repetitions || repetitions>100 || warmups>100 || o.depth>15 || (drafts && !o.depth))return 2;
    FILE *input=fopen(tokens,"r");if(!input) { perror("Cannot open physical token file");return 2; }
    if((uint64_t)o.context*sizeof(int32_t)>SIZE_MAX) { fclose(input);return 2; }
    int32_t *ids=malloc((size_t)o.context*sizeof(*ids));if(!ids) { fclose(input);return 2; }uint32_t total=0;char word[64];
    while(fscanf(input,"%63s",word)==1) {
        uint64_t n;if(total==o.context || !integer(word,INT32_MAX,&n)) { fclose(input);free(ids);return 2; }ids[total++]=(int32_t)n;
    }
    int bad=ferror(input);fclose(input);if(bad || !total || count>o.context-total) { free(ids);return 2; }
    FILE *log=fopen(output,"wx");if(!log) { perror("Cannot create benchmark output");free(ids);return 2; }
    lie_tensorfold_path *engine=NULL;lie_error error={0};lie_status status=lie_tensorfold_path_open(&o,&engine,&error);
    const char *text=NULL;size_t bytes=0;
    if(status==LIE_OK)status=lie_tensorfold_path_header(engine,&text,&bytes,&error);
    if(status==LIE_OK && !report(log,text,bytes))status=LIE_BACKEND_FAILED;
    for(uint32_t trial=0;status==LIE_OK && trial<warmups+repetitions;++trial) {
        if(fprintf(log,"{\"event\":\"trial_begin\",\"trial\":%u,\"warmup\":%s,\"mode\":\"c17-embedded\"}\n",trial,trial<warmups?"true":"false")<0) { status=LIE_BACKEND_FAILED;break; }
        status=lie_tensorfold_path_run(engine,ids,total,count,width,&sampling,drafts,&text,&bytes,&error);
        if(status==LIE_OK && !report(log,text,bytes))status=LIE_BACKEND_FAILED;
        if(status==LIE_OK)printf("Completed trial %u (%s)\n",trial,trial<warmups?"warmup":"measured");
        fflush(stdout);
    }
    int write_failed=fprintf(log,"{\"event\":\"complete\",\"exit_code\":%u}\n",status==LIE_OK?0:1)<0;
    if(fclose(log)!=0 || write_failed)status=LIE_BACKEND_FAILED;
    if(status!=LIE_OK)fprintf(stderr,"Complete-path benchmark failed: %s\n",error.message);
    lie_status closed=lie_tensorfold_path_close(&engine,&error);free(ids);return status==LIE_OK && closed==LIE_OK?0:1;
}
