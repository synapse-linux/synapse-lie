/* SPDX-License-Identifier: MIT */
/* Two CLI compositions, one common-core service. Functional NOT-INFERENCE. */
#include "bench_native.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
static void require(bool ok,const char *why) {if(!ok) {fprintf(stderr,"execution bench: %s\n",why);exit(1);}}
static int run(char **args,const char *log) {
    pid_t pid=fork();require(pid>=0,"fork");
    if(!pid) {
        int fd=open(log,O_CREAT|O_EXCL|O_WRONLY,0600);
        if(fd<0 || dup2(fd,1)<0 || dup2(fd,2)<0)_exit(125);
        close(fd);setenv("PATH","/no-external-streaming-helper",1);execv(args[0],args);_exit(126);
    }
    uint64_t deadline=nb_now()+UINT64_C(15000000000);int status=0;
    for(;;) {
        pid_t done=waitpid(pid,&status,WNOHANG);if(done==pid)break;
        require(done==0 || (done<0 && errno==EINTR),"waitpid");
        if(nb_now()>deadline) {kill(pid,SIGKILL);while(waitpid(pid,&status,0)<0 && errno==EINTR){}require(false,"owned CLI child deadline");}
        struct timespec t={0,1000000};nanosleep(&t,NULL);
    }
    return WIFEXITED(status)?WEXITSTATUS(status):128;
}
static json_object *event(json_object *rows,const char *name) {
    for(size_t i=0;i<json_object_array_length(rows);++i) {
        json_object *row=json_object_array_get_idx(rows,i);if(!strcmp(nb_string(row,"event"),name))return row;
    }
    require(false,name);return NULL;
}
int main(int argc,char **argv) {
    require(argc==3,"binary and owned output template");char dir[4096];
    require(strlen(argv[2])<sizeof(dir),"template bound");strcpy(dir,argv[2]);require(mkdtemp(dir)!=NULL,"mkdtemp");
    char prompt[4096];require(snprintf(prompt,sizeof(prompt),"%s/literal.txt",dir)<(int)sizeof(prompt),"prompt path");
    int fd=open(prompt,O_CREAT|O_EXCL|O_WRONLY,0600);require(fd>=0 && write(fd,"normal",6)==6 && close(fd)==0,"literal prompt");
    json_object *baseline=NULL;
    for(unsigned mode=0;mode<2;++mode) {
        char output[4096],log[4096];
        require(snprintf(output,sizeof(output),"%s/%s.jsonl",dir,mode?"stream":"resident")<(int)sizeof(output),"output path");
        require(snprintf(log,sizeof(log),"%s/%s.log",dir,mode?"stream":"resident")<(int)sizeof(log),"log path");
        char *args[48]={argv[1],"--suite","core","--model",":fixture:","--prompt-file",prompt,"--output",output,
            "--context","128","--prefill-chunk","4","--prefill-capacity","8","--users","2","--tg","3",
            "--warmups","0","--repetitions","1","--kv-cache-ram-mb","0",NULL};
        if(mode) {args[25]="--ssd-streaming";args[26]="--ssd-streaming-cache-experts";args[27]="2";args[28]="--ssd-streaming-cold";args[29]=NULL;}
        require(run(args,log)==0,log);nb_error e={0};json_object *rows=nb_read(output,true,&e);require(rows!=NULL,e.message);
        json_object *view=nb_get(event(rows,"core_ready"),"expert_stream");
        require(view && !strcmp(nb_string(view,"owner"),"core"),"shared core ownership");
        require(json_object_get_boolean(nb_get(view,"available"))==(mode!=0),"explicit availability");
        require(!strcmp(nb_string(nb_get(view,"additional_ram"),"implementation"),"NOT_IMPLEMENTED"),"additional RAM status");
        if(!mode) {
            require(nb_get(view,"read_bytes")==NULL,"unsupported service does not invent zero work");baseline=rows;
        } else {
            require(nb_number(view,"read_bytes")==0,"cold admission performs no source payload reads");
            view=nb_get(event(rows,"expert_stream_summary"),"expert_stream");
            require(nb_number(view,"read_bytes")>0 && nb_number(view,"transfer_bytes")>0 && nb_number(view,"evictions")>0,"actual bounded file transport");
            json_object *phases=nb_get(view,"phases");
            require(nb_number(nb_get(phases,"prefill"),"finished")==4 && nb_number(nb_get(phases,"decode"),"finished")>0,"prefill/decode regions");
            unsigned compared=0;
            for(size_t i=0;i<json_object_array_length(rows);++i) {
                json_object *row=json_object_array_get_idx(rows,i);if(strcmp(nb_string(row,"event"),"job"))continue;
                json_object *reference=NULL;
                for(size_t j=0;j<json_object_array_length(baseline);++j) {
                    json_object *candidate=json_object_array_get_idx(baseline,j);
                    if(!strcmp(nb_string(candidate,"event"),"job") && nb_number(candidate,"user")==nb_number(row,"user"))reference=candidate;
                }
                require(reference && json_object_equal(nb_get(reference,"output_ids"),nb_get(row,"output_ids")),"unchanged deterministic fixture outputs");
                require(nb_number(row,"prefill_chunk")==4 && nb_number(row,"prefill_capacity")==8 && nb_number(row,"prompt_tokens")==6,
                    "no chunk/context/prompt substitution");++compared;
            }
            require(compared==2,"two common-core clients");json_object_put(rows);
        }
    }
    json_object_put(baseline);printf("Artifacts: %s\n",dir);
    puts("PASS: resident/stream CLI shared-core parity and actual file transport (NOT-INFERENCE)");return 0;
}
