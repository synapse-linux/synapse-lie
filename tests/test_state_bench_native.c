/* SPDX-License-Identifier: MIT */
/* State witness client controls, no weights or model forward. */
#include "bench_native.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
static pid_t owned=-1;
static char *root;
static void cleanup(void){
  if(owned>0){(void)kill(owned,SIGKILL);while(waitpid(owned,NULL,0)<0&&errno==EINTR){}owned=-1;}
}
static void require(bool ok,const char *why){
  if(!ok){fprintf(stderr,"State benchmark fixture: %s; artifacts %s\n",why,root?root:"unavailable");exit(1);}
}
static void run(const char *binary,unsigned test){
  char input[4096],output[4096],log[4096];
  require(snprintf(input,sizeof(input),"%s/input.json",root)<(int)sizeof(input),"path bound");
  require(snprintf(output,sizeof(output),"%s/state-%u.jsonl",root,test)<(int)sizeof(output),"path bound");
  require(snprintf(log,sizeof(log),"%s/state-%u.log",root,test)<(int)sizeof(log),"path bound");
  char *args[32]={(char *)binary,"--suite","state","--model",test==2?":capture-mutates:":test==4?":eos:":":fixture:",
    "--output",output,"--tokens-file",input,"--pp",test==1?"12":"5","--chunk","4","--context","128",
    "--verify-capture",NULL};
  if(test==1){args[16]="--capture-decode";args[17]="4";args[18]=NULL;}
  if(test==3){args[16]="--verify-capture";args[17]=NULL;}
  owned=fork();require(owned>=0,"fork");
  if(!owned){int fd=open(log,O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0||dup2(fd,1)<0||dup2(fd,2)<0)_exit(126);
    close(fd);execv(binary,args);_exit(127);}
  int status=0;bool done=false;
  for(unsigned i=0;i<1500;++i){pid_t p=waitpid(owned,&status,WNOHANG);
    if(p==owned){owned=-1;done=true;break;}
    require(p==0||(p<0&&errno==EINTR),"waitpid");
    struct timespec t={0,10000000};nanosleep(&t,NULL);
  }
  require(done&&WIFEXITED(status)&&WEXITSTATUS(status)==(test==3?2:test==2?1:0),"expected child exit");
  if(test==3)return;
  FILE *f=fopen(output,"r");require(f!=NULL,"output");
  char *line=NULL;size_t capacity=0;unsigned pairs=0,mismatch=0,frontiers=0,stops=0;bool complete=false;
  while(getline(&line,&capacity,f)>=0){
    json_object *j=json_tokener_parse(line);require(j!=NULL,"JSONL parse");
    const char *event=json_object_get_string(nb_get(j,"event"));require(event!=NULL,"event");
    if(!strcmp(event,"first_frontier")){
      ++frontiers;json_object *top=nb_get(j,"top_logits");
      require(json_object_array_length(top)==8,"bounded top logits");
      for(unsigned k=0;k<8;++k){json_object *v=json_object_array_get_idx(top,k);
        bool mutated=test==2&&!strcmp(json_object_get_string(nb_get(j,"arm")),"capture_only");
        int expected=mutated?(k?256-(int)k:23):255-(int)k;
        require(json_object_get_int(nb_get(v,"token"))==expected,"independent descending logit oracle");
        json_object *terminal=nb_get(v,"is_stop");
        require(test==4?terminal&&json_object_get_boolean(terminal)==(k==0):terminal==NULL,"known versus unavailable stop identity");
      }
    }
    if(!strcmp(event,"decode_stop")){
      ++stops;require(test==4,"only EOS fixture stops");
      require(json_object_get_int(nb_get(j,"terminal_token"))==255,"observed terminal retained");
      require(json_object_get_int(nb_get(j,"result_token"))==-1,"terminal not invented from result token");
      require(json_object_get_int(nb_get(j,"step"))==7&&json_object_get_int(nb_get(j,"emitted"))==0,"zero-output stop contract");
    }
    if(!strcmp(event,"pair")){
      ++pairs;require(json_object_get_boolean(nb_get(j,"capture_only_checked")),"capture-only control performed");
      require(json_object_get_int(nb_get(j,"exact_logits_and_tokens"))==1,"exact pair");
      require(!strcmp(json_object_get_string(nb_get(j,"full_logits_sha256")),
                      json_object_get_string(nb_get(j,"capture_only_logits_sha256"))),"same full-logit witness");
      require(json_object_get_uint64(nb_get(j,"reused_tokens"))==(test==1?16:5),"exact checkpoint");
      require(json_object_get_uint64(nb_get(j,"new_tokens"))==(test==1?0:7),"exact suffix");
    }
    if(!strcmp(event,"logits_mismatch")){
      ++mismatch;require(!strcmp(json_object_get_string(nb_get(j,"arm")),"capture_only"),"mutating capture distinguished from restore");
      require(json_object_get_int(nb_get(j,"step"))==0&&json_object_get_int(nb_get(j,"different_logits"))==1,"first drift witness");
    }
    if(!strcmp(event,"complete"))complete=true;
    json_object_put(j);
  }
  free(line);require(fclose(f)==0,"close output");
  require(test==2?mismatch==1&&!complete:complete&&pairs==3&&!mismatch,"retained terminal and controls");
  require(test==2?frontiers==3:frontiers==9,"first frontier for every arm");
  require(stops==(test==4?9u:0u),"all EOS outcomes retained");
}
int main(int argc,char **argv){
  require(argc==3,"arguments");root=mkdtemp(argv[2]);require(root!=NULL,"private directory");atexit(cleanup);
  char path[4096];require(snprintf(path,sizeof(path),"%s/input.json",root)<(int)sizeof(path),"input path");
  FILE *f=fopen(path,"wx");require(f!=NULL,"create input");
  require(fputs("[0,1,2,3,4,5,6,7,8,9,10,11]\n",f)>=0&&fclose(f)==0,"write input");
  for(unsigned i=0;i<5;++i)run(argv[1],i);
  puts("State capture/restore client controls passed (NOT-INFERENCE)");return 0;
}
