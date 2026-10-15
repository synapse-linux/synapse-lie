/* SPDX-License-Identifier: MIT */
/* Explicit original-model functional probe; never registered as a CTest. */
#include "lie/core.h"
#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>

static uint64_t now(void) {
  struct timespec t; if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;
  return (uint64_t)t.tv_sec*1000000000u+(uint64_t)t.tv_nsec;
}
static void tick(void) {struct timespec t={0,1000000};nanosleep(&t,NULL);}
static bool state(lie_core *c,lie_core_state target,lie_core_info *i) {
  uint64_t end=now()+UINT64_C(300000000000);
  while(now()<end) {
    lie_core_snapshot(c,i);if(i->state==target)return true;
    if(i->state==LIE_FAILED&&target!=LIE_STOPPED)return false;
    tick();
  }
  return false;
}
static bool emit(FILE *f,json_object *j) {
  bool ok=fputs(json_object_to_json_string_ext(j,JSON_C_TO_STRING_PLAIN),f)>=0&&
          fputc('\n',f)!=EOF&&fflush(f)==0;json_object_put(j);return ok;
}
static json_object *ids(const int32_t *p,size_t n) {
  json_object *a=json_object_new_array();
  for(size_t k=0;k<n;++k)json_object_array_add(a,json_object_new_int(p[k]));
  return a;
}
static bool request(lie_core *c,FILE *f,const char *stage,const int32_t *input,
                    size_t count,unsigned expected_live,int32_t output[16]) {
  lie_core_request r;lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;
  r.tokens=input;r.token_count=count;r.max_tokens=16;r.eos_policy=LIE_EOS_IGNORE;
  lie_job *j=NULL;bool ok=!lie_core_submit(c,&r,&j);
  uint64_t end=now()+UINT64_C(120000000000);
  bool retired=false;
  while(ok&&!retired&&now()<end) {
    lie_flow_event event;lie_flow_status rc=lie_flow_next(lie_job_flow(j),&event);
    if(rc==LIE_FLOW_WOULD_BLOCK){tick();continue;}
    if(rc!=LIE_FLOW_OK){ok=false;break;}
    if(event.end!=LIE_FLOW_ACTIVE){ok=event.end==LIE_FLOW_COMPLETE;retired=true;}
    else {
      ok=lie_flow_release(lie_job_flow(j),event.ticket)==LIE_FLOW_OK;
      lie_flow_status credit=lie_flow_request(lie_job_flow(j),event.tokens);
      /* The producer may retire before its last borrowed chunk is released.
       * CLOSED refuses more credit; the terminal still needs to be consumed. */
      ok=ok&&(credit==LIE_FLOW_OK||credit==LIE_FLOW_CLOSED);
    }
  }
  if(j) {
    lie_job_info i;lie_job_snapshot(j,&i);size_t needed=0;
    lie_status copied=lie_job_output_tokens(j,output,16,&needed);
    ok=ok&&retired&&i.retired&&i.output_tokens==16&&
       i.live_cached_tokens==expected_live&&i.cached_tokens==expected_live&&
       i.prefill_tokens+expected_live==count&&i.cache_restore_ns==0&&
       copied==LIE_OK&&needed==16;
    json_object *row=json_object_new_object();
    json_object_object_add(row,"stage",json_object_new_string(stage));
    json_object_object_add(row,"passed",json_object_new_boolean(ok));
    json_object_object_add(row,"error",json_object_new_string(i.error));
#define FIELD(name) json_object_object_add(row,#name,json_object_new_uint64(i.name))
    FIELD(prompt_tokens);FIELD(output_tokens);FIELD(cached_tokens);
    FIELD(live_cached_tokens);FIELD(prefill_tokens);FIELD(prefill_calls);
    FIELD(prefill_ns);FIELD(decode_ns);FIELD(cache_restore_ns);
#undef FIELD
    json_object_object_add(row,"input_ids",ids(input,count));
    if(needed==16)json_object_object_add(row,"output_ids",ids(output,16));
    ok=emit(f,row)&&ok;lie_job_release(j);
  }
  return ok;
}
int main(int argc,char **argv) {
  if(argc!=4){fputs("Usage: lie-resident-capture MODEL PHYSICAL-IDS.json NEW-OUTPUT.jsonl\n",stderr);return 2;}
  json_object *a=json_object_from_file(argv[2]);
  size_t n=a&&json_object_is_type(a,json_type_array)?json_object_array_length(a):0;
  if(!n||n>2048){if(a)json_object_put(a);return 2;}
  int32_t input[4096],first[16],hot[16],cold[16],other[16];bool valid=true;
  for(size_t k=0;k<n;++k){json_object *v=json_object_array_get_idx(a,k);
    int64_t t=json_object_get_int64(v);valid=valid&&json_object_is_type(v,json_type_int)&&t>=0&&t<=INT32_MAX;
    input[k]=(int32_t)t;}
  json_object_put(a);if(!valid)return 2;
  int fd=open(argv[3],O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
  if(fd<0)return 2;
  FILE *f=fdopen(fd,"w");if(!f){close(fd);return 2;}
  lie_core_options o;lie_core_options_init(&o);o.model_path=argv[1];
  o.context=4096;o.chunk=2048;o.max_active=1;o.prefix_cache_bytes=0;
  o.cache_policy.enabled=false;
  lie_core *c=lie_core_create(&o);lie_core_info i={0};
  bool ok=c&&state(c,LIE_READY,&i);
  if(ok)ok=request(c,f,"cold-first",input,n,0,first);
  if(ok){memcpy(input+n,first,sizeof(first));
    for(size_t k=0;k<4;++k)input[n+16+k]=input[k%n];
    ok=request(c,f,"hot-continuation",input,n+20,(unsigned)n+16,hot);}
  if(ok){int32_t different[4]={0,0,0,0};
    if(input[0]==0)different[0]=1;
    ok=request(c,f,"other-conversation",different,4,0,other);}
  if(ok)ok=request(c,f,"cold-continuation",input,n+20,0,cold);
  if(c){lie_core_stop(c);ok=state(c,LIE_STOPPED,&i)&&!i.error[0]&&ok;
    if(i.state==LIE_STOPPED)lie_core_destroy(c);else ok=false;}
  json_object *end=json_object_new_object();
  json_object_object_add(end,"passed",json_object_new_boolean(ok));
  json_object_object_add(end,"quality_evaluated",json_object_new_boolean(false));
  json_object_object_add(end,"error",json_object_new_string(i.error));
  ok=emit(f,end)&&ok;if(fclose(f))ok=false;return ok?0:1;
}
