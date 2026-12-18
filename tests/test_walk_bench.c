/* SPDX-License-Identifier: MIT */
/* Accounting/lifetime tests with synthetic ABI children only. No inference. */
#include "bench_native.h"
#include "lie/executor.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static char root[2400];
static unsigned runs;
static void require(bool ok,const char *why){
  if(!ok){fprintf(stderr,"Walk fixture failed: %s; retained: %s\n",why,root);exit(1);}
}
static void path(char out[2600],const char *name){
  require(snprintf(out,2600,"%s/%s",root,name)<2600,"path bound");
}
static void save(const char *name,const void *bytes,size_t n){
  char p[2600];path(p,name);FILE *f=fopen(p,"wb");require(f!=NULL,"fixture file");
  require(fwrite(bytes,1,n,f)==n&&!fclose(f),"fixture write");
}
static bool contains(const char *name,const char *text){
  char p[2600];path(p,name);FILE *f=fopen(p,"r");require(f!=NULL,"export read");
  char line[8192];bool found=false;while(fgets(line,sizeof(line),f))found=found||strstr(line,text)!=NULL;
  require(!ferror(f)&&!fclose(f),"export read completion");return found;
}
static void run(char *const argv[],int expected){
  char log[2600],name[80];snprintf(name,sizeof(name),"child-%u.log",runs++);path(log,name);
  pid_t pid=fork();require(pid>=0,"fork");
  if(!pid){
    int fd=open(log,O_WRONLY|O_CREAT|O_EXCL,0600);if(fd<0)_exit(126);
    if(dup2(fd,STDOUT_FILENO)<0||dup2(fd,STDERR_FILENO)<0)_exit(126);
    close(fd);
    setenv("PATH","/nonexistent-walk-native-only",1);
    execv(argv[0],argv);_exit(127);
  }
  int status;while(waitpid(pid,&status,0)<0)require(errno==EINTR,"wait");
  if(!WIFEXITED(status)||WEXITSTATUS(status)!=expected){
    FILE *f=fopen(log,"r");if(f){char line[1024];while(fgets(line,sizeof(line),f))fputs(line,stderr);fclose(f);}
    require(false,"actual child exit");
  }
}
static json_object *load(const char *p){
  nb_error e={0};json_object *rows=nb_read(p,true,&e);require(rows!=NULL,e.message);return rows;
}
static json_object *nth(json_object *rows,const char *kind,size_t n){
  for(size_t i=0;i<json_object_array_length(rows);++i){
    json_object *r=json_object_array_get_idx(rows,i);
    if(!strcmp(nb_string(r,"event"),kind)&&!n--)return r;
  }
  require(false,"missing event");return NULL;
}
static size_t count(json_object *rows,const char *kind){
  size_t n=0;for(size_t i=0;i<json_object_array_length(rows);++i)
    n+=!strcmp(nb_string(json_object_array_get_idx(rows,i),"event"),kind);
  return n;
}
static void interrupted_walk(char *bench,char *corpus){
  const char *name="interrupted.jsonl";
  char output[2600];path(output,name);
  char *args[]={bench,"--suite","corpus-walk","-m",":progress-timeout:",
    "--prompt-file",corpus,"--ctx-start","128","--ctx-max","128",
    "--ctx-alloc","512","--prefill-chunk","4","--gen-tokens","16","--output",output,NULL};
  pid_t pid=fork();require(pid>=0,"interrupted walk fork");
  if(!pid){execv(bench,args);_exit(127);}
  bool started=false;
  for(unsigned attempt=0;attempt<500&&!started;++attempt){
    started=access(output,F_OK)==0&&contains(name,"\"event\":\"sample_begin\"");
    if(!started){const struct timespec delay={0,10000000};nanosleep(&delay,NULL);}
  }
  require(kill(pid,SIGTERM)==0,"interrupt owned walk");
  int status;while(waitpid(pid,&status,0)<0)require(errno==EINTR,"interrupted walk wait");
  require(started&&WIFEXITED(status)&&WEXITSTATUS(status)==1,"interrupted walk exit");
  json_object *rows=load(output);
  require(count(rows,"sample")==0&&count(rows,"failed")==1&&
      !strcmp(nb_string(nth(rows,"failed",0),"error"),"Benchmark interrupted")&&
      !strcmp(nb_string(nth(rows,"failed",0),"last_error"),"prefill failed"),
      "terminal event distinguishes an interruption from a backend failure");
  json_object_put(rows);
}
static void write_rows(const char *p,json_object *rows){
  FILE *f=fopen(p,"wx");require(f!=NULL,"mutation output");
  for(size_t i=0;i<json_object_array_length(rows);++i)
    require(fputs(nb_encoded(json_object_array_get_idx(rows,i)),f)>=0&&fputc('\n',f)!=EOF,"mutation write");
  require(!fclose(f),"mutation close");
}
static void report(const char *reporter,const char *input,const char *name,int expected,const char *reference){
  char out[2600];path(out,name);
  char *args[]={(char *)reporter,(char *)input,"--output",out,NULL,NULL,NULL,NULL};
  if(reference){args[4]="--compare";args[5]=(char *)reference;}
  run(args,expected);
}
static void mutation(const char *reporter,json_object *original,unsigned which){
  json_object *rows=nb_copy(original);require(rows!=NULL,"mutation copy");
  json_object *id=json_object_array_get_idx(rows,0),*input=nth(rows,"input",1),
              *sample=nth(rows,"sample",0),*restore=nth(rows,"walk_restore",0);
  switch(which){
    case 0:nb_str(input,"physical_ids_sha256","bad");break;
    case 1:nb_num(input,"depth",0);break;
    case 2:nb_num(sample,"checkpoint_begin_monotonic_ns",nb_number(sample,"prefill_begin_monotonic_ns"));break;
    case 3:nb_num(restore,"end_monotonic_ns",INT64_MAX);break;
    case 4:nb_str(restore,"prefill_logits_sha256","bad");break;
    case 5:nb_num(restore,"retained_bytes",0);break;
    case 6:nb_num(restore,"point",2);break;
    case 7:nb_str(id,"measurement_contract","full-prefill-v1");break;
    case 8:nb_num(id,"snapshot_budget_bytes",INT64_MAX);break;
    case 9:nb_num(input,"users",2);break;
    case 10:nb_num(nth(rows,"corpus",0),"prompt_tokens",1);break;
    case 11:nb_str(nth(rows,"walk_restore",0),"event","ignored");break;
    case 12:nb_num(restore,"begin_monotonic_ns",INT64_MAX);break;
    case 13:nb_num(nth(rows,"sample",3),"rep",0);break;
    case 14:nb_num(sample,"decode_end_monotonic_ns",INT64_MIN);break;
    default:require(false,"mutation selector");
  }
  char file[2600],name[80];snprintf(name,sizeof(name),"mutation-%u.jsonl",which);path(file,name);write_rows(file,rows);
  snprintf(name,sizeof(name),"mutation-%u-report",which);report(reporter,file,name,1,NULL);json_object_put(rows);
}
static void profile_report(const char *reporter,json_object *original){
  for(unsigned variant=0;variant<4;++variant){
    json_object *rows=json_object_new_array();bool inserted=false;
    for(size_t i=0;i<json_object_array_length(original);++i){
      json_object *row=json_object_array_get_idx(original,i);
      json_object_array_add(rows,nb_copy(row));
      if(!inserted&&!strcmp(nb_string(row,"event"),"sample")){
        json_object *p=json_object_new_object(),*payload=json_object_new_object();
        nb_str(p,"event","execution_profile");
        nb_num(p,"point",nb_number(row,"point"));nb_num(p,"rep",nb_number(row,"rep")+(variant==1));
        nb_num(p,"warmup",nb_number(row,"warmup"));nb_num(p,"live_runtime",1);
        nb_str(p,"dispatch_scope","model-lifetime-through-decode-end");
        nb_str(p,"graph_scope","live-runtime-through-decode-end");
        nb_str(payload,"schema",variant==2?"invalid":"synapse-lie.qwen4exp-dispatch.v1");
        json_object_object_add(p,"execution_profile",payload);json_object_array_add(rows,p);
        if(variant==3)json_object_array_add(rows,nb_copy(p));
        inserted=true;
      }
    }
    char file[2600],name[80];snprintf(name,sizeof(name),"profile-%u.jsonl",variant);
    path(file,name);write_rows(file,rows);snprintf(name,sizeof(name),"profile-%u-report",variant);
    report(reporter,file,name,variant?1:0,NULL);json_object_put(rows);
  }
}
static void clean(const char *p){
  DIR *d=opendir(p);require(d!=NULL,"cleanup directory");struct dirent *ent;
  while((ent=readdir(d))){
    if(!strcmp(ent->d_name,".")||!strcmp(ent->d_name,".."))continue;
    char q[4096];require(snprintf(q,sizeof(q),"%s/%s",p,ent->d_name)<(int)sizeof(q),"cleanup path");
    struct stat st;require(!lstat(q,&st),"cleanup stat");
    if(S_ISDIR(st.st_mode))clean(q);else require(!unlink(q),"cleanup file");
  }
  closedir(d);require(!rmdir(p),"cleanup root");
}
int main(int argc,char **argv){
  require(argc==5,"arguments: fixture bench, reporter, private temp template, reference CLI fixture");
  require(strlen(argv[3])<sizeof(root),"template bound");strcpy(root,argv[3]);require(mkdtemp(root)!=NULL,"private directory");
  char corpus[2600],auto_out[2600],replay_out[2600],eos_out[2600],failed[2600];
  path(corpus,"corpus.txt");path(auto_out,"auto.jsonl");path(replay_out,"replay.jsonl");path(eos_out,"eos.jsonl");path(failed,"failure.jsonl");
  char text[2048];memset(text,'x',sizeof(text));save("corpus.txt",text,sizeof(text));
  interrupted_walk(argv[1],corpus);
  char modern_c1[2600],modern_c2[2600],modern_c4[2600],modern_mul[2600];
  path(modern_c1,"corpus-c1.jsonl");path(modern_c2,"corpus-c2.jsonl");
  path(modern_c4,"corpus-c4.jsonl");path(modern_mul,"corpus-mul.jsonl");
  char *c1[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--ctx-start","128","--ctx-max","384","--step-incr","128",
    "--gen-tokens","16","--ctx-alloc","512","--output",modern_c1,NULL};
  run(c1,0);
  char *c2[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--ctx-start","128","--ctx-max","384","--step-incr","128",
    "--gen-tokens","16","--ctx-alloc","512","--concurrency","2",
    "--output",modern_c2,NULL};
  run(c2,0);
  json_object *m1=load(modern_c1),*m2=load(modern_c2);
  char ids_file[2600],ids_out[2600];path(ids_file,"physical.ids");path(ids_out,"physical.jsonl");
  json_object *original_ids=nb_get(nth(m1,"corpus",0),"physical_ids");
  FILE *ids_stream=fopen(ids_file,"wx");require(ids_stream!=NULL,"physical ID file");
  for(size_t i=0;i<json_object_array_length(original_ids);++i)
    require(fprintf(ids_stream,"%d\n",json_object_get_int(json_object_array_get_idx(original_ids,i)))>0,"ID write");
  require(!fclose(ids_stream),"ID close");
  c1[3]="--prompt-ids";c1[4]=ids_file;c1[16]=ids_out;run(c1,0);
  json_object *physical=load(ids_out);
  require(nb_same(nth(physical,"corpus",0),nth(m1,"corpus",0),"physical_ids")&&
          !strcmp(nb_string(nth(physical,"corpus",0),"tokenization"),"explicit-token-ids")&&
          nb_same(nth(physical,"sample",0),nth(m1,"sample",0),"prefill_logits_sha256"),
          "explicit IDs bypass tokenizer without changing physical frontier");
  report(argv[2],ids_out,"physical-report",0,modern_c1);json_object_put(physical);
  const char *invalid_ids[]={"-1","999999999999999999999999","1,2","1x"," ","1"};
  for(unsigned i=0;i<sizeof(invalid_ids)/sizeof(*invalid_ids);++i){
    char name[80];snprintf(name,sizeof(name),"invalid-ids-%u.txt",i);
    save(name,invalid_ids[i],strlen(invalid_ids[i]));path(ids_file,name);
    snprintf(name,sizeof(name),"invalid-ids-%u.jsonl",i);path(ids_out,name);run(c1,1);
  }
  c1[3]="--prompt-file";c1[4]=corpus;c1[16]=modern_c1;

  require(!strcmp(nb_string(json_object_array_get_idx(m1,0),"suite"),"corpus-walk")&&
          !strcmp(nb_string(json_object_array_get_idx(m2,0),"measurement_contract"),"corpus-walk-v2")&&
          count(m2,"sample")==3&&count(m2,"walk_restore")==2,"default corpus walk and C2 work");
  for(size_t i=0;i<3;++i){
    json_object *one=nth(m1,"sample",i),*two=nth(m2,"sample",i);
    require(nb_number(two,"users")==2&&nb_number(two,"prefill_tokens_per_user")==128&&
            nb_number(two,"decode_batches")==16&&nb_number(two,"decode_batch_rows")==32&&
            nb_same(one,two,"output_ids")&&nb_same(one,two,"prefill_logits_sha256"),
            "real C2 ready batches and matching per-user frontiers");
  }
  report(argv[2],modern_c1,"corpus-c1-report",0,NULL);
  report(argv[2],modern_c2,"corpus-c2-report",0,NULL);
  char explicit_c1[2600];path(explicit_c1,"corpus-explicit-c1.jsonl");
  char *explicit_args[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--ctx-start","128","--ctx-max","384","--step-incr","128",
    "--gen-tokens","16","--ctx-alloc","512","--suite","corpus-walk","--output",explicit_c1,NULL};
  run(explicit_args,0);report(argv[2],explicit_c1,"corpus-explicit-c1-report",0,modern_c1);
  char csv[2600],csv_jsonl[2700];path(csv,"corpus-direct.csv");
  require(snprintf(csv_jsonl,sizeof(csv_jsonl),"%s.jsonl",csv)<(int)sizeof(csv_jsonl),"derived JSONL path");
  char *csv_only[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--ctx-start","128","--ctx-max","256","--step-incr","128",
    "--gen-tokens","16","--ctx-alloc","384","--csv",csv,NULL};
  run(csv_only,0);
  json_object *csv_rows=load(csv_jsonl);
  require(contains("corpus-direct.csv","corpus-walk-v2")&&
          count(csv_rows,"sample")==2,"DS4-style direct CSV and raw sidecar");
  json_object_put(csv_rows);
  run(csv_only,1); /* The sidecar is exclusive; existing evidence is preserved. */
  c2[16]="4";c2[18]=modern_c4;run(c2,0);
  json_object *m4=load(modern_c4);
  require(nb_number(nth(m4,"sample",1),"decode_batches")==16&&
          nb_number(nth(m4,"sample",1),"decode_batch_rows")==64&&
          nb_same(nth(m4,"sample",1),nth(m2,"sample",1),"output_ids"),
          "real C4 ready batches and matching output");
  report(argv[2],modern_c4,"corpus-c4-report",0,NULL);
  json_object_put(m4);c2[16]="2";
  char serial_c8[2600];path(serial_c8,"serial-c8.jsonl");
  char *c8[]={argv[1],"-m",":serial-walk:","--suite","corpus-walk",
    "--prompt-file",corpus,"--ctx-start","384","--ctx-max","384",
    "--step-incr","384","--prefill-chunk","128","--ctx-alloc","512",
    "--concurrency","8","--gen-tokens","16","--output",serial_c8,NULL};
  run(c8,0);
  json_object *m8=load(serial_c8),*eight=nth(m8,"sample",0);
  require(count(m8,"sample")==1&&nb_number(eight,"users")==8&&
          nb_number(eight,"prefill_tokens_per_user")==384&&
          nb_number(eight,"decode_batches")==16&&nb_number(eight,"decode_batch_rows")==128&&
          nb_number(eight,"decode_single_calls")==0,
          "C8 completes eight serial three-chunk prompts before full decode batches");
  json_object_put(m8);
  char modern_eos[2600];path(modern_eos,"corpus-c2-eos.jsonl");
  c2[2]=":eos:";c2[18]=modern_eos;run(c2,0);c2[2]=":fixture:";
  json_object *eos_fixed=load(modern_eos);
  require(nb_number(nth(eos_fixed,"sample",0),"output_tokens_per_user")==16&&
          json_object_get_boolean(nb_get(nth(eos_fixed,"sample",0),"full_output_budget"))&&
          !nb_number(nth(eos_fixed,"sample",0),"stop"),"non-EOS fixed decode budget");
  report(argv[2],modern_eos,"corpus-c2-eos-report",0,NULL);
  json_object_put(eos_fixed);
  char policy_fault[2600];path(policy_fault,"corpus-c1-policy-fault.jsonl");
  c1[2]=":eos-policy-fault:";c1[16]=policy_fault;run(c1,1);
  json_object *fault=load(policy_fault);
  require(count(fault,"sample")==0&&count(fault,"complete")==0&&count(fault,"failed")==1,
          "C1 refuses an early provider stop before accepting a sample");
  json_object_put(fault);
  path(policy_fault,"corpus-c2-policy-fault.jsonl");
  c2[2]=":eos-policy-fault:";c2[18]=policy_fault;run(c2,1);c2[2]=":fixture:";
  fault=load(policy_fault);
  require(count(fault,"sample")==0&&count(fault,"complete")==0&&count(fault,"failed")==1,
          "C2 refuses an early provider stop without CSV or graphs");
  json_object_put(fault);
  char *mul[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--ctx-start","128","--ctx-max","512","--step-mul","2",
    "--gen-tokens","16","--ctx-alloc","640","--output",modern_mul,NULL};
  run(mul,0);json_object *mm=load(modern_mul);
  require(nb_number(nth(mm,"input",0),"prompt_tokens")==128&&
          nb_number(nth(mm,"input",1),"prompt_tokens")==256&&
          nb_number(nth(mm,"input",2),"prompt_tokens")==512&&
          nb_number(nth(mm,"sample",2),"prefill_tokens_per_user")==256,
          "multiplicative frontiers and actual incremental tokens");
  report(argv[2],modern_mul,"corpus-mul-report",0,NULL);
  char clamped[2600];path(clamped,"corpus-clamped.jsonl");
  mul[8]="400";mul[10]="1.5";mul[16]=clamped;run(mul,0);
  json_object *clamp_rows=load(clamped);
  require(count(clamp_rows,"input")==4&&
          nb_number(nth(clamp_rows,"input",1),"prompt_tokens")==192&&
          nb_number(nth(clamp_rows,"input",2),"prompt_tokens")==288&&
          nb_number(nth(clamp_rows,"sample",3),"prefill_tokens_per_user")==112,
          "fractional spacing and clamped final incremental prefill");
  report(argv[2],clamped,"corpus-clamped-report",0,NULL);json_object_put(clamp_rows);
  const char *invalid_factors[]={"string","boolean","above-limit"};
  for(size_t i=0;i<3;++i){
    json_object *bad=nb_copy(i==1?m2:mm),*id=json_object_array_get_idx(bad,0);
    if(i==0)nb_str(id,"step_mul","2");
    else if(i==1)json_object_object_add(id,"step_mul",json_object_new_boolean(true));
    else nb_real(id,"step_mul",(double)LIE_CONTEXT_LIMIT+1.0);
    char file[2600],name[80];snprintf(name,sizeof(name),"corpus-factor-%s.jsonl",invalid_factors[i]);
    path(file,name);write_rows(file,bad);
    snprintf(name,sizeof(name),"corpus-factor-%s-report",invalid_factors[i]);
    report(argv[2],file,name,1,NULL);json_object_put(bad);
  }
  char tiny[2600];path(tiny,"corpus-tiny.jsonl");
  char *tiny_args[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--ctx-start","1","--ctx-max","1","--gen-tokens","16","--output",tiny,NULL};
  run(tiny_args,0);report(argv[2],tiny,"corpus-tiny-report",0,NULL);
  char ref_out[2600];path(ref_out,"reference-v1.jsonl");
  char *ref_args[]={argv[4],"-m",":fixture:","--prompt-file",corpus,
    "--pp","128","--sizes","128,256,384","--tg","16","--ctx-alloc","512",
    "--output",ref_out,NULL};
  char ref_log[80];snprintf(ref_log,sizeof(ref_log),"child-%u.log",runs);
  run(ref_args,0);
  require(!contains(ref_log,"deprecated; use the default corpus-walk"),
          "v1 reference does not recommend an unsupported default");
  json_object *ref_rows=load(ref_out);
  require(!strcmp(nb_string(json_object_array_get_idx(ref_rows,0),"measurement_contract"),"ds4-walk-v1"),
          "unported reference defaults to its supported v1 contract");
  report(argv[2],ref_out,"reference-v1-report",0,NULL);json_object_put(ref_rows);
  char *ref_modern[]={argv[4],"-m",":fixture:","--prompt-file",corpus,
    "--suite","corpus-walk","--output",ref_out,NULL};run(ref_modern,2);
  require(access(ref_out,F_OK)==0,"unsupported reference request preserves existing evidence");
  char child[80];snprintf(child,sizeof(child),"child-%u.log",runs);
  char *ref_info[]={argv[4],"--build-info",NULL};run(ref_info,0);
  require(contains(child,"ds4-walk-v1")&&!contains(child,"corpus-walk-v2"),
          "reference build-info advertises only its implemented default");
  snprintf(child,sizeof(child),"child-%u.log",runs);
  char *ref_help[]={argv[4],"--help",NULL};run(ref_help,0);
  require(contains(child,"natural EOS")&&contains(child,"v2 is not implemented"),
          "reference help states EOS and pending v2 support");
  json_object *tampered=nb_copy(m2);nb_num(nth(tampered,"input",1),"users",1);
  char mutated[2600];path(mutated,"corpus-c2-mutated.jsonl");write_rows(mutated,tampered);
  report(argv[2],mutated,"corpus-c2-mutated-report",1,NULL);
  json_object_put(tampered);
  tampered=nb_copy(m2);nb_str(json_object_array_get_idx(tampered,0),"eos_policy","stop");
  path(mutated,"corpus-c2-eos-mutated.jsonl");write_rows(mutated,tampered);
  report(argv[2],mutated,"corpus-c2-eos-mutated-report",1,NULL);
  json_object_put(tampered);
  tampered=nb_copy(m2);nb_num(nth(tampered,"sample",0),"decode_batch_rows",1);
  path(mutated,"corpus-c2-batch-mutated.jsonl");write_rows(mutated,tampered);
  report(argv[2],mutated,"corpus-c2-batch-mutated-report",1,NULL);
  char invalid_new[2600];path(invalid_new,"invalid-corpus.jsonl");
  char *bad_geometry[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--ctx-start","384","--ctx-max","128","--output",invalid_new,NULL};
  run(bad_geometry,2);
  bad_geometry[6]="128";bad_geometry[8]="4096";
  bad_geometry[5]="--step-mul";bad_geometry[6]="1,5";run(bad_geometry,2);
  char *mixed[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--pp","128","--output",invalid_new,NULL};run(mixed,2);
  char *too_many[]={argv[1],"-m",":fixture:","--prompt-file",corpus,
    "--concurrency","9","--output",invalid_new,NULL};run(too_many,2);
  json_object_put(tampered);json_object_put(mm);json_object_put(m2);json_object_put(m1);
  char *args[]={argv[1],"--model",":fixture:","--suite","ds4-walk","--corpus",corpus,
    "--output",auto_out,"--pp","128","--sizes","128,256,384","--context","512",
    "--tg","16","--warmups","1","--repetitions","2","--restore","auto",NULL};
  run(args,0);args[8]=replay_out;args[22]="replay";run(args,0);
  json_object *a=load(auto_out),*b=load(replay_out);
  require(count(a,"corpus")==1&&count(a,"input")==3&&count(a,"sample")==9&&count(a,"walk_restore")==6,"complete advancing work");
  require(nb_number(nth(a,"corpus",0),"prompt_tokens")==384&&nb_number(nth(a,"corpus",0),"tokenized_source_tokens")==513,"source tokenization and used-prefix counts");
  for(size_t i=0;i<9;++i){
    json_object *x=nth(a,"sample",i),*y=nth(b,"sample",i);
    require(nb_same(x,y,"output_ids")&&nb_same(x,y,"prefill_logits_sha256")&&nb_same(x,y,"decode_logits_sha256"),"snapshot/replay exact witnesses");
    require(nb_number(x,"prefill_tokens_per_user")==128,"appended-token PP numerator");
    if(i%3<2)require(!strcmp(nb_string(x,"checkpoint_method"),"snapshot")&&!strcmp(nb_string(y,"checkpoint_method"),"replay"),"snapshot and forced replay");
  }
  report(argv[2],auto_out,"auto-report",0,replay_out);
  report(argv[2],modern_c1,"mixed-v1-v2-report",1,auto_out);
  char summary_path[2600];path(summary_path,"auto-report/summary.json");nb_error e={0};
  json_object *summary=nb_read(summary_path,false,&e);require(summary!=NULL,e.message);
  json_object *config=nb_get(nb_get(summary,"primary"),"configurations");
  require(json_object_array_length(config)==3,"native summary configurations");
  require(nb_number(nb_get(json_object_array_get_idx(config,0),"restore_seconds"),"n")==0&&
          nb_number(nb_get(json_object_array_get_idx(config,1),"restore_seconds"),"n")==2,"warmup-free restore summaries");
  json_object_put(summary);
  const char *exports[]={"summary.csv","benchmark.svg","benchmark.png"};
  for(size_t i=0;i<3;++i){char name[80],p[2600];snprintf(name,sizeof(name),"auto-report/%s",exports[i]);path(p,name);struct stat st;require(!stat(p,&st)&&st.st_size>20,"native exports without PATH/Python");}
  require(contains("auto-report/summary.csv","measurement_contract,new_prefill_tokens,checkpoint_median_s,restore_median_s")&&
          contains("auto-report/summary.csv","\"ds4-walk-v1\",128,"),"complete CSV phase accounting");
  require(contains("auto-report/benchmark.svg","Physical frontier (incremental prefill)"),"explicit advancing graph axis");
  profile_report(argv[2],a);
  for(unsigned i=0;i<15;++i)mutation(argv[2],a,i);
  json_object *scaled=nb_copy(a);nb_str(json_object_array_get_idx(scaled,0),"rope_scaling","yarn4");
  char scaled_file[2600];path(scaled_file,"scaled.jsonl");write_rows(scaled_file,scaled);json_object_put(scaled);
  report(argv[2],scaled_file,"scaled-report",0,NULL);
  report(argv[2],auto_out,"mixed-rope-report",1,scaled_file);
  args[2]=":eos:";args[8]=eos_out;run(args,0);json_object *eos=load(eos_out);
  require(nb_number(nth(eos,"sample",0),"output_tokens_per_user")==7&&!json_object_get_boolean(nb_get(nth(eos,"sample",0),"full_output_budget")),"visible natural EOS");
  report(argv[2],eos_out,"eos-report",0,NULL);json_object_put(eos);
  char limited[2600];path(limited,"snapshot-limit.jsonl");args[2]=":snapshot-limit:";args[8]=limited;args[22]="auto";run(args,0);
  json_object *limit=load(limited);require(!strcmp(nb_string(nth(limit,"sample",0),"checkpoint_method"),"replay"),"over-budget checkpoint chooses bounded replay");
  report(argv[2],limited,"snapshot-limit-report",0,NULL);json_object_put(limit);
  path(limited,"capture-failure.jsonl");args[2]=":capture-failure:";run(args,1);
  limit=load(limited);require(count(limit,"sample")==0,"checkpoint transfer error is terminal");json_object_put(limit);
  path(limited,"restore-failure.jsonl");args[2]=":restore-failure:";run(args,1);
  limit=load(limited);require(count(limit,"sample")==1,"mutating restore error has no replay/retry");json_object_put(limit);
  args[22]="replay";
  args[2]=":failure:";args[8]=failed;run(args,1);report(argv[2],failed,"failed-report",1,NULL);
  args[2]=":fixture:";args[8]=auto_out;run(args,1); /* Refuse overwrite. */
  char fresh[2600];path(fresh,"fresh.jsonl");
  char *fresh_args[]={argv[1],"--model",":fixture:","--suite","fresh","--sizes","128,256,384","--tg","16",
    "--warmups","0","--output",fresh,NULL};run(fresh_args,0);
  report(argv[2],fresh,"fresh-report",0,NULL);
  report(argv[2],auto_out,"mixed-contract-report",1,fresh);
  char invalid[2600];path(invalid,"invalid.jsonl");args[8]=invalid;
  args[12]="128,384";run(args,2);args[12]="128,256,384";
  args[14]="384";run(args,2);args[14]="512";
  char *users[]={argv[1],"--model",":fixture:","--suite","ds4-walk","--corpus",corpus,"--output",invalid,"--users","2",NULL};run(users,2);
  users[10]="1,2";run(users,2);users[9]="--depths";users[10]="0";run(users,2);
  unsigned char bad_utf8[]={0xc0,0xaf};save("bad.txt",bad_utf8,sizeof(bad_utf8));char bad[2600];path(bad,"bad.txt");args[6]=bad;
  path(invalid,"invalid-utf8.jsonl");run(args,1);
  unsigned char nul[]={0,'x'};save("nul.txt",nul,sizeof(nul));path(bad,"nul.txt");path(invalid,"invalid-nul.jsonl");run(args,1);
  char link[2600];path(link,"link.txt");require(!symlink(corpus,link),"corpus symlink");args[6]=link;path(invalid,"invalid-link.jsonl");run(args,1);
  char fifo[2600];path(fifo,"fifo");require(!mkfifo(fifo,0600),"corpus FIFO");args[6]=fifo;path(invalid,"invalid-fifo.jsonl");run(args,1);
  /* Largest admitted frontier: 511*2048 plus actual output below a 1M cap.
   * A real model is not loaded. The used physical corpus is recorded once. */
  size_t bytes=1046528u*4u;char *large=malloc(bytes);require(large!=NULL,"large corpus allocation");memset(large,'x',bytes);save("large.txt",large,bytes);free(large);
  char large_file[2600],large_out[2600];path(large_file,"large.txt");path(large_out,"large.jsonl");
  char sizes[6000];size_t at=0;for(unsigned i=1;i<=511;++i){int n=snprintf(sizes+at,sizeof(sizes)-at,"%s%u",i==1?"":",",i*2048);require(n>0&&(size_t)n<sizeof(sizes)-at,"frontier list");at+=(size_t)n;}
  char *large_args[]={argv[1],"--model",":fixture:","--suite","ds4-walk","--corpus",large_file,"--output",large_out,
    "--pp","2048","--sizes",sizes,"--context","1048576","--tg","1",NULL};run(large_args,0);
  json_object *big=load(large_out);require(count(big,"corpus")==1&&count(big,"input")==511&&count(big,"sample")==511,"1M geometry and single physical corpus");
  require(!nb_get(nth(big,"input",510),"physical_ids"),"no quadratic prefix copies");
  report(argv[2],large_out,"large-report",0,NULL);json_object_put(big);
  json_object_put(a);json_object_put(b);clean(root);
  puts("Corpus walk v2 and legacy v1 contracts passed; synthetic accounting only, NOT-INFERENCE");return 0;
}
