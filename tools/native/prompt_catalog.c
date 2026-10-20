/* SPDX-License-Identifier: MIT */
/* Bounded, flat YAML data only. No aliases, templates or executable tags. */
#include "bench_native.h"
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <yaml.h>

bool nb_prompt_key_valid(const char *key) {
  if (!key || !*key || strlen(key)>128) return false;
  for (size_t i=0;key[i];++i) {
    unsigned char c=(unsigned char)key[i];
    bool alnum=(c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9');
    if (!alnum && (!i || (c!='_'&&c!='-'&&c!='.'))) return false;
  }
  return true;
}
void nb_prompt_free(nb_prompt *prompt) {
  if (prompt) {free(prompt->text);memset(prompt,0,sizeof(*prompt));}
}
static bool default_path(char path[4096],nb_error *error) {
  ssize_t n=readlink("/proc/self/exe",path,4095);
  if(n<=0||n>=4095)return nb_fail(error,"Cannot locate the bundled prompt catalog; use --prompt-catalog");
  path[n]=0;char *slash=strrchr(path,'/');
  if(!slash)return nb_fail(error,"Invalid executable path for prompt catalog");
  static const char suffix[]="/bench-data/prompts.yaml";
  size_t prefix=(size_t)(slash-path);
  if(prefix+sizeof(suffix)>4096)return nb_fail(error,"Prompt catalog path is too long");
  memcpy(path+prefix,suffix,sizeof(suffix));return true;
}
static bool stable(const struct stat *a,const struct stat *b) {
  return a->st_dev==b->st_dev&&a->st_ino==b->st_ino&&a->st_size==b->st_size&&
    a->st_mtim.tv_sec==b->st_mtim.tv_sec&&a->st_mtim.tv_nsec==b->st_mtim.tv_nsec&&
    a->st_ctim.tv_sec==b->st_ctim.tv_sec&&a->st_ctim.tv_nsec==b->st_ctim.tv_nsec;
}
typedef struct {yaml_parser_t parser;yaml_event_t event;bool ready;} cursor;
static bool next(cursor *c,yaml_event_type_t expected,nb_error *error) {
  if(c->ready){yaml_event_delete(&c->event);c->ready=false;}
  if(!yaml_parser_parse(&c->parser,&c->event))
    return nb_fail(error,"Invalid prompt YAML");
  c->ready=true;
  if(expected!=YAML_NO_EVENT&&c->event.type!=expected)
    return nb_fail(error,"Prompt catalog must be one flat YAML mapping of strings");
  return true;
}
static bool scalar(cursor *c,bool key,nb_error *error) {
  yaml_event_t *v=&c->event;
  if(v->type!=YAML_SCALAR_EVENT||v->data.scalar.anchor||
     (v->data.scalar.tag&&strcmp((char *)v->data.scalar.tag,YAML_STR_TAG))||
     !v->data.scalar.length||v->data.scalar.length>NB_PROMPT_CATALOG_LIMIT||
     memchr(v->data.scalar.value,0,v->data.scalar.length))
    return nb_fail(error,"Prompt keys and values must be nonempty text scalars without anchors or custom tags");
  const char *text=(const char *)v->data.scalar.value;
  if(key&&!nb_prompt_key_valid(text))return nb_fail(error,"Invalid prompt catalog key");
  if(!key&&strspn(text," \r\n\t\v\f")==v->data.scalar.length)
    return nb_fail(error,"Prompt text cannot contain only whitespace");
  return true;
}
bool nb_prompt_load(const char *path,const char *key,nb_prompt *out,nb_error *error) {
  if(!out||out->text||!nb_prompt_key_valid(key))return nb_fail(error,"Invalid prompt key or destination");
  nb_prompt result={0};char *data=NULL;int fd=-1;bool ok=false,initialized=false;
  cursor c={0};struct stat before,after;
  if(path){if(!*path||strlen(path)>=sizeof(result.path)){nb_fail(error,"Invalid prompt catalog path");goto done;}
    memcpy(result.path,path,strlen(path)+1);
  }else if(!default_path(result.path,error))goto done;
  fd=open(result.path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
  if(fd<0){nb_fail(error,"Cannot open prompt catalog");goto done;}
  if(fstat(fd,&before)||!S_ISREG(before.st_mode)||before.st_size<=0||before.st_size>NB_PROMPT_CATALOG_LIMIT){
    nb_fail(error,"Prompt catalog must be a regular file of at most 1 MiB");goto done;}
  size_t bytes=(size_t)before.st_size,at=0;data=malloc(bytes+1);
  if(!data){nb_fail(error,"Cannot allocate prompt catalog");goto done;}
  while(at<bytes){ssize_t n=read(fd,data+at,bytes-at);if(n<0&&errno==EINTR)continue;
    if(n<=0){nb_fail(error,"Cannot read complete prompt catalog");goto done;}at+=(size_t)n;}
  if(fstat(fd,&after)||!stable(&before,&after)){nb_fail(error,"Prompt catalog changed while reading");goto done;}
  data[bytes]=0;
  if(!nb_hash(data,bytes,result.catalog_sha256)){nb_fail(error,"Cannot hash prompt catalog");goto done;}
  if(!yaml_parser_initialize(&c.parser)){nb_fail(error,"Cannot initialize prompt YAML parser");goto done;}
  initialized=true;yaml_parser_set_input_string(&c.parser,(const unsigned char *)data,bytes);
  if(!next(&c,YAML_STREAM_START_EVENT,error)||!next(&c,YAML_DOCUMENT_START_EVENT,error))goto done;
  if(c.event.data.document_start.tag_directives.start!=c.event.data.document_start.tag_directives.end){
    nb_fail(error,"Prompt catalog tag directives are not supported");goto done;}
  if(!next(&c,YAML_MAPPING_START_EVENT,error))goto done;
  if(c.event.data.mapping_start.anchor||c.event.data.mapping_start.tag){
    nb_fail(error,"Prompt catalog mapping cannot have anchors or tags");goto done;}
  char keys[NB_PROMPT_CATALOG_ENTRIES][129];size_t count=0;
  for(;;){
    if(!next(&c,YAML_NO_EVENT,error))goto done;
    if(c.event.type==YAML_MAPPING_END_EVENT)break;
    if(count==NB_PROMPT_CATALOG_ENTRIES){nb_fail(error,"Prompt catalog exceeds 512 entries");goto done;}
    if(!scalar(&c,true,error))goto done;
    const char *name=(const char *)c.event.data.scalar.value;
    for(size_t i=0;i<count;++i)if(!strcmp(keys[i],name)){nb_fail(error,"Duplicate prompt catalog key");goto done;}
    memcpy(keys[count],name,strlen(name)+1);
    bool selected=!strcmp(name,key);++count;
    if(!next(&c,YAML_SCALAR_EVENT,error)||!scalar(&c,false,error))goto done;
    if(selected){result.bytes=c.event.data.scalar.length;result.text=malloc(result.bytes+1);
      if(!result.text){nb_fail(error,"Cannot allocate selected prompt");goto done;}
      memcpy(result.text,c.event.data.scalar.value,result.bytes);result.text[result.bytes]=0;}
  }
  if(!count){nb_fail(error,"Prompt catalog cannot be empty");goto done;}
  if(!next(&c,YAML_DOCUMENT_END_EVENT,error)||!next(&c,YAML_STREAM_END_EVENT,error))goto done;
  if(!result.text){nb_fail(error,"Unknown prompt key in catalog");goto done;}
  if(!nb_hash(result.text,result.bytes,result.text_sha256)){nb_fail(error,"Cannot hash selected prompt");goto done;}
  ok=true;
done:
  if(c.ready)yaml_event_delete(&c.event);
  if(initialized)yaml_parser_delete(&c.parser);
  if(fd>=0&&close(fd)){nb_fail(error,"Cannot close prompt catalog");ok=false;}
  free(data);
  if(ok)*out=result;else nb_prompt_free(&result);
  return ok;
}
void nb_prompt_identity(json_object *identity,const char *key,const nb_prompt *prompt) {
  nb_str(identity,"prompt_type",key);nb_str(identity,"prompt_catalog",prompt->path);
  nb_str(identity,"prompt_catalog_sha256",prompt->catalog_sha256);
  nb_str(identity,"prompt_text_sha256",prompt->text_sha256);nb_num(identity,"prompt_text_bytes",(int64_t)prompt->bytes);
}
