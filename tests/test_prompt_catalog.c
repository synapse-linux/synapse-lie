/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "bench_native.h"
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
static void check(bool ok,const char *why){if(!ok){fprintf(stderr,"prompt YAML: %s\n",why);exit(1);}}
static void save(const char *path,const void *data,size_t bytes){FILE *f=fopen(path,"wb");check(f!=NULL,"fixture open");check(fwrite(data,1,bytes,f)==bytes&&!fclose(f),"fixture write");}
static void refuse(const char *path,const char *key){nb_prompt p={0};nb_error e={{0}};check(!nb_prompt_load(path,key,&p,&e),"invalid catalog accepted");check(!p.text&&!p.bytes&&!p.path[0]&&e.message[0],"failure leaves output unchanged with diagnostic");}
int main(int argc,char **argv){
 check(argc==4,"source catalog, provenance and private directory required");char *dir=mkdtemp(argv[3]);check(dir!=NULL,"private directory");
 nb_error e={{0}};json_object *provenance=nb_read(argv[2],false,&e);check(provenance!=NULL,e.message);
 json_object *entries=nb_get(provenance,"entries");unsigned count=0;
 json_object_object_foreach(entries,key,value){
  nb_prompt explicit={0},bundled={0};check(nb_prompt_load(argv[1],key,&explicit,&e),e.message);
  check(nb_prompt_load(NULL,key,&bundled,&e),e.message);
  check(!strcmp(explicit.text_sha256,nb_string(value,"sha256"))&&explicit.bytes==(size_t)nb_number(value,"bytes"),"independent text golden");
  check(explicit.bytes==bundled.bytes&&!memcmp(explicit.text,bundled.text,explicit.bytes)&&!strcmp(explicit.catalog_sha256,bundled.catalog_sha256),"bundled catalog byte identity");
  nb_prompt_free(&explicit);nb_prompt_free(&bundled);check(!explicit.text&&!explicit.bytes,"free clears ownership");++count;
 }
 check(count==13,"all thirteen entries tested");json_object_put(provenance);
 char path[4096],link[4096];snprintf(path,sizeof(path),"%s/input.yaml",dir);snprintf(link,sizeof(link),"%s/link.yaml",dir);
 const char valid[]="custom: |-\n  hello\n  world\nliteral: '${HOME} {{passage}}'\nquoted: !!str '42'\n";
 save(path,valid,sizeof(valid)-1);nb_prompt p={0};check(nb_prompt_load(path,"custom",&p,&e),e.message);
 check(p.bytes==11&&!strcmp(p.text,"hello\nworld"),"literal scalar preserves exact text");nb_prompt_free(&p);
 check(nb_prompt_load(path,"literal",&p,&e)&&!strcmp(p.text,"${HOME} {{passage}}"),"no interpolation");nb_prompt_free(&p);
 check(nb_prompt_load(path,"quoted",&p,&e)&&!strcmp(p.text,"42"),"explicit string tag");nb_prompt_free(&p);
 const char *bad[]={"", "{}", "[]", "- custom: text\n", "custom:\n  nested: text\n", "custom: [one, two]\n",
  "custom: first\ncustom: second\n", "custom: first\n'custom': second\n", "custom: good\nx: one\nx: two\n",
  "custom: text\n---\nother: text\n", "custom: text\n---\n", "custom: [\n", "custom: ''\n", "custom: '   '\n",
  "custom: !!int 42\n", "custom: !include /etc/passwd\n", "custom: &a text\ncopy: *a\n", "&a {custom: text}\n",
  "custom: text\nother: !bad ignored\n", "custom: \"\\0\"\n", "bad/key: text\n", "%TAG !e! tag:example.org,2026:\n---\ncustom: text\n"};
 for(size_t i=0;i<sizeof(bad)/sizeof(*bad);++i){save(path,bad[i],strlen(bad[i]));refuse(path,"custom");}
 const unsigned char invalid_utf8[]={'x',':',' ',0xff,'\n'};save(path,invalid_utf8,sizeof(invalid_utf8));refuse(path,"x");
 save(path,valid,sizeof(valid)-1);refuse(path,"missing");refuse(path,"");refuse(path,"bad/key");
 check(symlink(path,link)==0,"symlink fixture");refuse(link,"custom");check(!unlink(link),"unlink fixture symlink");
 check(!mkfifo(link,0600),"FIFO fixture");refuse(link,"custom");check(!unlink(link),"unlink FIFO");refuse(dir,"custom");
 int fd=open(path,O_WRONLY|O_TRUNC);check(fd>=0&&!ftruncate(fd,NB_PROMPT_CATALOG_LIMIT+1)&&!close(fd),"oversized sparse fixture");refuse(path,"custom");
 FILE *many=fopen(path,"wb");check(many!=NULL,"entry limit fixture");
 for(unsigned i=0;i<512;++i)check(fprintf(many,"k%u: value\n",i)>0,"entry write");
 check(!fclose(many),"close entry fixture");check(nb_prompt_load(path,"k511",&p,&e),e.message);nb_prompt_free(&p);
 many=fopen(path,"ab");check(many&&fputs("k512: value\n",many)>=0&&!fclose(many),"extra entry");refuse(path,"k0");
 char huge_key[130];memset(huge_key,'a',129);huge_key[129]=0;refuse(path,huge_key);
 check(!unlink(path),"remove fixture");refuse(path,"custom");
 puts("YAML catalog: thirteen golden entries, literal text, bounded strict parsing and file refusals passed; NOT-INFERENCE.");return 0;
}
