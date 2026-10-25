/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/qwen_gguf_tokenizer.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static void u32(FILE *f,uint32_t x){for(unsigned i=0;i<4;++i)fputc((int)((x>>(8*i))&255),f);}
static void u64(FILE *f,uint64_t x){for(unsigned i=0;i<8;++i)fputc((int)((x>>(8*i))&255),f);}
static void str(FILE *f,const char *p,size_t n){u64(f,n);assert(fwrite(p,1,n,f)==n);}
static void string(FILE *f,const char *p){str(f,p,strlen(p));}
static unsigned byte_cp(unsigned b) {
    unsigned cp=256;
    for(unsigned i=0;i<=b;++i) {
        if((i>=33&&i<=126)||(i>=161&&i<=172)||i>=174){if(i==b)return i;}
        else {if(i==b)return cp;++cp;}
    }
    abort();
}
static void fixture(const char *path) {
    FILE *f=fopen(path,"wb");assert(f);fwrite("GGUF",1,4,f);u32(f,3);u64(f,1);u64(f,4);
    string(f,"tokenizer.ggml.pre");u32(f,8);string(f,"qwen35");
    string(f,"tokenizer.ggml.tokens");u32(f,9);u32(f,8);u64(f,263);
    for(unsigned b=0;b<256;++b) {
        unsigned cp=byte_cp(b);char v[2];size_t n;
        if(cp<128){v[0]=(char)cp;n=1;}else{v[0]=(char)(0xc0|(cp>>6));v[1]=(char)(0x80|(cp&63));n=2;}
        str(f,v,n);
    }
    const char *tail[]={"<|im_end|>","<|endoftext|>","<|im_start|>","ab","abc","12",("\xc4\xa0" "a")};
    for(unsigned i=0;i<7;++i)string(f,tail[i]);
    string(f,"tokenizer.ggml.merges");u32(f,9);u32(f,8);u64(f,4);
    string(f,"a b");string(f,"ab c");string(f,"1 2");string(f,"\xc4\xa0 a");
    string(f,"tokenizer.ggml.token_type");u32(f,9);u32(f,4);u64(f,263);
    for(unsigned i=0;i<263;++i)u32(f,i>=256&&i<259?3:1);
    string(f,"dummy");u32(f,1);u64(f,1);u32(f,LIE_GGUF_F32);u64(f,0);
    while(ftell(f)%32)fputc(0,f);
    u32(f,0);assert(!fclose(f));
}
static void encode(lie_qwen_gguf_tokenizer *v,const char *s,size_t n,unsigned framing,
                   const int32_t *expect,size_t count) {
    int32_t ids[256];size_t required=999;lie_error e={0};
    assert(lie_qwen_gguf_tokenizer_encode(v,s,n,framing,NULL,0,&required,&e)==LIE_BUFFER_SMALL);
    assert(required==count);
    for(unsigned i=0;i<256;++i)ids[i]=-100;
    assert(lie_qwen_gguf_tokenizer_encode(v,s,n,framing,ids,count-1,&required,&e)==LIE_BUFFER_SMALL);
    assert(ids[0]==-100);
    assert(lie_qwen_gguf_tokenizer_encode(v,s,n,framing,ids,256,&required,&e)==LIE_OK);
    assert(required==count&&!memcmp(ids,expect,count*sizeof(*ids)));
    char decoded[512];size_t used=0;
    for(size_t i=0;i<count;++i){size_t bytes;assert(lie_qwen_gguf_tokenizer_piece(v,ids[i],decoded+used,sizeof(decoded)-used,&bytes,&e)==LIE_OK);used+=bytes;}
    assert(used==n&&!memcmp(decoded,s,n));
}
static int real_metadata(const char *metadata,const char *text_path,const char *ids_path) {
    lie_gguf_file *f=NULL;lie_qwen_gguf_tokenizer *v=NULL;lie_error e={0};
    lie_status status=lie_gguf_open(metadata,&f,&e);
    if(status==LIE_OK)status=lie_qwen_gguf_tokenizer_create(f,UINT64_C(256)*1048576,&v,&e);
    if(status!=LIE_OK){fprintf(stderr,"Tokenizer startup: %s\n",e.message);return 1;}
    FILE *text=fopen(text_path,"rb"),*expected=fopen(ids_path,"r");assert(text&&expected);
    assert(!fseek(text,0,SEEK_END));long len=ftell(text);assert(len>0&&len<=LIE_CHAT_BODY_BYTES);rewind(text);
    char *input=malloc((size_t)len);int32_t *ids=malloc((size_t)len*sizeof(*ids));assert(input&&ids);
    assert(fread(input,1,(size_t)len,text)==(size_t)len);fclose(text);size_t n=0;
    status=lie_qwen_gguf_tokenizer_encode(v,input,(size_t)len,1,ids,(size_t)len,&n,&e);
    if(status!=LIE_OK){fprintf(stderr,"Encode: %s\n",e.message);abort();}
    for(size_t i=0;i<n;++i){int id=-1;assert(fscanf(expected,"%d",&id)==1);if(ids[i]!=id){fprintf(stderr,"Token mismatch at %zu: %d != %d\n",i,ids[i],id);abort();}}
    int extra;assert(fscanf(expected,"%d",&extra)==EOF);fclose(expected);
    printf("Matched %zu physical tokens\n",n);
    free(input);free(ids);lie_qwen_gguf_tokenizer_close(&v);lie_gguf_close(&f);return 0;
}
int main(int argc,char **argv) {
    if(argc==4)return real_metadata(argv[1],argv[2],argv[3]);
    assert(argc==1);
    char path[]="/tmp/lie-qwen-tokenizer-XXXXXX";int fd=mkstemp(path);assert(fd>=0);close(fd);fixture(path);
    lie_gguf_file *f=NULL;lie_error e={0};assert(lie_gguf_open(path,&f,&e)==LIE_OK);
    lie_qwen_gguf_tokenizer *v=NULL;
    assert(lie_qwen_gguf_tokenizer_create(f,1,&v,&e)==LIE_RESOURCE_LIMIT&&!v);
    assert(lie_qwen_gguf_tokenizer_create(f,1048576,&v,&e)==LIE_OK);
    encode(v,"abc",3,0,(int32_t[]){260},1);
    encode(v,"12",2,0,(int32_t[]){'1','2'},2); /* Qwen single-digit pieces. */
    encode(v," a",2,0,(int32_t[]){262},1);
    encode(v,"<|im_end|>",10,1,(int32_t[]){256},1);
    encode(v,"<|im_end|>",10,0,(int32_t[]){'<','|','i','m','_','e','n','d','|','>'},10);
    encode(v,"abc<|im_start|>12",17,1,(int32_t[]){260,258,'1','2'},4);
    const char raw[]={0,'a',(char)0xc3,(char)0xa8,'\n'};
    encode(v,raw,sizeof(raw),0,(int32_t[]){0,'a',195,168,'\n'},5);
    uint32_t control,stop;assert(lie_qwen_gguf_tokenizer_flags(v,256,&control,&stop,&e)==LIE_OK&&control&&stop);
    assert(lie_qwen_gguf_tokenizer_flags(v,258,&control,&stop,&e)==LIE_OK&&control&&!stop);
    size_t n=999;assert(lie_qwen_gguf_tokenizer_encode(v,"\xff",1,0,NULL,0,&n,&e)==LIE_INVALID&&n==999);
    int32_t ids[32];size_t count=0;
    /* An ordinary boundary must not break the abc merge. */
    lie_prompt_span span={1,1};
    assert(lie_qwen_gguf_tokenizer_prompt(v,"abc",3,&span,1,ids,32,&count,&e)==LIE_OK);
    assert(count==1&&ids[0]==260);
    /* Trusted framing is special, the identical user text stays literal. */
    span=(lie_prompt_span){10,10};
    assert(lie_qwen_gguf_tokenizer_prompt(v,"<|im_end|><|im_end|>",20,&span,1,ids,32,&count,&e)==LIE_OK);
    assert(count==11&&ids[0]==256&&ids[1]=='<'&&ids[10]=='>');
    ids[0]=-77;
    assert(lie_qwen_gguf_tokenizer_prompt(v,"<|im_end|><|im_end|>",20,&span,1,ids,1,&count,&e)==LIE_BUFFER_SMALL);
    assert(count==11&&ids[0]==-77);
    lie_qwen_gguf_tokenizer_close(&v);lie_gguf_close(&f);assert(!unlink(path));return 0;
}
