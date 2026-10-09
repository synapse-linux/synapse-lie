/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/glm53_tokenizer.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define TEXT_LIMIT (8u * 1024u * 1024u)
static char *read_text_file(const char *path,size_t *length) {
    int fd=open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if(fd<0)goto bad;
    struct stat before,after;
    if(fstat(fd,&before) || !S_ISREG(before.st_mode) || before.st_size<0) {
        close(fd);goto bad;
    }
    if((uint64_t)before.st_size>TEXT_LIMIT) {
        close(fd);fprintf(stderr,"Tokenizer input exceeds 8 MiB\n");return NULL;
    }
    size_t size=(size_t)before.st_size;
    char *text=malloc(size+1);
    if(!text) {close(fd);goto bad;}
    size_t done=0;
    while(done<size) {
        ssize_t n=read(fd,text+done,size-done);
        if(n<0 && errno==EINTR)continue;
        if(n<=0) {free(text);close(fd);goto bad;}
        done+=(size_t)n;
    }
    char extra;
    ssize_t remaining=read(fd,&extra,1);
    int valid=remaining==0 && !fstat(fd,&after) &&
              before.st_dev==after.st_dev && before.st_ino==after.st_ino &&
              before.st_size==after.st_size &&
              before.st_mtim.tv_sec==after.st_mtim.tv_sec &&
              before.st_mtim.tv_nsec==after.st_mtim.tv_nsec &&
              before.st_ctim.tv_sec==after.st_ctim.tv_sec &&
              before.st_ctim.tv_nsec==after.st_ctim.tv_nsec;
    if(close(fd))valid=0;
    if(!valid) {free(text);goto bad;}
    text[size]=0;*length=size;return text;
bad:
    fprintf(stderr,"Cannot read tokenizer input file\n");
    return NULL;
}
int main(int argc, char **argv) {
    int special=argc>=4 && !strcmp(argv[2],"--special");
    int file=(argc==4 && !strcmp(argv[2],"--file")) ||
             (argc==5 && special && !strcmp(argv[3],"--file"));
    if(!((argc==3 && !special) || (argc==4 && special && !file) || file)) {
        fprintf(stderr,"Usage: synapse-lie-glm53-tokenize MODEL [--special] (TEXT | --file PATH)\n");
        return 1;
    }
    const char *text=argv[argc-1];
    char *owned=NULL;
    size_t bytes=strlen(text);
    if(file) {
        owned=read_text_file(text,&bytes);
        if(!owned)return 2;
        text=owned;
    }
    lie_error error={{0}};
    lie_gguf_catalog *catalog=NULL; lie_glm53_tokenizer *tok=NULL;
    lie_status s=lie_gguf_catalog_open(argv[1],&catalog,&error);
    if (s==LIE_OK) s=lie_glm53_tokenizer_open(catalog,&tok,&error);
    if (s==LIE_OK) s=lie_gguf_catalog_check_identity(catalog,&error);
    lie_gguf_catalog_close(&catalog);
    size_t count=0; int32_t *ids=NULL;
    if (s==LIE_OK) s=lie_glm53_tokenize(tok,text,bytes,special,NULL,0,&count,&error);
    if (s==LIE_BUFFER_SMALL) {
        ids=malloc(count*sizeof(*ids));
        s=ids ? lie_glm53_tokenize(tok,text,bytes,special,ids,count,&count,&error) : LIE_RESOURCE_LIMIT;
    }
    if (s==LIE_OK) {
        printf("{\"special\":%s,\"tokens\":[",special?"true":"false");
        for (size_t i=0; i<count; ++i) printf("%s%d",i?",":"",ids[i]);
        printf("],\"decoded_hex\":\"");
        for (size_t i=0; i<count; ++i) {
            size_t n=0;
            s=lie_glm53_token_bytes(tok,ids[i],NULL,0,&n,&error);
            unsigned char *bytes=malloc(n?n:1);
            if (!bytes) { s=LIE_RESOURCE_LIMIT; break; }
            s=lie_glm53_token_bytes(tok,ids[i],bytes,n,&n,&error);
            if (s==LIE_OK) for (size_t j=0; j<n; ++j) printf("%02x",bytes[j]);
            free(bytes); if (s!=LIE_OK) break;
        }
        printf("\",\"model_forward\":false}\n");
    }
    if (s!=LIE_OK) fprintf(stderr,"%s\n",error.message);
    free(ids); free(owned); lie_glm53_tokenizer_close(&tok); return (int)s;
}
