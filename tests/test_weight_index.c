/* SPDX-License-Identifier: MIT */
/* Private synthetic files. No GPU or model inference. */
#include "lie/weights.h"
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static size_t reads,bytes_read,short_limit;
static int interrupted,change_fd=-1,change_after;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *out,size_t n,off_t at) {
    ++reads;
    if (interrupted) { --interrupted;errno=EINTR;return -1; }
    if (short_limit && n>short_limit) n=short_limit;
    ssize_t got=__real_pread(fd,out,n,at);
    if (got>0) bytes_read+=(size_t)got;
    if (change_fd>=0 && !change_after--) { assert(!ftruncate(change_fd,0));change_fd=-1; }
    return got;
}
static void write_all(int fd,const void *data,size_t bytes) {
    const char *p=data;
    while (bytes) { ssize_t n=write(fd,p,bytes);assert(n>0);p+=n;bytes-=(size_t)n; }
}
static int plain(int dir,const char *path,const char *data) {
    int fd=openat(dir,path,O_RDWR|O_CREAT|O_TRUNC|O_CLOEXEC,0600);assert(fd>=0);
    write_all(fd,data,strlen(data));return fd;
}
static int shard(int dir,const char *file,const char *name,const char *dtype,unsigned rows,unsigned cols,size_t bytes) {
    char header[1024];
    int n=snprintf(header,sizeof(header),"{\"%s\":{\"dtype\":\"%s\",\"shape\":[%u,%u],\"data_offsets\":[0,%zu]}}",name,dtype,rows,cols,bytes);
    assert(n>0 && (size_t)n<sizeof(header));
    unsigned char prefix[8];for (unsigned i=0;i<8;++i) prefix[i]=(unsigned char)((uint64_t)n>>(8*i));
    int fd=plain(dir,file,"");write_all(fd,prefix,8);write_all(fd,header,(size_t)n);
    for (size_t i=0;i<bytes;++i) { unsigned char value=(unsigned char)(i+1);write_all(fd,&value,1); }
    return fd;
}
static void index_file(int dir,const char *body) { int fd=plain(dir,"model.safetensors.index.json",body);assert(!close(fd)); }
static const char *valid="{\"metadata\":{\"total_size\":20},\"weight_map\":{\"layer.weight\":\"w.safetensors\",\"layer.scales\":\"s.safetensors\",\"layer.biases\":\"b.safetensors\"}}";
static unsigned fds(void) {
    DIR *dir=opendir("/proc/self/fd");assert(dir);unsigned count=0;
    for (struct dirent *e;(e=readdir(dir));) if (e->d_name[0]!='.') ++count;
    assert(!closedir(dir));return count;
}
static void aggregate_budget(void) {
    char path[]="index-budget-XXXXXX";assert(mkdtemp(path));
    int dir=open(path,O_RDONLY|O_DIRECTORY|O_CLOEXEC);assert(dir>=0);
    const char *map="{\"weight_map\":{\"a\":\"a.safetensors\",\"b\":\"b.safetensors\",\"c\":\"c.safetensors\",\"d\":\"d.safetensors\"}}";
    index_file(dir,map);
    char padding[4096];memset(padding,' ',sizeof(padding));
    for (unsigned i=0;i<4;++i) {
        char name[32],header[128];snprintf(name,sizeof(name),"%c.safetensors",'a'+i);
        int n=snprintf(header,sizeof(header),"{\"%c\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",'a'+i);
        unsigned char prefix[8]={0,0,64,0,0,0,0,0};
        int fd=plain(dir,name,"");write_all(fd,prefix,8);write_all(fd,header,(size_t)n);
        size_t left=LIE_WEIGHT_HEADER_LIMIT-(size_t)n;
        while (left) { size_t count=left<sizeof(padding)?left:sizeof(padding);write_all(fd,padding,count);left-=count; }
        write_all(fd,"x",1);assert(!close(fd));
    }
    size_t start=bytes_read;lie_weight_index *idx=NULL;lie_error e={0};unsigned before=fds();
    assert(lie_weight_index_open(path,&idx,&e)==LIE_RESOURCE_LIMIT && !idx && fds()==before);
    assert(bytes_read-start<=strlen(map)+LIE_WEIGHT_TOTAL_HEADER_LIMIT);
    for (unsigned i=0;i<4;++i) { char name[32];snprintf(name,sizeof(name),"%c.safetensors",'a'+i);assert(!unlinkat(dir,name,0)); }
    assert(!unlinkat(dir,"model.safetensors.index.json",0) && !close(dir) && !rmdir(path));
}
int main(void) {
    char path[]="index-fixture-XXXXXX";assert(mkdtemp(path));
    int dir=open(path,O_RDONLY|O_DIRECTORY|O_CLOEXEC);assert(dir>=0);
    int w=shard(dir,"w.safetensors","layer.weight","U32",1,4,16);
    int s=shard(dir,"s.safetensors","layer.scales","BF16",1,1,2);
    int b=shard(dir,"b.safetensors","layer.biases","BF16",1,1,2);
    index_file(dir,valid);
    lie_weight_index *idx=NULL;lie_error e={0};unsigned before=fds();
    interrupted=2;short_limit=7;
    assert(lie_weight_index_open(path,&idx,&e)==LIE_OK);short_limit=0;
    lie_weight_index_stats st=lie_weight_index_get_stats(idx);
    assert(st.shards==3 && st.tensors==3 && st.payload_bytes==20 && st.index_bytes==strlen(valid));
    assert(bytes_read==st.header_bytes+st.index_bytes);
    assert(lie_weight_index_find(idx,"layer.biases")==0 && lie_weight_index_find(idx,"missing")==SIZE_MAX);
    assert(lie_weight_index_at(idx,1)->dtype==LIE_WEIGHT_BF16 && !lie_weight_index_at(idx,3));
    unsigned char byte=0;assert(lie_weight_index_read(idx,2,2,&byte,1,&e)==LIE_OK && byte==3);
    assert(lie_weight_index_read(idx,3,0,&byte,1,&e)==LIE_INVALID);
    lie_affine4 *affine=NULL;
    assert(lie_weight_index_affine4(idx,"layer",&affine,&e)==LIE_OK);
    assert(lie_affine4_rows(affine)==1 && lie_affine4_columns(affine)==32);
    unsigned char raw[20];assert(lie_affine4_read_rows(affine,0,1,raw,sizeof(raw),&e)==LIE_OK);
    assert(raw[0]==1 && raw[15]==16 && raw[16]==1 && raw[18]==1);
    lie_affine4_close(&affine);
    assert(lie_weight_index_affine4(idx,"absent",&affine,&e)==LIE_INVALID && !affine);
    int side=plain(dir,"config.json","{\"x\":1}");assert(!close(side));
    char metadata[16]={0};size_t metadata_bytes=99;
    assert(lie_weight_index_metadata(idx,"config.json",metadata,sizeof(metadata),&metadata_bytes,&e)==LIE_OK && metadata_bytes==7 && !memcmp(metadata,"{\"x\":1}",7));
    assert(lie_weight_index_metadata(idx,"config.json",metadata,1,&metadata_bytes,&e)==LIE_BUFFER_SMALL && !metadata_bytes);
    assert(lie_weight_index_metadata(idx,"../config.json",metadata,sizeof(metadata),&metadata_bytes,&e)==LIE_INVALID);
    assert(lie_weight_index_metadata(idx,"missing.json",metadata,sizeof(metadata),&metadata_bytes,&e)==LIE_BACKEND_FAILED);
    /* Directory and shard paths may disappear; owned FDs keep the selected files. */
    char moved[128];snprintf(moved,sizeof(moved),"%s-moved",path);assert(!rename(path,moved));
    assert(lie_weight_index_read(idx,2,0,&byte,1,&e)==LIE_OK && byte==1);
    assert(lie_weight_index_metadata(idx,"config.json",metadata,sizeof(metadata),&metadata_bytes,&e)==LIE_OK);
    assert(!rename(moved,path));lie_weight_index_close(&idx);lie_weight_index_close(&idx);
    assert(fds()==before);
    const char *invalid[]={
        "{}","[]","{\"weight_map\":{}}", "{\"weight_map\":{},\"weight_map\":{}}",
        "{\"weight_map\":{\"a\":\"w.safetensors\",\"\\u0061\":\"w.safetensors\"}}",
        "{\"weight_map\":{\"layer.weight\":\"../w.safetensors\"}}",
        "{\"weight_map\":{\"layer.weight\":\"/w.safetensors\"}}",
        "{\"weight_map\":{\"layer.weight\":\"w.txt\"}}",
        "{\"metadata\":{\"total_size\":0},\"weight_map\":{\"layer.weight\":\"w.safetensors\"}}",
        "{\"weight_map\":{\"layer.weight\":\"s.safetensors\"}}",
        "{\"weight_map\":{\"absent\":\"w.safetensors\"}}",
        "{\"weight_map\":{\"layer.weight\":\"w.safetensors\",\"extra\":\"w.safetensors\"}}",
        "{\"weight_map\":{\"layer.weight\":\"w.safetensors\"},}",
        "{\"metadata\":{\"total_size\":18446744073709551616},\"weight_map\":{}}",
        "{\"metadata\":{\"total_size\":16,\"total_size\":16},\"weight_map\":{}}",
        "{\"weight_map\":{\"\\ud800\":\"w.safetensors\"}}",
        "{\"weight_map\":{\"layer.weight\":\"w.safetensors\"}} trailing"
    };
    for (size_t i=0;i<sizeof(invalid)/sizeof(*invalid);++i) {
        index_file(dir,invalid[i]);assert(lie_weight_index_open(path,&idx,&e)!=LIE_OK && !idx);assert(fds()==before);
    }
    index_file(dir,valid);
    /* Earlier shard mutation during the final shard header read must refuse. */
    change_fd=w;change_after=6;
    assert(lie_weight_index_open(path,&idx,&e)==LIE_BACKEND_FAILED && !idx);
    change_fd=-1;assert(fds()==before);
    close(w);w=shard(dir,"w.safetensors","layer.weight","U32",1,4,16);
    /* Hugging Face-style shard symlinks are allowed; duplicate physical aliases are not. */
    assert(!renameat(dir,"w.safetensors",dir,"weight-blob"));
    assert(!symlinkat("weight-blob",dir,"w.safetensors"));
    assert(lie_weight_index_open(path,&idx,&e)==LIE_OK);
    assert(!unlinkat(dir,"w.safetensors",0));assert(!symlinkat("missing",dir,"w.safetensors"));
    assert(lie_weight_index_read(idx,2,0,&byte,1,&e)==LIE_OK && byte==1);
    lie_weight_index_close(&idx);assert(!unlinkat(dir,"w.safetensors",0));
    assert(!renameat(dir,"weight-blob",dir,"w.safetensors"));
    assert(!linkat(dir,"w.safetensors",dir,"alias.safetensors",0));
    index_file(dir,"{\"weight_map\":{\"layer.weight\":\"w.safetensors\",\"other\":\"alias.safetensors\"}}");
    assert(lie_weight_index_open(path,&idx,&e)==LIE_INVALID && !idx);assert(fds()==before);
    assert(!unlinkat(dir,"alias.safetensors",0));
    int ix=plain(dir,"model.safetensors.index.json","");
    assert(!ftruncate(ix,LIE_WEIGHT_INDEX_LIMIT+1));assert(!close(ix));
    size_t calls=reads;assert(lie_weight_index_open(path,&idx,&e)==LIE_RESOURCE_LIMIT && !idx && calls==reads);
    index_file(dir,valid);ix=openat(dir,"model.safetensors.index.json",O_RDWR);assert(ix>=0);
    change_fd=ix;change_after=1;
    assert(lie_weight_index_open(path,&idx,&e)==LIE_BACKEND_FAILED && !idx);
    change_fd=-1;close(ix);
    assert(fds()==before);
    assert(!close(w) && !close(s) && !close(b));
    assert(!unlinkat(dir,"w.safetensors",0) && !unlinkat(dir,"s.safetensors",0) && !unlinkat(dir,"b.safetensors",0));
    assert(!unlinkat(dir,"config.json",0) && !unlinkat(dir,"model.safetensors.index.json",0) && !close(dir) && !rmdir(path));
    aggregate_budget();
    puts("Weight index metadata, membership, cross-shard binding and lifetimes: PASS (SYNTHETIC CPU ONLY)");
    return 0;
}
