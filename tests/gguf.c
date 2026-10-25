/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at line %d: %s\n",__LINE__,#x); exit(1); } } while (0)
typedef struct { unsigned char bytes[4096]; size_t len; } buffer;
static void put(buffer *b, uint64_t value, size_t bytes) {
    CHECK(b->len + bytes <= sizeof(b->bytes));
    for (size_t i=0; i<bytes; ++i) b->bytes[b->len++] = (unsigned char)(value>>(8*i));
}
static void string(buffer *b, const char *s) {
    size_t n=strlen(s);
    put(b,n,8);
    CHECK(b->len+n <= sizeof(b->bytes));
    memcpy(b->bytes+b->len,s,n); b->len+=n;
}
static buffer base(uint64_t tensors, uint64_t metadata) {
    buffer b = {0};
    memcpy(b.bytes,"GGUF",4); b.len=4;
    put(&b,3,4); put(&b,tensors,8); put(&b,metadata,8);
    return b;
}
static void tensor(buffer *b, const char *key, uint64_t dim, uint32_t type, uint64_t offset) {
    string(b,key); put(b,1,4); put(b,dim,8); put(b,type,4); put(b,offset,8);
}
static lie_status parse(buffer *b, uint64_t file, lie_gguf_catalog **out) {
    lie_error e = {{0}};
    return lie_gguf_catalog_parse(b->bytes,b->len,file,out,&e);
}
static void refused(buffer *b, uint64_t size) {
    lie_gguf_catalog *c=NULL;
    CHECK(parse(b,size,&c)!=LIE_OK); CHECK(c==NULL);
}
int main(void) {
    buffer b=base(1,1);
    string(&b,"general.architecture"); put(&b,8,4); string(&b,"glm5-next");
    tensor(&b,"weight",4,0,0);
    size_t header=b.len;
    uint64_t file=(b.len+31)/32*32+16;
    lie_gguf_catalog *c=NULL;
    CHECK(parse(&b,file,&c)==LIE_OK);
    CHECK(lie_gguf_catalog_info(c)->catalog_bytes==header);
    CHECK(lie_gguf_tensor_find(c,"weight")->bytes==16);
    lie_gguf_value v;
    CHECK(lie_gguf_metadata(c,"general.architecture",&v));
    CHECK(lie_gguf_string_equal(&v,"glm5-next"));
    CHECK(lie_gguf_catalog_check_identity(c,NULL)==LIE_UNSUPPORTED);
    lie_gguf_payload *payload=NULL;
    CHECK(lie_gguf_payload_open(c,&payload,NULL)==LIE_UNSUPPORTED && !payload);
    lie_gguf_catalog_close(&c); lie_gguf_catalog_close(&c);
    /* The first original split shard can carry vocabulary/metadata only. */
    buffer meta_only=base(0,1);
    string(&meta_only,"general.architecture"); put(&meta_only,8,4); string(&meta_only,"qwen35moe");
    uint64_t meta_file=(meta_only.len+31)/32*32;
    CHECK(parse(&meta_only,meta_file,&c)==LIE_OK);
    CHECK(lie_gguf_catalog_info(c)->tensor_count==0);
    CHECK(lie_gguf_catalog_info(c)->payload_bytes==0);
    CHECK(!lie_gguf_tensor_at(c,0) && !lie_gguf_tensor_find(c,"weight"));
    CHECK(lie_gguf_metadata(c,"general.architecture",&v));
    CHECK(lie_gguf_string_equal(&v,"qwen35moe"));
    lie_gguf_catalog_close(&c);
    for (size_t n=0;n<meta_only.len;++n) {
        CHECK(lie_gguf_catalog_parse(meta_only.bytes,n,meta_file,&c,NULL)!=LIE_OK);
        CHECK(!c);
    }
    refused(&meta_only,meta_file-1);
    buffer empty=base(0,0);
    CHECK(parse(&empty,32,&c)==LIE_OK);
    CHECK(!lie_gguf_tensor_at(c,0) && !lie_gguf_tensor_find(c,"weight"));
    CHECK(!lie_gguf_metadata(c,"missing",&v));
    lie_gguf_catalog_close(&c);
    buffer bad_meta=base(0,2);
    for (int i=0;i<2;++i) { string(&bad_meta,"duplicate"); put(&bad_meta,4,4); put(&bad_meta,0,4); }
    refused(&bad_meta,1024);
    bad_meta=base(0,1); string(&bad_meta,"general.alignment"); put(&bad_meta,4,4); put(&bad_meta,3,4);
    refused(&bad_meta,1024);
    bad_meta=base(0,8193); refused(&bad_meta,1024);
    char meta_path[]="gguf-metadata-fixture-XXXXXX";
    int meta_fd=mkstemp(meta_path); CHECK(meta_fd>=0);
    while (meta_only.len<meta_file) put(&meta_only,0,1);
    CHECK(write(meta_fd,meta_only.bytes,meta_only.len)==(ssize_t)meta_only.len);
    CHECK(lie_gguf_catalog_open(meta_path,&c,NULL)==LIE_OK);
    CHECK(lie_gguf_catalog_check_identity(c,NULL)==LIE_OK);
    CHECK(lie_gguf_payload_open(c,&payload,NULL)==LIE_INVALID && !payload);
    lie_gguf_catalog_close(&c);
    CHECK(close(meta_fd)==0 && unlink(meta_path)==0);
    for (size_t n=0; n<header; ++n) {
        lie_error e;
        CHECK(lie_gguf_catalog_parse(b.bytes,n,file,&c,&e)!=LIE_OK); CHECK(!c);
    }
    refused(&b,file-1);
    /* Mixed original models contain higher-bit expert tails. Metadata admission
     * must validate their extents without claiming an executable kernel. */
    buffer mixed=base(2,0);
    tensor(&mixed,"q5",256,LIE_GGUF_Q5_K,0);
    tensor(&mixed,"q6",512,LIE_GGUF_Q6_K,192);
    uint64_t mixed_size=(mixed.len+31)/32*32+192+420;
    CHECK(parse(&mixed,mixed_size,&c)==LIE_OK);
    CHECK(lie_gguf_tensor_find(c,"q5")->bytes==176);
    CHECK(lie_gguf_tensor_find(c,"q6")->bytes==420);
    lie_gguf_catalog_close(&c);
    refused(&mixed,mixed_size-1);
    mixed=base(1,0); tensor(&mixed,"q6",255,LIE_GGUF_Q6_K,0);
    refused(&mixed,1024);
    buffer x=base(UINT64_MAX,0); refused(&x,file);
    x=base(1,0); put(&x,UINT64_MAX,8); refused(&x,UINT64_MAX);
    x=base(1,0); tensor(&x,"weight",UINT64_MAX,0,0); refused(&x,UINT64_MAX);
    x=base(1,0); tensor(&x,"weight",255,10,0); refused(&x,UINT64_MAX);
    x=base(1,0); tensor(&x,"weight",256,999,0); refused(&x,UINT64_MAX);
    x=base(1,0); tensor(&x,"weight",4,0,UINT64_MAX-31); refused(&x,UINT64_MAX);
    x=base(2,0); tensor(&x,"a",32,0,0); tensor(&x,"b",4,0,32); refused(&x,1024);
    x=base(2,0); tensor(&x,"a",4,0,0); tensor(&x,"a",4,0,32); refused(&x,1024);
    x=base(1,2);
    for(int i=0;i<2;++i) { string(&x,"duplicate"); put(&x,4,4); put(&x,0,4); }
    tensor(&x,"a",4,0,0); refused(&x,1024);
    x=base(1,1); string(&x,"general.alignment"); put(&x,4,4); put(&x,3,4);
    tensor(&x,"a",4,0,0); refused(&x,1024);
    x=base(1,1); string(&x,"bad_bool"); put(&x,7,4); put(&x,2,1); refused(&x,1024);
    x=base(1,1); string(&x,"nested"); put(&x,9,4); put(&x,9,4); put(&x,0,8); refused(&x,1024);
    x=base(1,1); string(&x,"oversized"); put(&x,9,4); put(&x,8,4); put(&x,UINT64_MAX,8); refused(&x,1024);
    x=base(1,1); string(&x,"oversized"); put(&x,8,4); put(&x,LIE_GGUF_HEADER_LIMIT,8); refused(&x,UINT64_MAX);
    x=base(1,0); tensor(&x,"weight",4,0,1); refused(&x,1024);
    /* Own tiny real file: atime-safe read, fd lifetime and changed identity. */
    char path[]="gguf-fixture-XXXXXX";
    int fd=mkstemp(path); CHECK(fd>=0);
    while (b.len<file) put(&b,0,1);
    CHECK(write(fd,b.bytes,b.len)==(ssize_t)b.len);
    CHECK(lie_gguf_catalog_open(path,&c,NULL)==LIE_OK);
    CHECK(lie_gguf_catalog_check_identity(c,NULL)==LIE_OK);
    CHECK(lie_gguf_payload_open(c,&payload,NULL)==LIE_OK);
    const void *weight=NULL; size_t weight_bytes=0;
    CHECK(lie_gguf_payload_tensor(payload,"weight",&weight,&weight_bytes,NULL)==LIE_OK);
    CHECK(weight_bytes==16 && !memcmp(weight,"\0\0\0\0",4));
    CHECK(lie_gguf_payload_tensor(payload,"missing",&weight,&weight_bytes,NULL)==LIE_INVALID);
    CHECK(!weight && weight_bytes==0);
    CHECK(lie_gguf_payload_check_identity(payload,NULL)==LIE_OK);
    CHECK(write(fd,"x",1)==1);
    CHECK(lie_gguf_catalog_check_identity(c,NULL)==LIE_INVALID);
    CHECK(lie_gguf_payload_check_identity(payload,NULL)==LIE_INVALID);
    lie_gguf_catalog_close(&c); CHECK(close(fd)==0);
    CHECK(lie_gguf_payload_tensor(payload,"weight",&weight,&weight_bytes,NULL)==LIE_OK);
    CHECK(weight_bytes==16 && !memcmp(weight,"\0\0\0\0",4));
    lie_gguf_payload_close(&payload); lie_gguf_payload_close(&payload);
    char link[128]; snprintf(link,sizeof(link),"%s.link",path);
    CHECK(symlink(path,link)==0);
    CHECK(lie_gguf_catalog_open(link,&c,NULL)!=LIE_OK); CHECK(!c);
    CHECK(unlink(link)==0); CHECK(unlink(path)==0);
    printf("GGUF parser: valid catalog, all %zu truncated prefixes, malformed extents/metadata and fd identity pass\n",header);
    return 0;
}
