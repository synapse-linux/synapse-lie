/* SPDX-License-Identifier: MIT */
#include "lie/glm53_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x); return 1; } } while (0)
int main(int argc, char **argv) {
    CHECK(argc==2);
    lie_gguf_catalog *c=NULL; lie_glm53_tokenizer *t=NULL; lie_error e={{0}};
    CHECK(lie_gguf_catalog_open(argv[1],&c,&e)==LIE_OK);
    CHECK(lie_glm53_tokenizer_open(c,&t,&e)==LIE_OK);
    lie_gguf_catalog_close(&c); /* tokenizer must not borrow catalog memory */
    size_t n=999; int32_t ids[64];
    for (unsigned i=0;i<64;++i) ids[i]=-999;
    CHECK(lie_glm53_tokenize(t,"abab",4,0,ids,0,&n,&e)==LIE_BUFFER_SMALL);
    CHECK(n==2 && ids[0]==-999);
    CHECK(lie_glm53_tokenize(t,"abab",4,0,ids,64,&n,&e)==LIE_OK);
    CHECK(n==2 && ids[0]==256 && ids[1]==256);
    CHECK(lie_glm53_tokenize(t,"abc",3,0,ids,64,&n,&e)==LIE_OK);
    CHECK(n==1 && ids[0]==257);
    CHECK(lie_glm53_tokenize(t,"<stop>",6,1,ids,64,&n,&e)==LIE_OK && n==1 && ids[0]==258);
    CHECK(lie_glm53_tokenize(t,"<stop>",6,0,ids,64,&n,&e)==LIE_OK && n>1);
    uint32_t control=99;
    CHECK(lie_glm53_token_is_control(t,258,&control,&e)==LIE_OK && control==1);
    CHECK(lie_glm53_token_is_control(t,259,&control,&e)==LIE_OK && control==1);
    CHECK(lie_glm53_tokenize(t,"<frame>",7,1,ids,64,&n,&e)==LIE_OK && n==1 && ids[0]==259);
    CHECK(lie_glm53_tokenize(t,"<frame>",7,0,ids,64,&n,&e)==LIE_OK && n>1);
    CHECK(lie_glm53_token_is_control(t,257,&control,&e)==LIE_OK && control==0);
    control=99;
    CHECK(lie_glm53_token_is_control(t,-1,&control,&e)==LIE_INVALID && control==99);
    CHECK(lie_glm53_token_is_control(t,261,&control,&e)==LIE_INVALID && control==99);
    CHECK(lie_glm53_token_is_control(t,260,&control,&e)==LIE_UNSUPPORTED && control==99);
    CHECK(lie_glm53_token_is_control(t,0,NULL,&e)==LIE_INVALID);
    const char zero[]={'a',0,'b'};
    CHECK(lie_glm53_tokenize(t,zero,3,0,ids,64,&n,&e)==LIE_OK && n==3);
    unsigned char bytes[8]; size_t size=99;
    CHECK(lie_glm53_token_bytes(t,ids[1],bytes,8,&size,&e)==LIE_OK && size==1 && bytes[0]==0);
    CHECK(lie_glm53_tokenize(t,"\xff",1,0,ids,64,&n,&e)==LIE_INVALID && n==0);
    CHECK(lie_glm53_tokenize(t,"\xc0\x80",2,0,ids,64,&n,&e)==LIE_INVALID);
    CHECK(lie_glm53_tokenize(t,NULL,0,0,NULL,0,&n,&e)==LIE_OK && n==0);
    CHECK(lie_glm53_tokenize(t,"",8*1024*1024+1,0,NULL,0,&n,&e)==LIE_RESOURCE_LIMIT);
    CHECK(lie_glm53_token_bytes(t,-1,bytes,8,&n,&e)==LIE_INVALID);
    CHECK(lie_glm53_token_bytes(t,261,bytes,8,&n,&e)==LIE_INVALID);
    bytes[0]=0x55;
    CHECK(lie_glm53_token_bytes(t,257,bytes,0,&n,&e)==LIE_BUFFER_SMALL && n==3 && bytes[0]==0x55);
    lie_glm53_tokenizer_close(&t); lie_glm53_tokenizer_close(&t);
    puts("GLM tokenizer ownership, BPE order, specials, binary bytes, UTF-8 and bounds pass");
    return 0;
}
