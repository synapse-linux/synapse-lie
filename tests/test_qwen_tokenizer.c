/* SPDX-License-Identifier: MIT */
#include "lie/qwen_tokenizer.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Qwen token check failed at %d: %s (%s)\n",__LINE__,#x,e.message); return 1; } } while (0)
int main(int argc, char **argv) {
    lie_error e={{0}};
    CHECK(argc==3);
    lie_gguf_catalog *catalog=NULL;
    lie_qwen_tokenizer *t=NULL;
    CHECK(lie_gguf_catalog_open(argv[1],&catalog,&e)==LIE_OK);
    lie_status s=lie_qwen_tokenizer_open(catalog,&t,&e);
    if (strcmp(argv[2],"reject")==0) {
        CHECK(s!=LIE_OK && t==NULL);
        lie_gguf_catalog_close(&catalog);
        return 0;
    }
    CHECK(s==LIE_OK && t!=NULL);
    CHECK(lie_qwen_tokenizer_vocab_size(t)==265);
    lie_gguf_catalog_close(&catalog); /* vocabulary must own its metadata */
    int32_t ids[32]; size_t n=99;
    for (unsigned i=0;i<32;++i) ids[i]=-99;
    CHECK(lie_qwen_tokenize(t,"abc<|im_start|>abc",18,1,ids,0,&n,&e)==LIE_BUFFER_SMALL);
    CHECK(n==3 && ids[0]==-99);
    CHECK(lie_qwen_tokenize(t,"abc<|im_start|>abc",18,1,NULL,0,&n,&e)==LIE_BUFFER_SMALL);
    CHECK(n==3 && ids[0]==-99);
    CHECK(lie_qwen_tokenize(t,"abc",3,1,NULL,1,&n,&e)==LIE_INVALID && n==0);
    CHECK(lie_qwen_tokenize(t,"abc<|im_start|>abc",18,1,ids,32,&n,&e)==LIE_OK);
    CHECK(n==3 && ids[0]==257 && ids[1]==258 && ids[2]==257);
    int32_t *owned=NULL;size_t owned_count=99;
    CHECK(lie_qwen_tokenize_alloc(t,"abc<|im_start|>abc",18,1,&owned,&owned_count,&e)==LIE_OK);
    CHECK(owned && owned_count==3 && owned[0]==257 && owned[1]==258 && owned[2]==257);
    CHECK(lie_qwen_tokenize_alloc(t,"abc",3,1,&owned,&owned_count,&e)==LIE_INVALID);
    CHECK(owned && owned_count==0);
    lie_qwen_token_ids_free(&owned);lie_qwen_token_ids_free(&owned);
    CHECK(!owned);
    CHECK(lie_qwen_tokenize_alloc(t,NULL,0,1,&owned,&owned_count,&e)==LIE_OK);
    CHECK(!owned && owned_count==0);
    CHECK(lie_qwen_tokenize_alloc(t,"",32*1024*1024+1,1,&owned,&owned_count,&e)==LIE_RESOURCE_LIMIT);
    CHECK(!owned && owned_count==0);
    CHECK(lie_qwen_tokenize(t,"<think><|foo|>",14,1,ids,32,&n,&e)==LIE_OK);
    CHECK(n==2 && ids[0]==259 && ids[1]==260);
    CHECK(lie_qwen_tokenize(t,"abc<|im_start|>abc",18,0,ids,32,&n,&e)==LIE_OK);
    CHECK(n>3);
    CHECK(lie_qwen_tokenize(t,"e\xcc\x81",3,0,ids,32,&n,&e)==LIE_OK);
    CHECK(n==2 && ids[0]==195 && ids[1]==169);
    const char binary[]={'a',0,'b'};
    CHECK(lie_qwen_tokenize(t,binary,3,0,ids,32,&n,&e)==LIE_OK);
    CHECK(n==3 && ids[0]==97 && ids[1]==0 && ids[2]==98);
    CHECK(lie_qwen_tokenize(t,"\xff",1,0,ids,32,&n,&e)==LIE_OK && n==1 && ids[0]==255);
    CHECK(lie_qwen_tokenize(t,NULL,0,0,NULL,0,&n,&e)==LIE_OK && n==0);
    CHECK(lie_qwen_tokenize(t,"",32*1024*1024+1,0,NULL,0,&n,&e)==LIE_RESOURCE_LIMIT);
    char text[32]; memset(text,0x55,sizeof(text));
    CHECK(lie_qwen_token_text(t,257,text,2,&n,&e)==LIE_BUFFER_SMALL);
    CHECK(n==3 && text[0]==0x55);
    CHECK(lie_qwen_token_text(t,257,text,sizeof(text),&n,&e)==LIE_OK);
    CHECK(n==3 && !memcmp(text,"abc",3));
    CHECK(lie_qwen_token_text(t,258,text,sizeof(text),&n,&e)==LIE_OK);
    CHECK(n==12 && !memcmp(text,"<|im_start|>",12));
    CHECK(lie_qwen_token_text(t,0,text,sizeof(text),&n,&e)==LIE_OK);
    CHECK(n==1 && text[0]==0);
    CHECK(lie_qwen_token_text(t,261,text,sizeof(text),&n,&e)==LIE_OK);
    CHECK(n==1 && (unsigned char)text[0]==0xff);
    CHECK(lie_qwen_token_text(t,262,text,sizeof(text),&n,&e)==LIE_OK);
    CHECK(n==9 && !memcmp(text,"plain🙂",9));
    CHECK(lie_qwen_token_text(t,-1,text,sizeof(text),&n,&e)==LIE_INVALID && n==0);
    CHECK(lie_qwen_token_is_stop(t,259)); /* Metadata EOS overrides im_end. */
    CHECK(lie_qwen_tokenizer_eos_id(t)==259);
    CHECK(lie_qwen_tokenizer_eos_id(NULL)==-1);
    CHECK(lie_qwen_token_is_stop(t,264)); /* endoftext remains a stop token. */
    CHECK(!lie_qwen_token_is_stop(t,263));
    CHECK(!lie_qwen_token_is_stop(t,-1));
    CHECK(!lie_qwen_token_is_stop(NULL,259));
    CHECK(lie_qwen_token_is_control(t,258));
    CHECK(!lie_qwen_token_is_control(t,257));
    CHECK(!lie_qwen_token_is_control(t,-1));
    const char framed[]="<|im_start|>abc<|im_start|>abc";
    lie_prompt_span literal={12,15};
    CHECK(lie_qwen_tokenize_prompt(t,framed,27,&literal,1,0,27,NULL,0,&n,&e)==LIE_BUFFER_SMALL);
    int32_t planned[32];memset(planned,0x55,sizeof(planned));
    CHECK(n>4 && n<=32);
    CHECK(lie_qwen_tokenize_prompt(t,framed,27,&literal,1,0,27,planned,1,&n,&e)==LIE_BUFFER_SMALL);
    CHECK(planned[0]==0x55555555);
    CHECK(lie_qwen_tokenize_prompt(t,framed,27,&literal,1,0,27,planned,32,&n,&e)==LIE_OK);
    CHECK(planned[0]==258);
    for(size_t i=1;i<n;++i)CHECK(planned[i]!=258);
    literal=(lie_prompt_span){26,2};
    CHECK(lie_qwen_tokenize_prompt(t,framed,27,&literal,1,0,27,planned,32,&n,&e)==LIE_INVALID && n==0);
    lie_qwen_tokenizer_close(&t); lie_qwen_tokenizer_close(&t);
    CHECK(lie_qwen_tokenizer_vocab_size(t)==0);
    puts("Qwen35 vocabulary, ranked BPE, specials, NFC, ownership and bounds pass");
    return 0;
}
