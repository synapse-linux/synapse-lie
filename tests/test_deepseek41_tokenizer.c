/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/deepseek41_tokenizer.h"
#include "deepseek41_chat.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { unsigned char *data; size_t bytes, capacity; } buffer;
static char fixture_path[64];
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"DeepSeek tokenizer check failed at %d: %s (%s)\n",__LINE__,#x,error.message); return 1; } } while (0)

static int reserve(buffer *b, size_t add) {
    if (add > SIZE_MAX - b->bytes) return 0;
    size_t need = b->bytes + add;
    if (need <= b->capacity) return 1;
    size_t cap = b->capacity ? b->capacity : 256u;
    while (cap < need) {
        if (cap > SIZE_MAX / 2u) { cap = need; break; }
        cap *= 2u;
    }
    unsigned char *grown = realloc(b->data, cap);
    if (!grown) return 0;
    b->data = grown; b->capacity = cap; return 1;
}
static int append(buffer *b, const void *p, size_t n) {
    if (!reserve(b,n)) return 0;
    if (n) memcpy(b->data+b->bytes,p,n);
    b->bytes += n; return 1;
}
static int u32(buffer *b, uint32_t v) {
    unsigned char p[4]={(unsigned char)v,(unsigned char)(v>>8),(unsigned char)(v>>16),(unsigned char)(v>>24)};
    return append(b,p,sizeof(p));
}
static int u64(buffer *b, uint64_t v) {
    unsigned char p[8]; for(unsigned i=0;i<8;++i)p[i]=(unsigned char)(v>>(8u*i));
    return append(b,p,sizeof(p));
}
static int string(buffer *b, const char *s) {
    size_t n=strlen(s); return u64(b,n)&&append(b,s,n);
}
static int visible(unsigned b) {
    return (b>=33&&b<=126)||(b>=161&&b<=172)||b>=174;
}
static size_t byte_spelling(unsigned b, unsigned char out[4]) {
    uint32_t cp=b;
    if (!visible(b)) {
        uint32_t ordinal=0;
        for(unsigned i=0;i<b;++i)if(!visible(i))++ordinal;
        cp=256u+ordinal;
    }
    if(cp<0x80u){out[0]=(unsigned char)cp;return 1;}
    if(cp<0x800u){out[0]=(unsigned char)(0xc0u|(cp>>6));out[1]=(unsigned char)(0x80u|(cp&63u));return 2;}
    if(cp<0x10000u){out[0]=(unsigned char)(0xe0u|(cp>>12));out[1]=(unsigned char)(0x80u|((cp>>6)&63u));out[2]=(unsigned char)(0x80u|(cp&63u));return 3;}
    out[0]=(unsigned char)(0xf0u|(cp>>18));out[1]=(unsigned char)(0x80u|((cp>>12)&63u));
    out[2]=(unsigned char)(0x80u|((cp>>6)&63u));out[3]=(unsigned char)(0x80u|(cp&63u));return 4;
}
static int array_strings(buffer *b, const char *key, const char *const *items, size_t count) {
    if(!string(b,key)||!u32(b,9)||!u32(b,8)||!u64(b,count))return 0;
    for(size_t i=0;i<count;++i)if(!string(b,items[i]))return 0;
    return 1;
}
static int catalog_make(const char *pre, const char *const *tokens,
        size_t token_count, const char *const *merges, size_t merge_count,
        lie_gguf_file **out, lie_error *error) {
    buffer b={0};
    int ok=append(&b,"GGUF",4)&&u32(&b,3)&&u64(&b,1)&&u64(&b,4);
    ok=ok&&string(&b,"tokenizer.ggml.model")&&u32(&b,8)&&string(&b,"gpt2");
    ok=ok&&string(&b,"tokenizer.ggml.pre")&&u32(&b,8)&&string(&b,pre);
    ok=ok&&array_strings(&b,"tokenizer.ggml.tokens",tokens,token_count);
    ok=ok&&array_strings(&b,"tokenizer.ggml.merges",merges,merge_count);
    ok=ok&&string(&b,"fixture.tensor")&&u32(&b,1)&&u64(&b,1)&&u32(&b,0)&&u64(&b,0);
    while(ok && b.bytes%32u) { unsigned char zero=0; ok=append(&b,&zero,1); }
    unsigned char payload[4]={0}; ok=ok&&append(&b,payload,sizeof(payload));
    if(!ok){free(b.data);return 0;}
    char path[]="/tmp/lie-deepseek41-tokenizer-XXXXXX";
    int fd=mkstemp(path);
    if(fd<0){free(b.data);return 0;}
    size_t written=0;
    while(written<b.bytes){ssize_t n=write(fd,b.data+written,b.bytes-written);if(n<0&&errno==EINTR)continue;if(n<=0){close(fd);unlink(path);free(b.data);return 0;}written+=(size_t)n;}
    if(close(fd)!=0){unlink(path);free(b.data);return 0;}
    lie_status status=lie_gguf_open(path,out,error);
    if(status!=LIE_OK){if(*out)lie_gguf_close(out);unlink(path);free(b.data);return 0;}
    strcpy(fixture_path,path);
    free(b.data);
    return 1;
}
static int expect_reject(const char *pre,const char *const *tokens,
        size_t token_count,const char *const *merges,size_t merge_count,
        uint32_t expected, uint64_t budget, lie_status wanted) {
    lie_error error={{0}}; lie_gguf_file *catalog=NULL;
    if(!catalog_make(pre,tokens,token_count,merges,merge_count,&catalog,&error))return 0;
    lie_deepseek41_tokenizer *tokenizer=NULL;
    lie_status status=lie_deepseek41_tokenizer_open(catalog,expected,budget,&tokenizer,&error);
    lie_deepseek41_tokenizer_close(&tokenizer);lie_gguf_close(&catalog);
    int unlinked=unlink(fixture_path)==0;fixture_path[0]=0;
    return status==wanted&&!tokenizer&&!catalog&&unlinked;
}
int main(void) {
    lie_error error={{0}};
    enum { BASE=256, AB=256, ABC=257, BOS=258, EOS=259, USER=260,
        ASSISTANT=261, THINK=262, END_THINK=263, DSML=264,
        PUNCT_NL=265, SPACE_PUNCT=266, NUM2=267, NUM3=268, NUM4=269, SYSTEM=270, VOCAB=271 };
    char storage[VOCAB][64]; const char *tokens[VOCAB]; unsigned char spell[4];
    for(unsigned i=0;i<BASE;++i){size_t n=byte_spelling(i,spell);memcpy(storage[i],spell,n);storage[i][n]=0;tokens[i]=storage[i];}
    strcpy(storage[AB],"ab");tokens[AB]=storage[AB];
    strcpy(storage[ABC],"abc");tokens[ABC]=storage[ABC];
    strcpy(storage[BOS],"<｜begin▁of▁sentence｜>");tokens[BOS]=storage[BOS];
    strcpy(storage[EOS],"<｜end▁of▁sentence｜>");tokens[EOS]=storage[EOS];
    strcpy(storage[USER],"<｜User｜>");tokens[USER]=storage[USER];
    strcpy(storage[ASSISTANT],"<｜Assistant｜>");tokens[ASSISTANT]=storage[ASSISTANT];
    strcpy(storage[THINK],"<think>");tokens[THINK]=storage[THINK];
    strcpy(storage[END_THINK],"</think>");tokens[END_THINK]=storage[END_THINK];
    strcpy(storage[DSML],"｜DSML｜");tokens[DSML]=storage[DSML];
    strcpy(storage[SYSTEM],"<｜System｜>");tokens[SYSTEM]=storage[SYSTEM];
    unsigned char nl[4],space[4];size_t nl_bytes=byte_spelling('\n',nl),space_bytes=byte_spelling(' ',space);
    memcpy(storage[PUNCT_NL],">",1);memcpy(storage[PUNCT_NL]+1,nl,nl_bytes);storage[PUNCT_NL][1+nl_bytes]=0;tokens[PUNCT_NL]=storage[PUNCT_NL];
    memcpy(storage[SPACE_PUNCT],space,space_bytes);memcpy(storage[SPACE_PUNCT]+space_bytes,"!",1);storage[SPACE_PUNCT][space_bytes+1]=0;tokens[SPACE_PUNCT]=storage[SPACE_PUNCT];
    strcpy(storage[NUM2],"12");tokens[NUM2]=storage[NUM2];
    strcpy(storage[NUM3],"123");tokens[NUM3]=storage[NUM3];
    strcpy(storage[NUM4],"1234");tokens[NUM4]=storage[NUM4];
    char merge_punct[64],merge_space[64];
    memcpy(merge_punct,"> ",2);memcpy(merge_punct+2,nl,nl_bytes);merge_punct[2+nl_bytes]=0;
    memcpy(merge_space,space,space_bytes);merge_space[space_bytes]=' ';merge_space[space_bytes+1]='!';merge_space[space_bytes+2]=0;
    const char *merges[]={"a b","ab c",merge_punct,merge_space,"1 2","12 3","123 4"};
    lie_gguf_file *catalog=NULL;
    CHECK(catalog_make("joyai-llm",tokens,VOCAB,merges,sizeof(merges)/sizeof(*merges),&catalog,&error));
    lie_deepseek41_tokenizer *tokenizer=NULL;
    CHECK(lie_deepseek41_tokenizer_open(catalog,VOCAB,1024u*1024u,&tokenizer,&error)==LIE_OK);
    lie_gguf_close(&catalog); /* Tokenizer owns all vocabulary bytes and tables. */
    CHECK(unlink(fixture_path)==0);fixture_path[0]=0;
    CHECK(lie_deepseek41_tokenizer_vocab_size(tokenizer)==VOCAB);
    CHECK(lie_deepseek41_tokenizer_special_id(tokenizer,LIE_DEEPSEEK41_TOKEN_BOS)==BOS);
    CHECK(lie_deepseek41_tokenizer_eos_id(tokenizer)==EOS&&lie_deepseek41_tokenizer_is_stop(tokenizer,EOS));
    CHECK(!lie_deepseek41_tokenizer_is_stop(tokenizer,USER));
    CHECK(lie_deepseek41_tokenizer_is_control(tokenizer,DSML)&&!lie_deepseek41_tokenizer_is_control(tokenizer,ABC));

    int32_t ids[16]; for(size_t i=0;i<16;++i)ids[i]=-99; size_t n=99;
    CHECK(lie_deepseek41_tokenize(tokenizer,"abc",3,0,NULL,0,&n,&error)==LIE_BUFFER_SMALL);
    CHECK(n==1&&ids[0]==-99);
    CHECK(lie_deepseek41_tokenize(tokenizer,"abc",3,0,ids,16,&n,&error)==LIE_OK&&n==1&&ids[0]==ABC);
    const char rendered[]="abc<｜User｜>abc";
    CHECK(lie_deepseek41_tokenize(tokenizer,rendered,sizeof(rendered)-1,1,ids,16,&n,&error)==LIE_OK);
    CHECK(n==3&&ids[0]==ABC&&ids[1]==USER&&ids[2]==ABC);
    int32_t short_ids[1]={-7};
    CHECK(lie_deepseek41_tokenize(tokenizer,rendered,sizeof(rendered)-1,1,short_ids,1,&n,&error)==LIE_BUFFER_SMALL);
    CHECK(n==3&&short_ids[0]==-7);
    const char *marker_texts[]={tokens[BOS],tokens[EOS],tokens[USER],tokens[ASSISTANT],tokens[THINK],tokens[END_THINK],tokens[DSML]};
    const int32_t marker_ids[]={BOS,EOS,USER,ASSISTANT,THINK,END_THINK,DSML};
    char all_markers[256];size_t all_marker_bytes=0;
    for(size_t i=0;i<7;++i){size_t length=strlen(marker_texts[i]);memcpy(all_markers+all_marker_bytes,marker_texts[i],length);all_marker_bytes+=length;}
    CHECK(lie_deepseek41_tokenize(tokenizer,all_markers,all_marker_bytes,1,ids,16,&n,&error)==LIE_OK&&n==7);
    for(size_t i=0;i<7;++i)CHECK(ids[i]==marker_ids[i]);
    CHECK(lie_deepseek41_tokenize(tokenizer,rendered,sizeof(rendered)-1,0,ids,16,&n,&error)==LIE_OK&&n>3);
    CHECK(lie_deepseek41_tokenize(tokenizer,">\n",2,0,ids,16,&n,&error)==LIE_OK&&n==1&&ids[0]==PUNCT_NL);
    CHECK(lie_deepseek41_tokenize(tokenizer," !",2,0,ids,16,&n,&error)==LIE_OK&&n==1&&ids[0]==SPACE_PUNCT);
    CHECK(lie_deepseek41_tokenize(tokenizer,"1234",4,0,ids,16,&n,&error)==LIE_OK&&n==2&&ids[0]==NUM3&&ids[1]=='4');
    int32_t chat[64];for(size_t i=0;i<64;++i)chat[i]=-55;
    CHECK(lie_deepseek41_tokenize_chat_prompt(tokenizer,"abc",3,"abc",3,NULL,0,&n,&error)==LIE_BUFFER_SMALL&&n==6);
    CHECK(chat[0]==-55);
    CHECK(lie_deepseek41_tokenize_chat_prompt(tokenizer,"abc",3,"abc",3,chat,5,&n,&error)==LIE_BUFFER_SMALL&&n==6);
    for(size_t i=0;i<8;++i)CHECK(chat[i]==-55);
    CHECK(lie_deepseek41_tokenize_chat_prompt(tokenizer,"abc",3,"abc",3,chat,8,&n,&error)==LIE_OK&&n==6);
    CHECK(chat[0]==BOS&&chat[1]==ABC&&chat[2]==USER&&chat[3]==ABC&&chat[4]==ASSISTANT&&chat[5]==END_THINK);
    CHECK(lie_deepseek41_tokenize_chat_prompt(tokenizer,NULL,0,NULL,0,chat,8,&n,&error)==LIE_OK&&n==4);
    CHECK(chat[0]==BOS&&chat[1]==USER&&chat[2]==ASSISTANT&&chat[3]==END_THINK);
    size_t literal_marker_bytes=strlen(tokens[USER]);
    CHECK(lie_deepseek41_tokenize_chat_prompt(tokenizer,NULL,0,tokens[USER],literal_marker_bytes,chat,64,&n,&error)==LIE_OK);
    CHECK(n==literal_marker_bytes+4&&chat[0]==BOS&&chat[1]==USER&&chat[n-2]==ASSISTANT&&chat[n-1]==END_THINK);
    for(size_t i=2;i+2<n;++i)CHECK(chat[i]>=0&&chat[i]<256);
    CHECK(lie_deepseek41_tokenize_chat_prompt(tokenizer,"x",LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES+1u,NULL,0,chat,64,&n,&error)==LIE_RESOURCE_LIMIT&&n==0);
    CHECK(lie_deepseek41_tokenize_chat_prompt(tokenizer,NULL,1,NULL,0,chat,8,&n,&error)==LIE_INVALID&&n==0);
    int32_t message[64];for(size_t i=0;i<64;++i)message[i]=-77;
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_SYSTEM,"abc",3,message,64,&n,&error)==LIE_OK&&n==1&&message[0]==ABC);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_DEVELOPER,"abc",3,message,64,&n,&error)==LIE_OK&&n==1&&message[0]==ABC);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_USER,"abc",3,message,64,&n,&error)==LIE_OK&&n==2&&message[0]==USER&&message[1]==ABC);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_ASSISTANT,"abc",3,message,64,&n,&error)==LIE_OK&&n==3&&message[0]==ASSISTANT&&message[1]==END_THINK&&message[2]==ABC);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_ASSISTANT,"<think>abc",10,message,64,&n,&error)==LIE_OK&&n==9&&message[0]==ASSISTANT&&message[1]!=END_THINK);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_ASSISTANT,"</think>abc",11,message,64,&n,&error)==LIE_OK&&n==10&&message[0]==ASSISTANT&&message[1]!=END_THINK);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_ASSISTANT,NULL,0,message,64,&n,&error)==LIE_OK&&n==2&&message[0]==ASSISTANT&&message[1]==END_THINK);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_TOOL,"abc",3,message,64,&n,&error)==LIE_OK&&n==8&&message[0]==USER&&message[7]==ABC);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_FUNCTION,"abc",3,message,64,&n,&error)==LIE_OK&&n==8&&message[0]==USER&&message[7]==ABC);
    for(size_t i=0;i<64;++i)message[i]=-77;
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_USER,"abc",3,message,1,&n,&error)==LIE_BUFFER_SMALL&&n==2);
    for(size_t i=0;i<64;++i)CHECK(message[i]==-77);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,(lie_deepseek41_chat_role)-1,"",0,message,64,&n,&error)==LIE_INVALID&&n==0);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,(lie_deepseek41_chat_role)99,"",0,message,64,&n,&error)==LIE_INVALID&&n==0);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_USER,NULL,1,message,64,&n,&error)==LIE_INVALID&&n==0);
    CHECK(lie_deepseek41_tokenize_chat_message(tokenizer,LIE_DEEPSEEK41_CHAT_USER,"x",LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES+1u,message,64,&n,&error)==LIE_RESOURCE_LIMIT&&n==0);
    const lie_deepseek41_chat_message messages[]={
        {LIE_DEEPSEEK41_CHAT_SYSTEM,"abc",3},
        {LIE_DEEPSEEK41_CHAT_USER,"abc",3},
        {LIE_DEEPSEEK41_CHAT_ASSISTANT,"abc",3},
        {LIE_DEEPSEEK41_CHAT_TOOL,"abc",3}
    };
    int32_t sequence[32];for(size_t i=0;i<32;++i)sequence[i]=-88;
    CHECK(lie_deepseek41_tokenize_chat_sequence(tokenizer,messages,4,1,NULL,0,&n,&error)==LIE_BUFFER_SMALL&&n==17);
    CHECK(lie_deepseek41_tokenize_chat_sequence(tokenizer,messages,4,1,sequence,16,&n,&error)==LIE_BUFFER_SMALL&&n==17);
    for(size_t i=0;i<32;++i)CHECK(sequence[i]==-88);
    CHECK(lie_deepseek41_tokenize_chat_sequence(tokenizer,messages,4,1,sequence,17,&n,&error)==LIE_OK&&n==17);
    const int32_t expected_sequence[]={BOS,ABC,USER,ABC,ASSISTANT,END_THINK,ABC,USER,'T','o','o','l',':',' ',ABC,ASSISTANT,END_THINK};
    CHECK(!memcmp(sequence,expected_sequence,sizeof(expected_sequence)));
    CHECK(lie_deepseek41_tokenize_chat_sequence(tokenizer,messages,4,0,sequence,32,&n,&error)==LIE_OK&&n==15&&sequence[14]==ABC);
    CHECK(lie_deepseek41_tokenize_chat_sequence(tokenizer,NULL,0,1,sequence,32,&n,&error)==LIE_OK&&n==3&&sequence[0]==BOS&&sequence[1]==ASSISTANT&&sequence[2]==END_THINK);
    lie_deepseek41_chat_message oversized={LIE_DEEPSEEK41_CHAT_USER,"x",LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES+1u};
    CHECK(lie_deepseek41_tokenize_chat_sequence(tokenizer,&oversized,1,0,sequence,32,&n,&error)==LIE_RESOURCE_LIMIT&&n==0);
    CHECK(lie_deepseek41_tokenize_chat_sequence(tokenizer,&oversized,LIE_DEEPSEEK41_CHAT_MAX_MESSAGES+1u,0,sequence,32,&n,&error)==LIE_RESOURCE_LIMIT&&n==0);
    CHECK(lie_deepseek41_tokenize_chat_sequence(tokenizer,messages,4,2,sequence,32,&n,&error)==LIE_INVALID&&n==0);
    const lie_chat_message turns[]={
        {LIE_CHAT_SYSTEM,"abc",3}, {LIE_CHAT_USER,"abc",3},
        {LIE_CHAT_USER,"abc",3}, {LIE_CHAT_ASSISTANT,"abc",3}, {LIE_CHAT_USER,"abc",3}
    };
    lie_chat_template request={.messages=turns,.count=sizeof(turns)/sizeof(turns[0])};
    const int32_t ds4_plain[]={BOS,SYSTEM,ABC,USER,ABC,'\n','\n',ABC,ASSISTANT,
                               END_THINK,ABC,EOS,USER,ABC,ASSISTANT,END_THINK};
    CHECK(lie_deepseek41_chat_tokens(tokenizer,&request,sequence,32,&n,&error)==LIE_OK);
    CHECK(n==sizeof(ds4_plain)/sizeof(ds4_plain[0])&&!memcmp(sequence,ds4_plain,sizeof(ds4_plain)));
    request.reasoning.mode=LIE_THINKING_ON;request.reasoning.effort=LIE_REASONING_MEDIUM;
    CHECK(lie_deepseek41_chat_tokens(tokenizer,&request,sequence,32,&n,&error)==LIE_OK);
    CHECK(n==sizeof(ds4_plain)/sizeof(ds4_plain[0])&&!memcmp(sequence,ds4_plain,(n-1u)*sizeof(*sequence)));
    CHECK(sequence[n-1u]==THINK);
    request.reasoning.effort=LIE_REASONING_HIGH;
    int32_t effort[256];
    CHECK(lie_deepseek41_chat_tokens(tokenizer,&request,effort,256,&n,&error)==LIE_OK);
    CHECK(effort[0]==BOS&&effort[1]==SYSTEM&&effort[2]=='R'&&effort[n-1u]==THINK);
    const lie_chat_message literal_turn={LIE_CHAT_USER,tokens[SYSTEM],strlen(tokens[SYSTEM])};
    request=(lie_chat_template){.messages=&literal_turn,.count=1u};
    CHECK(lie_deepseek41_chat_tokens(tokenizer,&request,sequence,32,&n,&error)==LIE_OK);
    CHECK(sequence[0]==BOS&&sequence[1]==USER&&sequence[n-2u]==ASSISTANT&&sequence[n-1u]==END_THINK);
    for(size_t i=2;i+2u<n;++i)CHECK(sequence[i]>=0&&sequence[i]<256);
    const lie_prompt_span joined_content[]={{1,2}};
    CHECK(lie_deepseek41_tokenize_prompt(tokenizer,"abc",3,joined_content,1,0,3,sequence,32,&n,&error)==LIE_OK&&n==1&&sequence[0]==ABC);
    char rendered_prompt[128];size_t rendered_bytes=0;
    memcpy(rendered_prompt+rendered_bytes,"abc",3);rendered_bytes+=3;
    size_t control_bytes=strlen(tokens[USER]);memcpy(rendered_prompt+rendered_bytes,tokens[USER],control_bytes);rendered_bytes+=control_bytes;
    size_t literal_offset=rendered_bytes;memcpy(rendered_prompt+rendered_bytes,"literal",7);rendered_bytes+=7;
    memcpy(rendered_prompt+rendered_bytes,tokens[USER],control_bytes);rendered_bytes+=control_bytes;
    size_t literal_bytes=7+control_bytes;memcpy(rendered_prompt+rendered_bytes,"xyz",3);rendered_bytes+=3;
    const lie_prompt_span literal_content[]={{literal_offset,literal_bytes}};
    CHECK(lie_deepseek41_tokenize_prompt(tokenizer,rendered_prompt,rendered_bytes,literal_content,1,0,rendered_bytes,sequence,32,&n,&error)==LIE_OK);
    CHECK(n==12+control_bytes&&sequence[0]==ABC&&sequence[1]==USER);
    for(size_t i=2;i<2+literal_bytes;++i)CHECK(sequence[i]>=0&&sequence[i]<256);
    CHECK(sequence[n-3]=='x'&&sequence[n-2]=='y'&&sequence[n-1]=='z');
    for(size_t i=0;i<32;++i)sequence[i]=-88;
    CHECK(lie_deepseek41_tokenize_prompt(tokenizer,rendered_prompt,rendered_bytes,literal_content,1,0,rendered_bytes,sequence,1,&n,&error)==LIE_BUFFER_SMALL&&n==12+control_bytes);
    for(size_t i=0;i<32;++i)CHECK(sequence[i]==-88);
    const lie_prompt_span invalid_content[]={{rendered_bytes,1}};
    CHECK(lie_deepseek41_tokenize_prompt(tokenizer,rendered_prompt,rendered_bytes,invalid_content,1,0,rendered_bytes,sequence,32,&n,&error)==LIE_INVALID&&n==0);
    CHECK(lie_deepseek41_tokenize_prompt(tokenizer,"x",LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES+1u,NULL,0,0,0,sequence,32,&n,&error)==LIE_RESOURCE_LIMIT&&n==0);
    const char binary[]={ (char)0xff, 0, 'a' };
    CHECK(lie_deepseek41_tokenize(tokenizer,binary,sizeof(binary),0,ids,16,&n,&error)==LIE_OK);
    CHECK(n==3&&ids[0]==255&&ids[1]==0&&ids[2]=='a');
    unsigned char all_bytes[256],roundtrip[512];for(unsigned i=0;i<256;++i)all_bytes[i]=(unsigned char)i;
    int32_t *all_byte_ids=NULL;size_t all_byte_count=0;
    CHECK(lie_deepseek41_tokenize_alloc(tokenizer,(const char *)all_bytes,sizeof(all_bytes),0,&all_byte_ids,&all_byte_count,&error)==LIE_OK);
    size_t roundtrip_bytes=0;
    for(size_t i=0;i<all_byte_count;++i){size_t decoded_bytes=0;CHECK(lie_deepseek41_token_text(tokenizer,all_byte_ids[i],(char *)roundtrip+roundtrip_bytes,sizeof(roundtrip)-roundtrip_bytes,&decoded_bytes,&error)==LIE_OK);roundtrip_bytes+=decoded_bytes;}
    lie_deepseek41_token_ids_free(&all_byte_ids);
    CHECK(roundtrip_bytes==sizeof(all_bytes)&&!memcmp(roundtrip,all_bytes,sizeof(all_bytes)));
    CHECK(lie_deepseek41_tokenize(tokenizer,NULL,0,0,NULL,0,&n,&error)==LIE_OK&&n==0);
    int32_t *owned=NULL;size_t owned_count=0;
    CHECK(lie_deepseek41_tokenize_alloc(tokenizer,"abcabc",6,0,&owned,&owned_count,&error)==LIE_OK);
    CHECK(owned&&owned_count==2&&owned[0]==ABC&&owned[1]==ABC);
    lie_deepseek41_token_ids_free(&owned);CHECK(!owned);

    char decoded[64];memset(decoded,0x55,sizeof(decoded));
    CHECK(lie_deepseek41_token_text(tokenizer,ABC,decoded,2,&n,&error)==LIE_BUFFER_SMALL);
    CHECK(n==3&&(unsigned char)decoded[0]==0x55);
    CHECK(lie_deepseek41_token_text(tokenizer,ABC,decoded,sizeof(decoded),&n,&error)==LIE_OK);
    CHECK(n==3&&!memcmp(decoded,"abc",3));
    CHECK(lie_deepseek41_token_text(tokenizer,USER,decoded,sizeof(decoded),&n,&error)==LIE_OK);
    CHECK(n==strlen(tokens[USER])&&!memcmp(decoded,tokens[USER],n));
    CHECK(lie_deepseek41_token_text(tokenizer,255,decoded,sizeof(decoded),&n,&error)==LIE_OK&&n==1&&(unsigned char)decoded[0]==255);
    CHECK(lie_deepseek41_token_text(tokenizer,-1,decoded,sizeof(decoded),&n,&error)==LIE_INVALID&&n==0);
    lie_deepseek41_tokenizer_close(&tokenizer);lie_deepseek41_tokenizer_close(&tokenizer);
    CHECK(lie_deepseek41_tokenizer_vocab_size(tokenizer)==0);

    const char *bad_tokens[VOCAB];memcpy(bad_tokens,tokens,sizeof(tokens));
    const char *missing_merge_result[]={"a b","ab c","x y"};
    CHECK(expect_reject("joyai-llm",tokens,VOCAB,missing_merge_result,3,VOCAB,1024u*1024u,LIE_INVALID));
    CHECK(expect_reject("gpt2",tokens,VOCAB,merges,7,VOCAB,1024u*1024u,LIE_UNSUPPORTED));
    CHECK(expect_reject("joyai-llm",tokens,VOCAB-1,merges,7,VOCAB,1024u*1024u,LIE_INVALID));
    CHECK(expect_reject("joyai-llm",tokens,VOCAB,merges,7,VOCAB-1,1024u*1024u,LIE_INVALID));
    CHECK(expect_reject("joyai-llm",tokens,VOCAB,merges,7,VOCAB,64,LIE_RESOURCE_LIMIT));
    memcpy(storage[42],"xx",3);bad_tokens[42]=storage[42];
    CHECK(expect_reject("joyai-llm",bad_tokens,VOCAB,merges,7,VOCAB,1024u*1024u,LIE_INVALID));
    memcpy(storage[42],storage['a'],strlen(storage['a'])+1);bad_tokens[42]=storage[42];
    CHECK(expect_reject("joyai-llm",bad_tokens,VOCAB,merges,7,VOCAB,1024u*1024u,LIE_INVALID));
    memcpy(bad_tokens,tokens,sizeof(tokens));
    size_t restored=byte_spelling(42,spell);memcpy(storage[42],spell,restored);storage[42][restored]=0;
    bad_tokens[42]=storage[42];
    strcpy(storage[USER],"<missing-user>");
    CHECK(expect_reject("joyai-llm",bad_tokens,VOCAB,merges,7,VOCAB,1024u*1024u,LIE_INVALID));
    puts("DeepSeek V4.1 JoyAI byte-BPE profile, specials, token roundtrip and bounds pass");
    return 0;
}
