/* SPDX-License-Identifier: MIT */
/* Bounded native metadata/loan ownership and joined UTF8 decoding. Original
 * Tokenizers added-ID precedence and ByteLevel bytes are recorded separately. */
#include "lie/tokenizer_decode.h"
#include "tokenizer_decode_internal.h"
#include "weight_json.h"
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
typedef struct { unsigned char *data;size_t bytes;unsigned model_seen,added; } token;
struct lie_tokenizer_decoder { pthread_t creator;uint32_t vocabulary;uint64_t budget,owned;token *tokens; };
typedef struct { json input;lie_tokenizer_decoder *owner;char *scratch;size_t scratch_bytes;
    lie_status status;unsigned model_type,decoder_type,vocab_seen,vocab_object; } reader;
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static bool literal(json *j,const char *s) {
    space(j);size_t n=strlen(s);
    if((size_t)(j->end-j->p)<n || memcmp(j->p,s,n))return false;
    j->p+=n;return true;
}
static bool skip(json *j,unsigned depth) {
    space(j);if(depth>32 || j->p==j->end)return false;
    if(*j->p=='"')return string_counted(j,NULL,0,NULL,true);
    if(*j->p=='{' || *j->p=='[') {
        bool object=*j->p++=='{';unsigned char close=object?'}':']';
        if(take(j,close))return true;
        do {
            if(object && (!string_counted(j,NULL,0,NULL,true) || !take(j,':')))return false;
            if(!skip(j,depth+1))return false;
            if(take(j,close))return true;
        }while(take(j,','));return false;
    }
    if(*j->p=='t')return literal(j,"true");
    if(*j->p=='f')return literal(j,"false");
    if(*j->p=='n')return literal(j,"null");
    if(*j->p=='-')++j->p;
    if(j->p==j->end || *j->p<'0' || *j->p>'9')return false;
    if(*j->p++!='0')while(j->p<j->end && *j->p>='0' && *j->p<='9')++j->p;
    if(j->p<j->end && *j->p=='.') {
        ++j->p;const unsigned char *begin=j->p;
        while(j->p<j->end && *j->p>='0' && *j->p<='9')++j->p;
        if(begin==j->p)return false;
    }
    if(j->p<j->end && (*j->p=='e' || *j->p=='E')) {
        ++j->p;if(j->p<j->end && (*j->p=='+' || *j->p=='-'))++j->p;
        const unsigned char *begin=j->p;
        while(j->p<j->end && *j->p>='0' && *j->p<='9')++j->p;
        if(begin==j->p)return false;
    }
    return true;
}
static bool save(reader *p,uint64_t id,size_t bytes,bool added) {
    lie_tokenizer_decoder *o=p->owner;
    if(id>=o->vocabulary)return false;
    token *t=o->tokens+id;
    if(!added) {if(t->model_seen)return false;t->model_seen=1;if(t->added)return true;}
    // Retain original UTF8 vocabulary; conversion belongs to each decode,
    // matching the original decode_chain rather than adding a byte cache.
    size_t n=bytes;
    if(n==SIZE_MAX || n+1>o->budget-o->owned){p->status=LIE_RESOURCE_LIMIT;return false;}
    unsigned char *data=malloc(n+1);if(!data){p->status=LIE_RESOURCE_LIMIT;return false;}
    if(n)memcpy(data,p->scratch,n);
    data[n]=0;o->owned+=n+1;
    if(t->data){o->owned-=t->bytes+1;free(t->data);}t->data=data;t->bytes=n;if(added)t->added=1;return true;
}
static bool vocabulary(reader *p) {
    json *j=&p->input;
    if(p->vocab_seen++)return false;
    space(j);
    if(j->p==j->end)return false;
    if(*j->p!='{')return skip(j,1);
    if(!take(j,'{'))return false;
    p->vocab_object=1;
    if(take(j,'}'))return true;
    do {size_t bytes=0;uint64_t id;
        if(!string_counted(j,p->scratch,p->scratch_bytes,&bytes,true) || !take(j,':') || !number(j,&id) || !save(p,id,bytes,false))return false;
        if(take(j,'}'))return true;
    }while(take(j,','));return false;
}
static bool model(reader *p) {
    json *j=&p->input;unsigned seen=0;if(!take(j,'{'))return false;
    if(take(j,'}'))return false;
    do {char key[256];if(!string(j,key,sizeof(key)) || !take(j,':'))return false;
        if(!strcmp(key,"type")) {char value[64];if((seen&1) || !string(j,value,sizeof(value)))return false;seen|=1;p->model_type=!strcmp(value,"BPE");}
        else if(!strcmp(key,"vocab")) {if(!vocabulary(p))return false;}
        else if(!skip(j,1))return false;
        if(take(j,'}'))return (seen&1) && p->vocab_seen && (!p->model_type || p->vocab_object);
    }while(take(j,','));return false;
}
static bool decoder(reader *p) {
    json *j=&p->input;unsigned seen=0;space(j);
    if(j->p==j->end)return false;
    if(*j->p!='{')return skip(j,1);
    if(!take(j,'{') || take(j,'}'))return false;
    do {char key[256];if(!string(j,key,sizeof(key)) || !take(j,':'))return false;
        if(!strcmp(key,"type")) {char value[64];if(seen++ || !string(j,value,sizeof(value)))return false;p->decoder_type=!strcmp(value,"ByteLevel");}
        else if(!skip(j,1))return false;
        if(take(j,'}'))return seen!=0;
    }while(take(j,','));return false;
}
static bool added_tokens(reader *p) {
    json *j=&p->input;if(!take(j,'['))return false;if(take(j,']'))return true;
    do {uint64_t id=0;size_t bytes=0;unsigned seen=0;
        if(!take(j,'{') || take(j,'}'))return false;
        for(;;) {char key[256];if(!string(j,key,sizeof(key)) || !take(j,':'))return false;
            if(!strcmp(key,"id")) {if((seen&1) || !number(j,&id))return false;seen|=1;}
            else if(!strcmp(key,"content")) {if((seen&2) || !string_counted(j,p->scratch,p->scratch_bytes,&bytes,true))return false;seen|=2;}
            else if(!skip(j,2))return false;
            if(take(j,'}'))break;
            if(!take(j,','))return false;
        }
        if(seen!=3 || !save(p,id,bytes,true))return false;
        if(take(j,']'))return true;
    }while(take(j,','));return false;
}
static bool parse(reader *p) {
    json *j=&p->input;unsigned seen=0;if(!take(j,'{') || take(j,'}'))return false;
    do {char key[256];if(!string(j,key,sizeof(key)) || !take(j,':'))return false;
        if(!strcmp(key,"model")) {if((seen&1) || !model(p))return false;seen|=1;}
        else if(!strcmp(key,"decoder")) {if((seen&2) || !decoder(p))return false;seen|=2;}
        else if(!strcmp(key,"added_tokens")) {if((seen&4) || !added_tokens(p))return false;seen|=4;}
        else if(!skip(j,1))return false;
        if(take(j,'}')) {space(j);return (seen&3)==3 && j->p==j->end;}
    }while(take(j,','));return false;
}
static void release(lie_tokenizer_decoder *p) {if(p){for(uint32_t i=0;i<p->vocabulary;++i)free(p->tokens[i].data);free(p->tokens);free(p);}}
lie_status lie_tokenizer_decoder_create(const void *raw,size_t bytes,const lie_tokenizer_decoder_options *v,
    lie_tokenizer_decoder **out,lie_error *e) {
    if(!raw || !bytes || !v || !out || *out || v->abi_version!=1 || v->struct_bytes!=sizeof(*v) ||
       !v->vocabulary || v->vocabulary>INT32_MAX || !v->max_token_bytes || bytes>v->max_json_bytes ||
       (uintptr_t)raw>UINTPTR_MAX-bytes)
        return fail(e,LIE_INVALID,"Invalid counted tokenizer metadata/options");
    uint64_t table=(uint64_t)v->vocabulary*sizeof(token),scratch=(uint64_t)v->max_token_bytes+1;
    if(table>SIZE_MAX || scratch>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer storage exceeds addressable HOST size");
    uint64_t owned=sizeof(lie_tokenizer_decoder)+table;
    if(owned>v->max_owned_host_bytes || scratch>v->max_owned_host_bytes-owned)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer startup exceeds admitted HOST budget");
    lie_tokenizer_decoder *o=calloc(1,sizeof(*o));if(!o)return LIE_RESOURCE_LIMIT;
    o->creator=pthread_self();o->vocabulary=v->vocabulary;o->budget=v->max_owned_host_bytes;o->owned=owned+scratch;
    o->tokens=calloc(v->vocabulary,sizeof(token));char *work=malloc((size_t)scratch);
    if(!o->tokens || !work){free(work);free(o->tokens);free(o);return LIE_RESOURCE_LIMIT;}
    reader p={.input={raw,(const unsigned char *)raw+bytes},.owner=o,.scratch=work,.scratch_bytes=(size_t)scratch,.status=LIE_INVALID};
    bool ok=parse(&p);free(work);o->owned-=scratch;
    if(!ok || !p.model_type || !p.decoder_type) {
        lie_status r=ok?LIE_UNSUPPORTED:p.status;release(o);
        return fail(e,r,ok?"Tokenizer output requires BPE/ByteLevel":"Malformed, ambiguous or over-budget tokenizer metadata");
    }
    *out=o;return LIE_OK;
}
uint64_t lie_tokenizer_decoder_owned_host_bytes(const lie_tokenizer_decoder *p) {return p?p->owned:0;}
typedef struct {const unsigned char *data;size_t bytes,index;} byte_reader;
static bool next(byte_reader *p,unsigned char *out) {
    if(p->index==p->bytes)return false;
    *out=p->data[p->index++];return true;
}
static unsigned width(unsigned char c) {return c<128?1:c>=0xc2 && c<=0xdf?2:c>=0xe0 && c<=0xef?3:c>=0xf0 && c<=0xf4?4:0;}
static bool continuation(const unsigned char *p,unsigned used,unsigned char c) {
    return c>=128 && c<=191 && (used!=1 || !((p[0]==0xe0 && c<0xa0) || (p[0]==0xed && c>=0xa0) ||
        (p[0]==0xf0 && c<0x90) || (p[0]==0xf4 && c>=0x90)));
}
static bool emit(char *out,size_t *used,const unsigned char *s,size_t n) {
    if(n>SIZE_MAX-*used)return false;
    if(out)memcpy(out+*used,s,n);
    *used+=n;return true;
}
static bool joined(byte_reader input,char *out,size_t *bytes) {
    static const unsigned char replacement[3]={0xef,0xbf,0xbd};unsigned char pending[4],c;unsigned used=0,wanted=0;size_t n=0;
    while(next(&input,&c)) {
        if(used) {
            if(continuation(pending,used,c)) {
                pending[used++]=c;if(used==wanted){if(!emit(out,&n,pending,used))return false;used=wanted=0;}continue;
            }
            if(!emit(out,&n,replacement,3))return false;
            used=wanted=0;
        }
        wanted=width(c);
        if(!wanted){if(!emit(out,&n,replacement,3))return false;}
        else if(wanted==1){if(!emit(out,&n,&c,1))return false;}
        else {pending[0]=c;used=1;}
    }
    if(used && !emit(out,&n,replacement,3))return false;
    *bytes=n;return true;
}
static bool span(const void *p,size_t n,size_t align) {return p && (uintptr_t)p%align==0 && n<=UINTPTR_MAX-(uintptr_t)p;}
static bool overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
static lie_status bounds(const lie_tokenizer_decoder *p,const int32_t *ids,uint32_t count,size_t *raw,lie_error *e) {
    if(!p || (uint64_t)count*sizeof(*ids)>SIZE_MAX || (count && !span(ids,(size_t)count*sizeof(*ids),_Alignof(int32_t))))
        return fail(e,LIE_INVALID,"Invalid counted tokenizer IDs");
    size_t total=0;
    for(uint32_t i=0;i<count;++i) {
        if(ids[i]<0)return fail(e,LIE_INVALID,"Tokenizer IDs must be nonnegative");
        const token *t=(uint32_t)ids[i]<p->vocabulary?p->tokens+ids[i]:NULL;
        if(t) {if(t->bytes>SIZE_MAX-total)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer raw workspace overflows");total+=t->bytes;}
    }
    if(total>SIZE_MAX/3)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer UTF8 output bound overflows");
    *raw=total;return LIE_OK;
}
lie_status lie_tokenizer_decoder_layout(const lie_tokenizer_decoder *p,const int32_t *ids,uint32_t count,
    size_t *raw,size_t *text,lie_error *e) {
    if(!span(raw,sizeof(*raw),_Alignof(size_t)) || !span(text,sizeof(*text),_Alignof(size_t)) ||
       overlap(raw,sizeof(*raw),text,sizeof(*text)) || (uint64_t)count*sizeof(*ids)>SIZE_MAX ||
       overlap(ids,(size_t)count*sizeof(*ids),raw,sizeof(*raw)) || overlap(ids,(size_t)count*sizeof(*ids),text,sizeof(*text)))
        return fail(e,LIE_INVALID,"Invalid tokenizer layout output loans");
    size_t n;lie_status r=bounds(p,ids,count,&n,e);if(r!=LIE_OK)return r;
    *raw=n;*text=n*3;return LIE_OK;
}
lie_status lie_tokenizer_decoder_decode(const lie_tokenizer_decoder *p,const int32_t *ids,uint32_t count,
    void *workspace,size_t work_capacity,char *out,size_t capacity,size_t *bytes,lie_error *e) {
    if(!p || (uint64_t)count*sizeof(*ids)>SIZE_MAX || !span(bytes,sizeof(*bytes),_Alignof(size_t)) ||
       (count && !span(ids,(size_t)count*sizeof(*ids),_Alignof(int32_t))) || (capacity && !span(out,capacity,1)) ||
       overlap(ids,(size_t)count*sizeof(*ids),out,capacity) || overlap(ids,(size_t)count*sizeof(*ids),bytes,sizeof(*bytes)) ||
       (work_capacity && !span(workspace,work_capacity,1)) || overlap(out,capacity,bytes,sizeof(*bytes)) ||
       overlap(workspace,work_capacity,ids,(size_t)count*sizeof(*ids)) || overlap(workspace,work_capacity,out,capacity) ||
       overlap(workspace,work_capacity,bytes,sizeof(*bytes)))return fail(e,LIE_INVALID,"Invalid counted tokenizer decode loans");
    size_t raw_upper;lie_status r=bounds(p,ids,count,&raw_upper,e);if(r!=LIE_OK)return r;
    if(work_capacity<raw_upper || (raw_upper && !workspace))return fail(e,LIE_BUFFER_SMALL,"Tokenizer raw workspace is smaller than its layout");
    size_t actual_raw=0;
    for(uint32_t i=0;i<count;++i)if((uint32_t)ids[i]<p->vocabulary) {
        const token *t=p->tokens+ids[i];
        if(t->data)actual_raw+=lie_bytelevel_token_bytes((const char *)t->data,t->bytes,
            workspace?(unsigned char *)workspace+actual_raw:NULL);
    }
    byte_reader input={workspace,actual_raw,0};size_t needed;
    if(!joined(input,NULL,&needed))return fail(e,LIE_RESOURCE_LIMIT,"Decoded tokenizer text size overflows");
    *bytes=needed;if(needed && (!out || capacity<needed))return LIE_BUFFER_SMALL;
    return out && !joined(input,out,&needed)?fail(e,LIE_RESOURCE_LIMIT,"Decoded tokenizer text size overflows"):LIE_OK;
}
lie_status lie_tokenizer_decoder_close(lie_tokenizer_decoder **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing tokenizer decoder owner");
    if(!*out)return LIE_OK;
    if(!pthread_equal((*out)->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Tokenizer decoder close requires its creator");
    release(*out);*out=NULL;return LIE_OK;
}
