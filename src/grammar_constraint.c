/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 engine/grammar.py Constraint, converted in original order. */
#include "grammar_backend.h"
#include "lie/grammar_constraint.h"
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
#define NONE UINT32_MAX
struct lie_grammar_constraint_compiler {
    pthread_mutex_t lock;
    void *backend;
    uint32_t vocabulary,refs;
    size_t info_bytes,max_spec,budget;
};
typedef struct {uint32_t row,child,active,rollback;} frame;
struct lie_grammar_constraint {
    pthread_t owner;
    lie_grammar_constraint_compiler *compiler;
    void *matcher;
    size_t bytes;
    uint32_t vocabulary,words,maximum,active,failed,holds,busy;
    int32_t think_end;
    uint64_t generation,windows,input_rows,kept_rows,masked_rows,advanced,compiled_bytes;
    int32_t *input_tokens,*input_parents,*tokens,*parents,*bits,*compact;
    uint32_t *rows,*map,*first,*next,*tail;
    unsigned char *kept,*filled;
    frame *frames;
    lie_grammar_constraint_window last;
};
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static int overlaps(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;
}
static int span(const void *a,size_t n,size_t align) {uintptr_t x=(uintptr_t)a;return a && x%align==0 && n<=UINTPTR_MAX-x;}
static int external(lie_grammar_constraint *p,const void *a,size_t n,size_t align) {return span(a,n,align) && !overlaps(a,n,p,p->bytes);}
static lie_status owner(lie_grammar_constraint *p,uint32_t allow_failed,lie_error *e) {
    if(!p || p->busy)return fail(e,LIE_INVALID,"Invalid or reentered original grammar owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original grammar belongs to another owner thread");
    if(p->failed && !allow_failed)return fail(e,LIE_BACKEND_FAILED,"Original reply grammar is failed");
    return LIE_OK;
}
static lie_status poison(lie_grammar_constraint *p,lie_status r) {p->busy=0;if(r!=LIE_OK)p->failed=1;return r;}
size_t lie_grammar_constraint_compiler_storage(void) {return sizeof(lie_grammar_constraint_compiler);}
lie_status lie_grammar_constraint_compiler_create(const lie_grammar_constraint_compiler_options *o,lie_grammar_constraint_compiler **out,lie_error *e) {
    if(!o || !out || !span(out,sizeof(*out),_Alignof(lie_grammar_constraint_compiler *)) || *out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->vocabulary || o->vocabulary>INT32_MAX-31 || !o->tokenizer_info_bytes || !o->maximum_spec_bytes ||
       !span(o->tokenizer_info_json,o->tokenizer_info_bytes,1) || memchr(o->tokenizer_info_json,0,o->tokenizer_info_bytes) ||
       o->metadata_budget_bytes<sizeof(lie_grammar_constraint_compiler))return fail(e,LIE_INVALID,"Invalid original grammar compiler admission");
    lie_grammar_constraint_compiler *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar compiler metadata allocation failed");
    if(pthread_mutex_init(&p->lock,NULL)){free(p);return fail(e,LIE_BACKEND_FAILED,"Original grammar compiler mutex initialization failed");}
    lie_status r=lie_xgrammar_compiler_create(o->tokenizer_info_json,o->tokenizer_info_bytes,o->vocabulary,&p->backend,e);
    if(r!=LIE_OK){pthread_mutex_destroy(&p->lock);free(p);return r;}
    p->vocabulary=o->vocabulary;p->info_bytes=o->tokenizer_info_bytes;p->max_spec=o->maximum_spec_bytes;p->budget=o->metadata_budget_bytes;*out=p;return LIE_OK;
}
lie_status lie_grammar_constraint_compiler_snapshot(lie_grammar_constraint_compiler *p,lie_grammar_constraint_compiler_status *out,lie_error *e) {
    if(!p || !span(out,sizeof(*out),_Alignof(lie_grammar_constraint_compiler_status)) || overlaps(out,sizeof(*out),p,sizeof(*p)))return fail(e,LIE_INVALID,"Invalid original grammar compiler snapshot");
    pthread_mutex_lock(&p->lock);uint64_t bytes=0;lie_status r=lie_xgrammar_cache(p->backend,&bytes,e);
    if(r==LIE_OK)*out=(lie_grammar_constraint_compiler_status){.vocabulary=p->vocabulary,.constraints=p->refs,.max_threads=8,.metadata_bytes=sizeof(*p),
        .serialized_tokenizer_bytes=p->info_bytes,.maximum_spec_bytes=p->max_spec,.cache_limit_bytes=UINT64_C(256)<<20,.cache_estimated_bytes=bytes};
    pthread_mutex_unlock(&p->lock);return r;
}
lie_status lie_grammar_constraint_compiler_close(lie_grammar_constraint_compiler **at,lie_error *e) {
    if(!span(at,sizeof(*at),_Alignof(lie_grammar_constraint_compiler *)))return fail(e,LIE_INVALID,"Invalid original grammar compiler close");
    lie_grammar_constraint_compiler *p=*at;if(!p)return LIE_OK;if(overlaps(at,sizeof(*at),p,sizeof(*p)))return fail(e,LIE_INVALID,"Aliased original grammar compiler close");
    pthread_mutex_lock(&p->lock);
    if(p->refs){pthread_mutex_unlock(&p->lock);return fail(e,LIE_INVALID,"Original grammar compiler still has reply constraints");}
    lie_status r=lie_xgrammar_compiler_close(&p->backend,e);pthread_mutex_unlock(&p->lock);if(r!=LIE_OK)return r;
    pthread_mutex_destroy(&p->lock);free(p);*at=NULL;return LIE_OK;
}
lie_status lie_grammar_constraint_compiler_stops(lie_grammar_constraint_compiler *p,const int32_t *ids,uint32_t n,lie_error *e) {
    if(!p || (uint64_t)n*4>SIZE_MAX || (n && (!span(ids,(size_t)n*4,4) || overlaps(ids,(size_t)n*4,p,sizeof(*p)))))
        return fail(e,LIE_INVALID,"Invalid original TokenizerInfo stop ID check");
    for(uint32_t i=0;i<n;++i)if(ids[i]<0 || (uint32_t)ids[i]>=p->vocabulary)return fail(e,LIE_INVALID,"Original stop ID is outside model vocabulary");
    pthread_mutex_lock(&p->lock);lie_status r=lie_xgrammar_stops(p->backend,ids,n,e);pthread_mutex_unlock(&p->lock);return r;
}
lie_status lie_grammar_constraint_plan(const lie_grammar_constraint_options *o,uint32_t vocabulary,size_t *out,lie_error *e) {
    if(!o || !span(out,sizeof(*out),_Alignof(size_t)) || overlaps(out,sizeof(*out),o,sizeof(*o)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !vocabulary || vocabulary>INT32_MAX-31 ||
       !o->maximum_rows || o->maximum_rows>65535 || o->think_end< -1)return fail(e,LIE_INVALID,"Invalid original grammar window admission");
    uint64_t words=((uint64_t)vocabulary+31)/32,n=o->maximum_rows;
    uint64_t bytes=sizeof(lie_grammar_constraint)+n*(9*4+2+sizeof(frame))+n*words*8;
    /* First nine arrays are32-bit; frames aligned after the final byte flags. */
    bytes=(bytes+_Alignof(frame)-1)&~(uint64_t)(_Alignof(frame)-1);
    if(bytes>SIZE_MAX || bytes>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar metadata budget exceeded");
    *out=(size_t)bytes;return LIE_OK;
}
/* Counted JSON choice strings, including embedded U+0000. The configuration
 * parser's NUL-terminated/object-only contract must not be used here. */
typedef struct {const unsigned char *at,*end;char *out;size_t size,limit;} choice_reader;
static void blanks(choice_reader *j) {while(j->at<j->end && (*j->at==' ' || *j->at=='\n' || *j->at=='\r' || *j->at=='\t'))++j->at;}
static int emit(choice_reader *j,const void *s,size_t n) {
    if(n>j->limit-j->size)return 0;
    if(j->out)memcpy(j->out+j->size,s,n);
    j->size+=n;return 1;
}
static int hex4(choice_reader *j,uint32_t *value) {
    if(j->end-j->at<4)return 0;
    uint32_t x=0;
    for(uint32_t i=0;i<4;++i){unsigned char c=*j->at++;uint32_t v;
        if(c>='0' && c<='9')v=c-'0';else if(c>='a' && c<='f')v=c-'a'+10;else if(c>='A' && c<='F')v=c-'A'+10;else return 0;x=(x<<4)|v;}
    *value=x;return 1;
}
static int codepoint(choice_reader *j,uint32_t c) {
    char v[6];size_t n;
    if(c=='"' || c=='\\'){v[0]='\\';v[1]=(char)c;n=2;}
    else if(c<32){const unsigned char shorts[]={8,12,10,13,9};const char *codes="bfnrt";uint32_t i=0;
        while(i<5 && shorts[i]!=c)++i;
        if(i<5){v[0]='\\';v[1]=codes[i];n=2;}
        else {const char *hex="0123456789abcdef";memcpy(v,"\\u00",4);v[4]=hex[c>>4];v[5]=hex[c&15];n=6;}}
    else if(c<128){v[0]=(char)c;n=1;}
    else if(c<2048){v[0]=(char)(0xc0|(c>>6));v[1]=(char)(0x80|(c&63));n=2;}
    else if(c<65536){v[0]=(char)(0xe0|(c>>12));v[1]=(char)(0x80|((c>>6)&63));v[2]=(char)(0x80|(c&63));n=3;}
    else {v[0]=(char)(0xf0|(c>>18));v[1]=(char)(0x80|((c>>12)&63));v[2]=(char)(0x80|((c>>6)&63));v[3]=(char)(0x80|(c&63));n=4;}
    return emit(j,v,n);
}
static int choice_string(choice_reader *j) {
    blanks(j);if(j->at==j->end || *j->at++!='"' || !emit(j,"\"",1))return 0;uint32_t nonempty=0;
    while(j->at<j->end) {
        uint32_t c=*j->at++;
        if(c=='"')return nonempty && emit(j,"\"",1);
        if(c<32)return 0;
        if(c=='\\') {
            if(j->at==j->end)return 0;
            c=*j->at++;
            switch(c){case '"':case '\\':case '/':break;case 'b':c=8;break;case 'f':c=12;break;case 'n':c=10;break;case 'r':c=13;break;case 't':c=9;break;
            case 'u':if(!hex4(j,&c))return 0;
                if(c>=0xd800 && c<=0xdbff){uint32_t low;if(j->end-j->at<2 || *j->at++!='\\' || *j->at++!='u' || !hex4(j,&low) || low<0xdc00 || low>0xdfff)return 0;c=0x10000+((c-0xd800)<<10)+low-0xdc00;}
                else if(c>=0xdc00 && c<=0xdfff)return 0;
                break;
            default:return 0;}
        } else if(c>=128) {
            uint32_t extra,min;
            if(c>=0xc2 && c<=0xdf){extra=1;min=128;c&=31;}else if(c>=0xe0 && c<=0xef){extra=2;min=2048;c&=15;}
            else if(c>=0xf0 && c<=0xf4){extra=3;min=65536;c&=7;}else return 0;
            if((size_t)(j->end-j->at)<extra)return 0;
            for(uint32_t i=0;i<extra;++i){uint32_t v=*j->at++;if((v&0xc0)!=0x80)return 0;c=(c<<6)|(v&63);}
            if(c<min || c>0x10ffff || (c>=0xd800 && c<=0xdfff))return 0;
        }
        nonempty=1;if(!codepoint(j,c))return 0;
    }
    return 0;
}
static int choice_text(choice_reader *j) {
    blanks(j);if(j->at==j->end || *j->at++!='[' || !emit(j,"root ::= ",9))return 0;
    for(;;){if(!choice_string(j))return 0;blanks(j);if(j->at==j->end)return 0;
        unsigned char c=*j->at++;if(c==']')break;if(c!=',' || !emit(j," | ",3))return 0;}
    blanks(j);return j->at==j->end;
}
static lie_status choices(lie_grammar_constraint_compiler *p,const lie_grammar_spec *s,char **out,size_t *length,lie_error *e) {
    size_t limit=p->max_spec;if(limit>p->budget-sizeof(*p))limit=p->budget-sizeof(*p);
    choice_reader j={(const unsigned char *)s->text,(const unsigned char *)s->text+s->text_bytes,NULL,0,limit};
    if(!choice_text(&j))return fail(e,j.size==limit?LIE_RESOURCE_LIMIT:LIE_INVALID,"Invalid or oversized original grammar choices");
    size_t bytes=j.size;char *text=malloc(bytes);if(!text)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar choice allocation failed");
    j=(choice_reader){(const unsigned char *)s->text,(const unsigned char *)s->text+s->text_bytes,text,0,bytes};
    if(!choice_text(&j) || j.size!=bytes){free(text);return fail(e,LIE_INVALID,"Original grammar choice changed during admission");}
    *out=text;*length=bytes;return LIE_OK;
}
static int valid_spec(lie_grammar_constraint_compiler *c,const lie_grammar_spec *s) {
    return c && s && s->kind>=LIE_GRAMMAR_JSON && s->kind<=LIE_GRAMMAR_EBNF &&
        (s->kind==LIE_GRAMMAR_JSON || (s->text_bytes && s->text_bytes<=c->max_spec && span(s->text,s->text_bytes,1)));
}
lie_status lie_grammar_constraint_compiler_validate_spec(lie_grammar_constraint_compiler *c,const lie_grammar_spec *s,lie_error *e) {
    if(!valid_spec(c,s))return fail(e,LIE_INVALID,"Invalid original grammar specification");
    char *choice=NULL;size_t length=s->text_bytes;const char *text=s->text;lie_status r=LIE_OK;
    pthread_mutex_lock(&c->lock);
    if(s->kind==LIE_GRAMMAR_CHOICE){r=choices(c,s,&choice,&length,e);text=choice;}
    if(r==LIE_OK)r=lie_xgrammar_validate(c->backend,s->kind,text,length,e);
    pthread_mutex_unlock(&c->lock);free(choice);return r;
}
lie_status lie_grammar_constraint_create(lie_grammar_constraint_compiler *c,const lie_grammar_spec *s,const lie_grammar_constraint_options *o,lie_grammar_constraint **out,lie_error *e) {
    if(!valid_spec(c,s) || !span(out,sizeof(*out),_Alignof(lie_grammar_constraint *)) || *out)
        return fail(e,LIE_INVALID,"Invalid original grammar specification");
    size_t bytes;TRY(lie_grammar_constraint_plan(o,c->vocabulary,&bytes,e));
    lie_grammar_constraint *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar scratch allocation failed");
    p->owner=pthread_self();p->bytes=bytes;p->compiler=c;p->vocabulary=c->vocabulary;p->words=(c->vocabulary+31)/32;p->maximum=o->maximum_rows;
    p->think_end=o->think_end;p->active=o->think_end<0;
    unsigned char *at=(unsigned char *)(p+1);size_t n=p->maximum;
#define ARRAY(field,type,count) do {p->field=(type *)at;at+=(count)*sizeof(type);} while(0)
    ARRAY(input_tokens,int32_t,n);ARRAY(input_parents,int32_t,n);ARRAY(tokens,int32_t,n);ARRAY(parents,int32_t,n);
    ARRAY(rows,uint32_t,n);ARRAY(map,uint32_t,n);ARRAY(first,uint32_t,n);ARRAY(next,uint32_t,n);ARRAY(tail,uint32_t,n);
    ARRAY(bits,int32_t,n*p->words);ARRAY(compact,int32_t,n*p->words);ARRAY(kept,unsigned char,n);ARRAY(filled,unsigned char,n);
    at=(unsigned char *)(((uintptr_t)at+_Alignof(frame)-1)&~(uintptr_t)(_Alignof(frame)-1));ARRAY(frames,frame,n);
#undef ARRAY
    if((size_t)(at-(unsigned char *)p)>bytes){free(p);return fail(e,LIE_INVALID,"Original grammar scratch plan mismatch");}
    char *choice=NULL;size_t length=s->text_bytes;const char *text=s->text;
    pthread_mutex_lock(&c->lock);lie_status r=LIE_OK;
    if(c->refs==UINT32_MAX)r=fail(e,LIE_RESOURCE_LIMIT,"Original grammar constraint count overflow");
    if(r==LIE_OK && s->kind==LIE_GRAMMAR_CHOICE){r=choices(c,s,&choice,&length,e);text=choice;}
    if(r==LIE_OK)r=lie_xgrammar_compile(c->backend,s->kind,text,length,&p->matcher,&p->compiled_bytes,e);
    if(r==LIE_OK)++c->refs;
    pthread_mutex_unlock(&c->lock);free(choice);
    if(r!=LIE_OK){free(p);return r;}*out=p;return LIE_OK;
}
static lie_status terminated(lie_grammar_constraint *p,uint32_t *done,lie_error *e) {
    if(!p->active){*done=0;return LIE_OK;}return lie_xgrammar_terminated(p->matcher,done,e);
}
static lie_status walk(lie_grammar_constraint *p,uint32_t n,uint32_t *filled,lie_error *e) {
    memset(p->bits,255,(size_t)n*p->words*4);memset(p->kept,0,n);memset(p->filled,0,n);p->kept[0]=1;
    for(uint32_t i=0;i<n;++i)p->first[i]=p->next[i]=p->tail[i]=NONE;
    for(uint32_t i=1;i<n;++i){uint32_t parent=(uint32_t)p->input_parents[i];
        if(p->first[parent]==NONE)p->first[parent]=i;else p->next[p->tail[parent]]=i;p->tail[parent]=i;}
    uint32_t depth=0;frame current={0,p->first[0],p->active,0};
    if(current.active){TRY(lie_xgrammar_fill(p->matcher,p->bits,n,p->words,0,e));p->filled[0]=1;++*filled;}
    p->frames[depth++]=current;
    while(depth) {
        frame *f=p->frames+depth-1;
        if(f->child==NONE){if(f->rollback)TRY(lie_xgrammar_rollback(p->matcher,e));--depth;continue;}
        uint32_t child=f->child;f->child=p->next[child];uint32_t active=f->active,rollback=0;
        if(active){uint32_t accepted;TRY(lie_xgrammar_accept(p->matcher,p->input_tokens[child],&accepted,e));if(!accepted)continue;
            uint32_t done;TRY(lie_xgrammar_terminated(p->matcher,&done,e));
            if(done){TRY(lie_xgrammar_rollback(p->matcher,e));continue;}rollback=1;
        } else active=p->input_tokens[child]==p->think_end;
        p->kept[child]=1;
        if(active){TRY(lie_xgrammar_fill(p->matcher,p->bits,n,p->words,child,e));p->filled[child]=1;++*filled;}
        p->frames[depth++]=(frame){child,p->first[child],active,rollback};
    }
    return LIE_OK;
}
lie_status lie_grammar_constraint_prepare(lie_grammar_constraint *p,const int32_t *tokens,const int32_t *parents,uint32_t n,lie_grammar_constraint_window *out,lie_error *e) {
    TRY(owner(p,0,e));size_t bytes=(size_t)n*4;
    if(!n || n>p->maximum || !span(tokens,bytes,4) || !span(parents,bytes,4) ||
       (overlaps(tokens,bytes,p,p->bytes) && tokens!=p->tokens) ||
       (overlaps(parents,bytes,p,p->bytes) && parents!=p->parents && parents!=p->input_parents) ||
       !external(p,out,sizeof(*out),_Alignof(lie_grammar_constraint_window)) ||
       overlaps(out,sizeof(*out),tokens,bytes) || overlaps(out,sizeof(*out),parents,bytes) || p->generation==UINT64_MAX || p->windows==UINT64_MAX ||
       p->input_rows>UINT64_MAX-n || p->kept_rows>UINT64_MAX-n || p->masked_rows>UINT64_MAX-n)return fail(e,LIE_INVALID,"Invalid original grammar tree or output loan");
    if(parents[0]!=-1)return fail(e,LIE_INVALID,"Original grammar pending row must be a root");
    for(uint32_t i=1;i<n;++i)if(parents[i]<0 || (uint32_t)parents[i]>=i)return fail(e,LIE_INVALID,"Original grammar parents must precede their children");
    /* May consume our prior output window; memmove keeps these explicit loans. */
    memmove(p->input_tokens,tokens,bytes);memmove(p->input_parents,parents,bytes);p->busy=1;
    uint32_t done,filled=0;lie_status r=terminated(p,&done,e);if(r!=LIE_OK)return poison(p,r);
    uint32_t skip=done;
    if(!p->active){skip=1;for(uint32_t i=1;i<n;++i)if(p->input_tokens[i]==p->think_end)skip=0;}
    if(skip){memcpy(p->tokens,p->input_tokens,bytes);memcpy(p->parents,p->input_parents,bytes);}
    else {r=walk(p,n,&filled,e);if(r!=LIE_OK)return poison(p,r);}
    uint32_t kept=n,at=0;
    if(!skip){kept=0;for(uint32_t i=0;i<n;++i)if(p->kept[i]){p->map[i]=kept;p->tokens[kept++]=p->input_tokens[i];}
        p->parents[0]=-1;for(uint32_t i=1;i<n;++i)if(p->kept[i])p->parents[p->map[i]]=(int32_t)p->map[p->input_parents[i]];
        /* filled.sort(), then bits[filled], exactly original ascending order. */
        for(uint32_t i=0;i<n;++i)if(p->filled[i]){p->rows[at]=p->map[i];
            if(filled!=n)memcpy(p->compact+(size_t)at*p->words,p->bits+(size_t)i*p->words,(size_t)p->words*4);
            ++at;}}
    p->busy=0;++p->generation;++p->windows;p->input_rows+=n;p->kept_rows+=kept;p->masked_rows+=filled;
    *out=(lie_grammar_constraint_window){kept,filled,p->words,p->tokens,p->parents,p->rows,filled?(filled==n?p->bits:p->compact):NULL,p->generation};p->last=*out;return LIE_OK;
}
lie_status lie_grammar_constraint_window_validate(lie_grammar_constraint *p,const lie_grammar_constraint_window *w,lie_error *e) {
    TRY(owner(p,0,e));
    if(!external(p,w,sizeof(*w),_Alignof(lie_grammar_constraint_window)) || !w->generation || w->generation!=p->generation ||
       w->generation!=p->last.generation || w->rows!=p->last.rows || w->constrained_rows!=p->last.constrained_rows ||
       w->words!=p->last.words || w->tokens!=p->last.tokens || w->parents!=p->last.parents ||
       w->indices!=p->last.indices || w->bits!=p->last.bits)return fail(e,LIE_INVALID,"Original grammar window loan is stale or differs from its owner");
    return LIE_OK;
}
lie_status lie_grammar_constraint_stream_prepare(lie_grammar_constraint *p,lie_stream *stream,lie_grammar_constraint_window *out,uint32_t *failed,lie_error *e) {
    TRY(owner(p,0,e));
    if(!external(p,out,sizeof(*out),_Alignof(lie_grammar_constraint_window)) || !external(p,failed,4,4) || overlaps(out,sizeof(*out),failed,4))
        return fail(e,LIE_INVALID,"Invalid original grammar Stream preparation output");
    const int32_t *tokens;uint32_t n;TRY(lie_stream_window(stream,&tokens,&n,e));
    lie_stream_status state;TRY(lie_stream_snapshot(stream,&state,e));
    if(state.vocabulary!=p->vocabulary || n>p->maximum)return fail(e,LIE_INVALID,"Original grammar differs from Stream vocabulary/window");
    for(uint32_t i=0;i<n;++i)p->input_parents[i]=(int32_t)i-1;
    lie_grammar_constraint_window w;lie_status r=lie_grammar_constraint_prepare(p,tokens,p->input_parents,n,&w,e);
    if(r!=LIE_OK) {
        if(!p->failed)return r;
        /* Keep original diagnostic in e: Stream.fail is a separate mutation. */
        lie_error error={0};lie_status ended=lie_stream_fail(stream,&error);if(ended!=LIE_OK){if(e)*e=error;return ended;}
        *failed=1;*out=(lie_grammar_constraint_window){0};return LIE_OK;
    }
    for(uint32_t i=0;i<w.rows;++i)if(w.parents[i]!=(int32_t)i-1)return fail(e,LIE_INVALID,"Original linear grammar window became a non-chain");
    TRY(lie_stream_propose(stream,w.tokens+1,w.rows-1,e));*out=w;*failed=0;return LIE_OK;
}
lie_status lie_grammar_constraint_advance(lie_grammar_constraint *p,const int32_t *tokens,uint32_t n,lie_error *e) {
    TRY(owner(p,0,e));uint64_t bytes=(uint64_t)n*4;
    if(bytes>SIZE_MAX || (n && !span(tokens,(size_t)bytes,4)) || p->generation==UINT64_MAX || p->advanced>UINT64_MAX-n)
        return fail(e,LIE_INVALID,"Invalid original grammar chosen token loan");
    p->busy=1;++p->generation; /* previous mask loans expire, even on failure */
    for(uint32_t i=0;i<n;++i) {
        if(!p->active){p->active=tokens[i]==p->think_end;++p->advanced;continue;}
        uint32_t done,accepted;lie_status r=lie_xgrammar_terminated(p->matcher,&done,e);if(r!=LIE_OK)return poison(p,r);if(done)break;
        r=lie_xgrammar_accept(p->matcher,tokens[i],&accepted,e);if(r!=LIE_OK)return poison(p,r);
        if(!accepted){if(e)snprintf(e->message,sizeof(e->message),"The reply's grammar rejected chosen token %d",tokens[i]);return poison(p,LIE_BACKEND_FAILED);}++p->advanced;
    }
    p->busy=0;return LIE_OK;
}
lie_status lie_grammar_constraint_snapshot(lie_grammar_constraint *p,lie_grammar_constraint_status *out,lie_error *e) {
    TRY(owner(p,1,e));if(!external(p,out,sizeof(*out),_Alignof(lie_grammar_constraint_status)))return fail(e,LIE_INVALID,"Invalid original grammar status destination");
    uint32_t done=0;if(!p->failed){lie_status r=terminated(p,&done,e);if(r!=LIE_OK)return poison(p,r);}
    *out=(lie_grammar_constraint_status){.vocabulary=p->vocabulary,.words=p->words,.maximum_rows=p->maximum,.active=p->active,.finished=done,
        .failed=p->failed,.holds=p->holds,.metadata_bytes=p->bytes,.windows=p->windows,.input_rows=p->input_rows,.kept_rows=p->kept_rows,
        .constrained_rows=p->masked_rows,.advanced_tokens=p->advanced,.compiled_grammar_estimated_bytes=p->compiled_bytes};return LIE_OK;
}
lie_status lie_grammar_constraint_hold(lie_grammar_constraint *p,lie_error *e) {TRY(owner(p,0,e));if(p->holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar hold count overflow");++p->holds;return LIE_OK;}
lie_status lie_grammar_constraint_release(lie_grammar_constraint *p,lie_error *e) {TRY(owner(p,1,e));if(!p->holds)return fail(e,LIE_INVALID,"Original grammar has no retained loan");--p->holds;return LIE_OK;}
lie_status lie_grammar_constraint_close(lie_grammar_constraint **at,lie_error *e) {
    if(!span(at,sizeof(*at),_Alignof(lie_grammar_constraint *)))return fail(e,LIE_INVALID,"Invalid original grammar close");
    lie_grammar_constraint *p=*at;if(!p)return LIE_OK;
    TRY(owner(p,1,e));if(p->holds || !external(p,at,sizeof(*at),_Alignof(lie_grammar_constraint *)))return fail(e,LIE_INVALID,"Original grammar is retained or close is aliased");
    TRY(lie_xgrammar_matcher_close(&p->matcher,e));lie_grammar_constraint_compiler *c=p->compiler;
    pthread_mutex_lock(&c->lock);--c->refs;pthread_mutex_unlock(&c->lock);free(p);*at=NULL;return LIE_OK;
}
