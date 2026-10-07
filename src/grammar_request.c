/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 engine/grammar.py request_spec readers/refusal, same order.
 * Counted JSON transport admission is separate from inference/HTTP policy. */
#include "lie/grammar_request.h"
#include "json_float.h"
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NONE UINT32_MAX
typedef enum {OBJECT,ARRAY,STRING,INTEGER,FLOAT,TRUE_VALUE,FALSE_VALUE,NULL_VALUE} value_kind;
typedef struct {
    value_kind kind;
    uint32_t first,next,selected,duplicate,zero;
    size_t key,key_bytes,text,text_bytes;
    const char *integer;
    char floating[32];
} value;
struct lie_grammar_request {
    pthread_t owner;
    lie_grammar_request_options options;
    size_t bytes,decoded_bytes,spec_bytes,float_peak;
    uint32_t nodes,holds,present;
    value *values;
    uint32_t *sort,*sort_scratch;
    char *decoded,*normalized,*number;
    void *floats;
    lie_grammar_spec spec;
    const char *field;
};
typedef struct {
    lie_grammar_request *owner;
    const char *text;
    size_t bytes,at;
    lie_status result;
    lie_error *error;
} parser;
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static int span(const void *p,size_t n,size_t align) {
    uintptr_t a=(uintptr_t)p;
    return p && a%align==0 && n<=UINTPTR_MAX-a;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x<=y?y-x<n:x-y<m;
}
static int external(lie_grammar_request *p,const void *out,size_t n,size_t align) {
    return span(out,n,align) && !overlap(p,p->bytes,out,n);
}
static lie_status owner(lie_grammar_request *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Invalid grammar request owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Grammar request belongs to another thread");
    return LIE_OK;
}
static int admitted(const lie_grammar_request_options *o) {
    return o && o->abi_version==1 && o->struct_bytes==sizeof(*o) && o->maximum_nodes &&
        o->maximum_nodes<UINT32_MAX && o->maximum_depth && o->maximum_depth<=256 &&
        o->maximum_body_bytes && o->maximum_body_bytes<=UINT32_MAX && o->maximum_spec_bytes &&
        o->maximum_spec_bytes<=UINT32_MAX && o->maximum_number_bytes && o->maximum_number_bytes<=4300 &&
        o->float_scratch_budget_bytes && o->metadata_budget_bytes;
}
lie_status lie_grammar_request_plan(const lie_grammar_request_options *o,size_t *out,lie_error *e) {
    if(!admitted(o) || !span(out,sizeof(*out),_Alignof(size_t)))return fail(e,LIE_INVALID,"Invalid grammar request admission");
    uint64_t n=sizeof(lie_grammar_request)+_Alignof(max_align_t)-1;
    n+=lie_json_float_storage()+_Alignof(value)-1;
    n+=(uint64_t)o->maximum_nodes*(sizeof(value)+2*sizeof(uint32_t))+(uint64_t)o->maximum_body_bytes*2;
    n+=(uint64_t)o->maximum_spec_bytes+1+o->maximum_number_bytes+1;
    if(n>SIZE_MAX || n>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Grammar request metadata ceiling exceeded");
    *out=(size_t)n;return LIE_OK;
}
static void invalid(parser *s,const char *m) {
    if(s->result==LIE_OK)s->result=fail(s->error,LIE_INVALID,m);
}
static void limited(parser *s,const char *m) {
    if(s->result==LIE_OK)s->result=fail(s->error,LIE_RESOURCE_LIMIT,m);
}
static void whitespace(parser *s) {
    while(s->at<s->bytes) {
        char c=s->text[s->at];
        if(c!=' ' && c!='\t' && c!='\n' && c!='\r')break;
        ++s->at;
    }
}
/* Counted Unicode scalar decoding; never use locale or NUL-terminated keys. */
static int scalar(const char *text,size_t n,size_t *at,uint32_t *out) {
    if(*at>=n)return 0;
    const unsigned char *p=(const unsigned char *)text;
    uint32_t c=p[(*at)++],minimum=0;unsigned more=0;
    if(c<128){*out=c;return 1;}
    if(c>=0xc2 && c<=0xdf){c&=31;more=1;minimum=0x80;}
    else if(c>=0xe0 && c<=0xef){c&=15;more=2;minimum=0x800;}
    else if(c>=0xf0 && c<=0xf4){c&=7;more=3;minimum=0x10000;}
    else return 0;
    if(more>n-*at)return 0;
    while(more--) {unsigned b=p[(*at)++];if((b&0xc0)!=0x80)return 0;c=(c<<6)|(b&63);}
    if(c<minimum || c>0x10ffff || (c>=0xd800 && c<=0xdfff))return 0;
    *out=c;return 1;
}
static int append_decoded(parser *s,const char *text,size_t n) {
    lie_grammar_request *p=s->owner;size_t maximum=p->options.maximum_body_bytes*2;
    if(n>maximum-p->decoded_bytes){limited(s,"Grammar request decoded-text ceiling exceeded");return 0;}
    memcpy(p->decoded+p->decoded_bytes,text,n);p->decoded_bytes+=n;return 1;
}
static int hex4(parser *s,uint32_t *out) {
    if(s->bytes-s->at<4){invalid(s,"Invalid \\uXXXX escape");return 0;}
    uint32_t c=0;
    for(unsigned i=0;i<4;++i) {
        unsigned char b=(unsigned char)s->text[s->at++];unsigned v;
        if(b>='0' && b<='9')v=b-'0';
        else if(b>='a' && b<='f')v=b-'a'+10;
        else if(b>='A' && b<='F')v=b-'A'+10;
        else {invalid(s,"Invalid \\uXXXX escape");return 0;}
        c=(c<<4)|v;
    }
    *out=c;return 1;
}
static int string(parser *s,size_t *offset,size_t *length) {
    lie_grammar_request *p=s->owner;
    if(s->at==s->bytes || s->text[s->at++]!='"'){invalid(s,"Expecting string");return 0;}
    *offset=p->decoded_bytes;
    while(s->at<s->bytes && s->result==LIE_OK) {
        unsigned char c=(unsigned char)s->text[s->at++];
        if(c=='"'){*length=p->decoded_bytes-*offset;return 1;}
        if(c<32){invalid(s,"Invalid control character at");break;}
        if(c=='\\') {
            if(s->at==s->bytes)break;
            char escaped=s->text[s->at++],b=0;
            if(escaped=='"' || escaped=='\\' || escaped=='/')b=escaped;
            else if(escaped=='b')b='\b';else if(escaped=='f')b='\f';
            else if(escaped=='n')b='\n';else if(escaped=='r')b='\r';else if(escaped=='t')b='\t';
            else if(escaped=='u') {
                uint32_t code=0;if(!hex4(s,&code))return 0;
                if(code>=0xd800 && code<=0xdbff) {
                    if(s->bytes-s->at>=6 && s->text[s->at]=='\\' && s->text[s->at+1]=='u') {
                        size_t saved=s->at;s->at+=2;uint32_t low=0;
                        if(!hex4(s,&low))return 0;
                        if(low>=0xdc00 && low<=0xdfff)code=0x10000+((code-0xd800)<<10)+(low-0xdc00);
                        else s->at=saved;
                    }
                }
                if(code>=0xd800 && code<=0xdfff) {
                    s->result=fail(s->error,LIE_UNSUPPORTED,"Lone JSON surrogates are unsupported at the counted UTF8 grammar ABI");return 0;
                }
                char utf8[4];size_t n;
                if(code<128){utf8[0]=(char)code;n=1;}
                else if(code<0x800){utf8[0]=(char)(0xc0|(code>>6));utf8[1]=(char)(0x80|(code&63));n=2;}
                else if(code<0x10000){utf8[0]=(char)(0xe0|(code>>12));utf8[1]=(char)(0x80|((code>>6)&63));utf8[2]=(char)(0x80|(code&63));n=3;}
                else {utf8[0]=(char)(0xf0|(code>>18));utf8[1]=(char)(0x80|((code>>12)&63));utf8[2]=(char)(0x80|((code>>6)&63));utf8[3]=(char)(0x80|(code&63));n=4;}
                if(!append_decoded(s,utf8,n))return 0;
                continue;
            }
            else {invalid(s,"Invalid \\escape");return 0;}
            if(!append_decoded(s,&b,1))return 0;
        }
        else if(c<128){char b=(char)c;if(!append_decoded(s,&b,1))return 0;}
        else {
            size_t begin=s->at-1,end=begin;uint32_t code;
            if(!scalar(s->text,s->bytes,&end,&code)){invalid(s,"Invalid UTF8 in JSON string");return 0;}
            if(!append_decoded(s,s->text+begin,end-begin))return 0;
            s->at=end;
        }
    }
    invalid(s,"Unterminated string starting at");return 0;
}
static int same(lie_grammar_request *p,size_t a,size_t an,size_t b,size_t bn) {
    return an==bn && !memcmp(p->decoded+a,p->decoded+b,an);
}
static int key_compare(lie_grammar_request *,value *,value *);
/* Fixed shared admission scratch, stable key order. This avoids quadratic
 * duplicate-key/unknown-field scans on large schemas without global state. */
static size_t sorted_children(lie_grammar_request *p,uint32_t object) {
    size_t n=0;
    for(uint32_t i=p->values[object].first;i!=NONE;i=p->values[i].next)p->sort[n++]=i;
    uint32_t *input=p->sort,*output=p->sort_scratch;
    for(size_t width=1;width<n;width*=2) {
        for(size_t left=0;left<n;left+=width*2) {
            size_t middle=left+width;if(middle>n)middle=n;
            size_t right=middle+width;if(right>n)right=n;
            size_t a=left,b=middle,at=left;
            while(a<middle && b<right) {
                if(key_compare(p,&p->values[input[a]],&p->values[input[b]])<=0)output[at++]=input[a++];
                else output[at++]=input[b++];
            }
            while(a<middle)output[at++]=input[a++];
            while(b<right)output[at++]=input[b++];
        }
        uint32_t *temporary=input;input=output;output=temporary;
    }
    if(input!=p->sort)memcpy(p->sort,input,n*sizeof(uint32_t));
    return n;
}
static void object_duplicates(lie_grammar_request *p,uint32_t object) {
    size_t n=sorted_children(p,object);
    for(size_t first=0;first<n;) {
        size_t next=first+1;value *v=&p->values[p->sort[first]];
        while(next<n) {
            value *candidate=&p->values[p->sort[next]];
            if(!same(p,v->key,v->key_bytes,candidate->key,candidate->key_bytes))break;
            candidate->duplicate=1;v->selected=p->sort[next++];
        }
        first=next;
    }
}
static uint32_t parse_value(parser *,uint32_t);
static int digit(char c) {return c>='0' && c<='9';}
static uint32_t parse_value(parser *s,uint32_t depth) {
    whitespace(s);lie_grammar_request *p=s->owner;
    if(depth>p->options.maximum_depth){limited(s,"Grammar request nesting ceiling exceeded");return NONE;}
    if(p->nodes==p->options.maximum_nodes){limited(s,"Grammar request node ceiling exceeded");return NONE;}
    if(s->at==s->bytes){invalid(s,"Expecting value");return NONE;}
    uint32_t index=p->nodes++;value *v=&p->values[index];
    *v=(value){.first=NONE,.next=NONE,.selected=index};char c=s->text[s->at];
    if(c=='{' || c=='[') {
        v->kind=c=='{'?OBJECT:ARRAY;char end=c=='{'?'}':']';++s->at;whitespace(s);
        if(s->at<s->bytes && s->text[s->at]==end){++s->at;return index;}
        uint32_t tail=NONE;
        while(s->result==LIE_OK) {
            size_t key=0,key_bytes=0;
            if(v->kind==OBJECT) {
                if(s->at==s->bytes || s->text[s->at]!='"'){invalid(s,"Expecting property name enclosed in double quotes");return NONE;}
                if(!string(s,&key,&key_bytes))return NONE;
                whitespace(s);
                if(s->at==s->bytes || s->text[s->at++]!=':'){invalid(s,"Expecting ':' delimiter");return NONE;}
            }
            uint32_t child=parse_value(s,depth+1);if(child==NONE)return NONE;
            value *cv=&p->values[child];cv->key=key;cv->key_bytes=key_bytes;
            if(tail==NONE)v->first=child;else p->values[tail].next=child;
            tail=child;whitespace(s);
            if(s->at<s->bytes && s->text[s->at]==end) {
                ++s->at;if(v->kind==OBJECT)object_duplicates(p,index);return index;
            }
            if(s->at==s->bytes || s->text[s->at++]!=','){invalid(s,"Expecting ',' delimiter");return NONE;}
            whitespace(s);
        }
        return NONE;
    }
    if(c=='"'){v->kind=STRING;return string(s,&v->text,&v->text_bytes)?index:NONE;}
    const char *literals[]={"true","false","null","NaN","Infinity","-Infinity"};
    for(unsigned i=0;i<6;++i) {
        size_t n=strlen(literals[i]);
        if(n<=s->bytes-s->at && !memcmp(s->text+s->at,literals[i],n)) {
            s->at+=n;
            if(i<3)v->kind=i==0?TRUE_VALUE:(i==1?FALSE_VALUE:NULL_VALUE);
            else {
                if(n>p->options.maximum_number_bytes){limited(s,"Grammar request number ceiling exceeded");return NONE;}
                v->kind=FLOAT;memcpy(v->floating,literals[i],n+1);v->text_bytes=n;
            }
            return index;
        }
    }
    size_t begin=s->at;int is_float=0;
    if(c=='-')++s->at;
    if(s->at==s->bytes || !digit(s->text[s->at])){invalid(s,"Expecting value");return NONE;}
    if(s->text[s->at]=='0')++s->at;
    else while(s->at<s->bytes && digit(s->text[s->at]))++s->at;
    if(s->at<s->bytes && s->text[s->at]=='.') {
        is_float=1;++s->at;
        if(s->at==s->bytes || !digit(s->text[s->at])){invalid(s,"Expecting ',' delimiter");return NONE;}
        while(s->at<s->bytes && digit(s->text[s->at]))++s->at;
    }
    if(s->at<s->bytes && (s->text[s->at]=='e' || s->text[s->at]=='E')) {
        is_float=1;++s->at;
        if(s->at<s->bytes && (s->text[s->at]=='+' || s->text[s->at]=='-'))++s->at;
        if(s->at==s->bytes || !digit(s->text[s->at])){invalid(s,"Expecting ',' delimiter");return NONE;}
        while(s->at<s->bytes && digit(s->text[s->at]))++s->at;
    }
    size_t n=s->at-begin;
    if(n>p->options.maximum_number_bytes){limited(s,"Grammar request number ceiling exceeded");return NONE;}
    if(!is_float) {
        v->kind=INTEGER;v->integer=s->text+begin;v->text_bytes=n;
        v->zero=(n==1 && v->integer[0]=='0') || (n==2 && !memcmp(v->integer,"-0",2));
    }
    else {
        memcpy(p->number,s->text+begin,n);p->number[n]=0;v->kind=FLOAT;double d=0;
        s->result=lie_json_float_format(p->floats,p->number,v->floating,sizeof(v->floating),&v->text_bytes,&d,s->error);
        if(s->result!=LIE_OK)return NONE;
        v->zero=d==0;
    }
    return index;
}
static uint32_t member(lie_grammar_request *p,uint32_t object,const char *key) {
    if(object==NONE || p->values[object].kind!=OBJECT)return NONE;
    size_t n=strlen(key);
    for(uint32_t i=p->values[object].first;i!=NONE;i=p->values[i].next) {
        value *v=&p->values[i];
        if(!v->duplicate && v->key_bytes==n && !memcmp(p->decoded+v->key,key,n))return v->selected;
    }
    return NONE;
}
static int nonnull(lie_grammar_request *p,uint32_t i) {return i!=NONE && p->values[i].kind!=NULL_VALUE;}
static int truth(lie_grammar_request *p,uint32_t i) {
    if(i==NONE)return 0;
    value *v=&p->values[i];
    switch(v->kind) {
    case NULL_VALUE:case FALSE_VALUE:return 0;
    case ARRAY:case OBJECT:return v->first!=NONE;
    case STRING:return v->text_bytes!=0;
    case INTEGER:case FLOAT:return !v->zero;
    default:return 1;
    }
}
static int equal_string(lie_grammar_request *p,uint32_t i,const char *text) {
    return i!=NONE && p->values[i].kind==STRING && p->values[i].text_bytes==strlen(text) &&
        !memcmp(p->decoded+p->values[i].text,text,strlen(text));
}
static lie_status write(lie_grammar_request *p,const char *text,size_t n,lie_error *e) {
    if(n>p->options.maximum_spec_bytes-p->spec_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Normalized grammar specification ceiling exceeded");
    memcpy(p->normalized+p->spec_bytes,text,n);p->spec_bytes+=n;return LIE_OK;
}
#define WRITE(text,n) do {lie_status r=write(p,(text),(n),e);if(r!=LIE_OK)return r;} while(0)
static lie_status quote(lie_grammar_request *p,const char *text,size_t n,lie_error *e) {
    static const char hex[]="0123456789abcdef";
    WRITE("\"",1);
    for(size_t i=0;i<n;++i) {
        unsigned char c=(unsigned char)text[i];const char *short_escape=NULL;
        if(c=='"')short_escape="\\\"";else if(c=='\\')short_escape="\\\\";
        else if(c=='\b')short_escape="\\b";else if(c=='\f')short_escape="\\f";
        else if(c=='\n')short_escape="\\n";else if(c=='\r')short_escape="\\r";else if(c=='\t')short_escape="\\t";
        if(short_escape)WRITE(short_escape,2);
        else if(c<32){char escaped[6]={'\\','u','0','0',hex[c>>4],hex[c&15]};WRITE(escaped,6);}
        else WRITE(text+i,1);
    }
    WRITE("\"",1);return LIE_OK;
}
static lie_status serialize(lie_grammar_request *p,uint32_t i,lie_error *e) {
    value *v=&p->values[i];lie_status r;
    switch(v->kind) {
    case STRING:return quote(p,p->decoded+v->text,v->text_bytes,e);
    case INTEGER:
        if(v->zero){WRITE("0",1);}else WRITE(v->integer,v->text_bytes);
        return LIE_OK;
    case FLOAT:WRITE(v->floating,v->text_bytes);return LIE_OK;
    case TRUE_VALUE:WRITE("true",4);return LIE_OK;
    case FALSE_VALUE:WRITE("false",5);return LIE_OK;
    case NULL_VALUE:WRITE("null",4);return LIE_OK;
    case ARRAY:case OBJECT: {
        int object=v->kind==OBJECT,first=1;WRITE(object?"{":"[",1);
        for(uint32_t child=v->first;child!=NONE;child=p->values[child].next) {
            value *c=&p->values[child];if(object && c->duplicate)continue;
            if(!first)WRITE(", ",2);
            first=0;
            if(object) {
                r=quote(p,p->decoded+c->key,c->key_bytes,e);if(r!=LIE_OK)return r;
                WRITE(": ",2);
            }
            r=serialize(p,object?c->selected:child,e);if(r!=LIE_OK)return r;
        }
        WRITE(object?"}":"]",1);return LIE_OK;
    }
    }
    return fail(e,LIE_INVALID,"Invalid normalized grammar node");
}
static lie_status read_spec(lie_grammar_request *p,lie_grammar_kind kind,uint32_t i,const char *where,const char *field,lie_error *e) {
    value *v=&p->values[i];p->spec_bytes=0;lie_status r;
    if(kind==LIE_GRAMMAR_JSON_SCHEMA) {
        if(v->kind==STRING) {
            parser s={p,p->decoded+v->text,v->text_bytes,0,LIE_OK,e};i=parse_value(&s,1);whitespace(&s);
            if(s.result==LIE_OK && s.at!=s.bytes)invalid(&s,"Extra data");
            if(s.result!=LIE_OK) {
                if(s.result==LIE_INVALID && e){char why[160];snprintf(why,sizeof(why),"%.159s",e->message);snprintf(e->message,sizeof(e->message),"%s is not valid JSON: %s",where,why);}
                return s.result;
            }
            v=&p->values[i];
        }
        if(v->kind==TRUE_VALUE)r=write(p,"{}",2,e);
        else if(v->kind==OBJECT)r=serialize(p,i,e);
        else {if(e)snprintf(e->message,sizeof(e->message),"%s must be a JSON schema object",where);return LIE_INVALID;}
    }
    else if(kind==LIE_GRAMMAR_CHOICE) {
        if(v->kind!=ARRAY || v->first==NONE)goto bad_choices;
        for(uint32_t child=v->first;child!=NONE;child=p->values[child].next) {
            value *c=&p->values[child];if(c->kind!=STRING || !c->text_bytes)goto bad_choices;
        }
        r=serialize(p,i,e);
    }
    else {
        if(v->kind!=STRING || !v->text_bytes) {
            if(e)snprintf(e->message,sizeof(e->message),"%s must be a non-empty string",where);
            return LIE_INVALID;
        }
        r=write(p,p->decoded+v->text,v->text_bytes,e);
    }
    if(r!=LIE_OK)return r;
    p->present=1;p->field=field;p->spec.kind=kind;return LIE_OK;
bad_choices:
    if(e)snprintf(e->message,sizeof(e->message),"%s must be a non-empty list of non-empty strings",where);
    return LIE_INVALID;
}
static void json_spec(lie_grammar_request *p,const char *field) {p->present=1;p->field=field;p->spec.kind=LIE_GRAMMAR_JSON;}
static int given(lie_grammar_request *p,uint32_t i) {return nonnull(p,i) && p->values[i].kind!=FALSE_VALUE;}
static int key_is(lie_grammar_request *p,value *v,const char *key) {
    size_t n=strlen(key);return v->key_bytes==n && !memcmp(p->decoded+v->key,key,n);
}
static int key_compare(lie_grammar_request *p,value *a,value *b) {
    size_t n=a->key_bytes<b->key_bytes?a->key_bytes:b->key_bytes;
    int c=memcmp(p->decoded+a->key,p->decoded+b->key,n);
    if(c)return c;
    return a->key_bytes<b->key_bytes?-1:(a->key_bytes>b->key_bytes?1:0);
}
static int known_key(lie_grammar_request *p,value *v) {
    return key_is(p,v,"json") || key_is(p,v,"regex") || key_is(p,v,"choice") || key_is(p,v,"grammar") || key_is(p,v,"json_object");
}
static lie_status request_spec(lie_grammar_request *p,uint32_t root,lie_error *e) {
    uint32_t rf=member(p,root,"response_format");
    if(nonnull(p,rf)) {
        if(p->values[rf].kind!=OBJECT)return fail(e,LIE_INVALID,"response_format must be an object such as {\"type\": \"json_object\"}");
        uint32_t type=member(p,rf,"type");
        if(equal_string(p,type,"json_object")){json_spec(p,"response_format");return LIE_OK;}
        if(equal_string(p,type,"json_schema")) {
            uint32_t js=member(p,rf,"json_schema"),schema=member(p,js,"schema");
            if(js==NONE || p->values[js].kind!=OBJECT || !nonnull(p,schema))
                return fail(e,LIE_INVALID,"response_format json_schema needs json_schema.schema (a JSON schema object)");
            return read_spec(p,LIE_GRAMMAR_JSON_SCHEMA,schema,"response_format json_schema.schema","response_format",e);
        }
        if(!equal_string(p,type,"text"))return fail(e,LIE_INVALID,"response_format type must be text, json_object or json_schema");
    }
    const char *guided[]={"guided_json","guided_regex","guided_choice","guided_grammar"};
    const lie_grammar_kind kinds[]={LIE_GRAMMAR_JSON_SCHEMA,LIE_GRAMMAR_REGEX,LIE_GRAMMAR_CHOICE,LIE_GRAMMAR_EBNF};
    for(unsigned j=0;j<4;++j) {
        uint32_t i=member(p,root,guided[j]);
        if(nonnull(p,i))return read_spec(p,kinds[j],i,guided[j],guided[j],e);
    }
    uint32_t so=member(p,root,"structured_outputs");
    if(!nonnull(p,so))return LIE_OK;
    if(p->values[so].kind!=OBJECT)return fail(e,LIE_INVALID,"structured_outputs must be an object such as {\"json\": {...}}");
    /* Unknown given keys are refused before selecting any known key. */
    int unknown=0;char diagnostic[256]="structured_outputs ";size_t at=strlen(diagnostic);
    size_t children=sorted_children(p,so);
    for(size_t j=0;j<children;++j) {
        value *v=&p->values[p->sort[j]];
        if(v->duplicate || !given(p,v->selected) || known_key(p,v))continue;
        if(unknown && at+2<sizeof(diagnostic)){memcpy(diagnostic+at,", ",2);at+=2;}
        size_t available=sizeof(diagnostic)-at-1,n=v->key_bytes<available?v->key_bytes:available;
        if(n){memcpy(diagnostic+at,p->decoded+v->key,n);at+=n;}
        diagnostic[at]=0;unknown=1;
    }
    if(unknown) {
        if(e)snprintf(e->message,sizeof(e->message),"%.153s is not supported: use json, json_object, regex, choice or grammar",diagnostic);
        return LIE_INVALID;
    }
    const char *known[]={"choice","grammar","json","regex"};
    const lie_grammar_kind ordered[]={LIE_GRAMMAR_CHOICE,LIE_GRAMMAR_EBNF,LIE_GRAMMAR_JSON_SCHEMA,LIE_GRAMMAR_REGEX};
    for(unsigned j=0;j<4;++j) {
        uint32_t i=member(p,so,known[j]);
        if(given(p,i)) {
            char where[40];snprintf(where,sizeof(where),"structured_outputs.%s",known[j]);
            return read_spec(p,ordered[j],i,where,"structured_outputs",e);
        }
    }
    if(truth(p,member(p,so,"json_object")))json_spec(p,"structured_outputs");
    return LIE_OK;
}
/* Exact CPython Unicode whitespace set used by str.strip(), not locale. */
static int strip_space(uint32_t c) {
    return (c>=9 && c<=13) || (c>=0x1c && c<=0x20) || c==0x85 || c==0xa0 || c==0x1680 ||
        (c>=0x2000 && c<=0x200a) || c==0x2028 || c==0x2029 || c==0x202f || c==0x205f || c==0x3000;
}
static int stripped_lower(lie_grammar_request *p,uint32_t i,const char *word) {
    if(i==NONE || p->values[i].kind!=STRING)return 0;
    value *v=&p->values[i];const char *text=p->decoded+v->text;
    size_t at=0,first=0,last=0;int begun=0;
    while(at<v->text_bytes) {
        size_t start=at;uint32_t c;if(!scalar(text,v->text_bytes,&at,&c))return 0;
        if(!strip_space(c)){if(!begun)first=start;begun=1;last=at;}
    }
    if(!begun || last-first!=strlen(word))return 0;
    for(size_t j=first;j<last;++j) {
        unsigned char c=(unsigned char)text[j];if(c>='A' && c<='Z')c=(unsigned char)(c-'A'+'a');
        if(c!=(unsigned char)word[j-first])return 0;
    }
    return 1;
}
static int requires_call(lie_grammar_request *p,uint32_t i) {
    if(i==NONE)return 0;
    if(p->values[i].kind==STRING)return stripped_lower(p,i,"required");
    if(p->values[i].kind!=OBJECT)return 0;
    uint32_t type=member(p,i,"type");if(!truth(p,type))type=member(p,i,"mode");
    if(stripped_lower(p,type,"required"))return 1;
    uint32_t function=member(p,i,"function");
    return stripped_lower(p,type,"function") && function!=NONE && p->values[function].kind==OBJECT;
}
static uintptr_t aligned(uintptr_t p,size_t a) {return (p+a-1)&~(uintptr_t)(a-1);}
lie_status lie_grammar_request_parse(const lie_grammar_request_options *o,const char *body,size_t n,lie_grammar_request **out,lie_error *e) {
    size_t bytes=0;
    if(!admitted(o) || !span(out,sizeof(*out),_Alignof(lie_grammar_request *)) || *out ||
       !span(body,n,1) || !n || n>o->maximum_body_bytes || overlap(body,n,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid counted grammar request input");
    lie_status r=lie_grammar_request_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    lie_grammar_request *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Grammar request arena allocation failed");
    p->owner=pthread_self();p->options=*o;p->bytes=bytes;
    uintptr_t at=aligned((uintptr_t)(p+1),_Alignof(max_align_t));p->floats=(void *)at;
    at=aligned(at+lie_json_float_storage(),_Alignof(value));p->values=(value *)at;
    at+=(size_t)o->maximum_nodes*sizeof(value);p->sort=(uint32_t *)at;at+=(size_t)o->maximum_nodes*sizeof(uint32_t);
    p->sort_scratch=(uint32_t *)at;at+=(size_t)o->maximum_nodes*sizeof(uint32_t);
    p->decoded=(char *)at;at+=o->maximum_body_bytes*2;
    p->normalized=(char *)at;at+=o->maximum_spec_bytes+1;p->number=(char *)at;
    r=lie_json_float_init(p->floats,o->float_scratch_budget_bytes,e);
    if(r!=LIE_OK){free(p);return r;}
    parser s={p,body,n,0,LIE_OK,e};uint32_t root=parse_value(&s,1);whitespace(&s);r=s.result;
    if(r==LIE_OK && s.at!=n)r=fail(e,LIE_INVALID,"Extra data");
    if(r==LIE_OK && (root==NONE || p->values[root].kind!=OBJECT))r=fail(e,LIE_INVALID,"Grammar request body must be an object");
    if(r==LIE_OK)r=request_spec(p,root,e);
    if(r==LIE_OK && p->present && truth(p,member(p,root,"tools")) && requires_call(p,member(p,root,"tool_choice"))) {
        if(e)snprintf(e->message,sizeof(e->message),"%s cannot be combined with tool_choice \"required\" or a named function: send one",p->field);
        r=LIE_INVALID;
    }
    p->float_peak=lie_json_float_peak(p->floats);lie_json_float_close(p->floats);
    if(r!=LIE_OK){free(p);return r;}
    p->normalized[p->spec_bytes]=0;p->spec.text=p->normalized;p->spec.text_bytes=p->spec_bytes;
    /* No request body or schema-string input loans survive admission. */
    memset(p->values,0,(size_t)o->maximum_nodes*sizeof(value));*out=p;return LIE_OK;
}
lie_status lie_grammar_request_get(lie_grammar_request *p,const lie_grammar_spec **out,const char **field,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!external(p,out,sizeof(*out),_Alignof(lie_grammar_spec *)) ||
       !external(p,field,sizeof(*field),_Alignof(char *)) || overlap(out,sizeof(*out),field,sizeof(*field)))
        return fail(e,LIE_INVALID,"Invalid grammar request output loans");
    *out=p->present?&p->spec:NULL;*field=p->present?p->field:NULL;return LIE_OK;
}
lie_status lie_grammar_request_snapshot(lie_grammar_request *p,lie_grammar_request_status *out,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!external(p,out,sizeof(*out),_Alignof(lie_grammar_request_status)))return fail(e,LIE_INVALID,"Invalid grammar request snapshot");
    *out=(lie_grammar_request_status){.present=p->present,.nodes=p->nodes,.holds=p->holds,.metadata_bytes=p->bytes,
        .spec_bytes=p->spec_bytes,.float_scratch_peak_bytes=p->float_peak,.kind=p->spec.kind,.field=p->field};return LIE_OK;
}
lie_status lie_grammar_request_hold(lie_grammar_request *p,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(p->holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Grammar request hold counter exhausted");
    ++p->holds;return LIE_OK;
}
lie_status lie_grammar_request_release(lie_grammar_request *p,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!p->holds)return fail(e,LIE_INVALID,"Grammar request has no held loan");
    --p->holds;return LIE_OK;
}
lie_status lie_grammar_request_close(lie_grammar_request **at,lie_error *e) {
    if(!span(at,sizeof(*at),_Alignof(lie_grammar_request *)))return fail(e,LIE_INVALID,"Invalid grammar request close");
    lie_grammar_request *p=*at;if(!p)return LIE_OK;
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!external(p,at,sizeof(*at),_Alignof(lie_grammar_request *)) || p->holds)
        return fail(e,LIE_INVALID,"Grammar request still has held loans or an aliased close");
    free(p);*at=NULL;return LIE_OK;
}
