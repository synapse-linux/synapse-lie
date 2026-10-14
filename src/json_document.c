/* SPDX-License-Identifier: MIT */
/* Shared bounded syntax/duplicate/numeric reader extracted without changing
 * original grammar parser algorithms. Callers own arenas and float scratch. */
#include "json_document_internal.h"
#include "json_float.h"
#include <stdio.h>
#include <string.h>
typedef struct {
    jp_tree *owner;
    const char *text;
    size_t bytes,at;
    lie_status result;
    lie_error *error;
} parser;
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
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
int jp_scalar(const char *text,size_t n,size_t *at,uint32_t *out) {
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
    jp_tree *p=s->owner;size_t maximum=p->options.maximum_decoded_bytes;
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
    jp_tree *p=s->owner;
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
            if(!jp_scalar(s->text,s->bytes,&end,&code)){invalid(s,"Invalid UTF8 in JSON string");return 0;}
            if(!append_decoded(s,s->text+begin,end-begin))return 0;
            s->at=end;
        }
    }
    invalid(s,"Unterminated string starting at");return 0;
}
static int same(jp_tree *p,size_t a,size_t an,size_t b,size_t bn) {
    return an==bn && !memcmp(p->decoded+a,p->decoded+b,an);
}
static int key_compare(jp_tree *,jp_value *,jp_value *);
/* Fixed shared admission scratch, stable key order. This avoids quadratic
 * duplicate-key/unknown-field scans on large schemas without global state. */
size_t jp_sorted_children(jp_tree *p,uint32_t object) {
    size_t n=0;
    for(uint32_t i=p->values[object].first;i!=JP_NONE;i=p->values[i].next)p->sort[n++]=i;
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
static void object_duplicates(jp_tree *p,uint32_t object) {
    size_t n=jp_sorted_children(p,object);
    for(size_t first=0;first<n;) {
        size_t next=first+1;jp_value *v=&p->values[p->sort[first]];
        while(next<n) {
            jp_value *candidate=&p->values[p->sort[next]];
            if(!same(p,v->key,v->key_bytes,candidate->key,candidate->key_bytes))break;
            candidate->duplicate=1;v->selected=p->sort[next++];
        }
        first=next;
    }
}
static uint32_t parse_value(parser *,uint32_t);
static int digit(char c) {return c>='0' && c<='9';}
static uint32_t parse_value(parser *s,uint32_t depth) {
    whitespace(s);jp_tree *p=s->owner;
    if(depth>p->options.maximum_depth){limited(s,"Grammar request nesting ceiling exceeded");return JP_NONE;}
    if(p->nodes==p->options.maximum_nodes){limited(s,"Grammar request node ceiling exceeded");return JP_NONE;}
    if(s->at==s->bytes){invalid(s,"Expecting value");return JP_NONE;}
    uint32_t index=p->nodes++;jp_value *v=&p->values[index];
    *v=(jp_value){.first=JP_NONE,.next=JP_NONE,.selected=index};char c=s->text[s->at];
    if(c=='{' || c=='[') {
        v->kind=c=='{'?JP_OBJECT:JP_ARRAY;char end=c=='{'?'}':']';++s->at;whitespace(s);
        if(s->at<s->bytes && s->text[s->at]==end){++s->at;return index;}
        uint32_t tail=JP_NONE;
        while(s->result==LIE_OK) {
            size_t key=0,key_bytes=0;
            if(v->kind==JP_OBJECT) {
                if(s->at==s->bytes || s->text[s->at]!='"'){invalid(s,"Expecting property name enclosed in double quotes");return JP_NONE;}
                if(!string(s,&key,&key_bytes))return JP_NONE;
                whitespace(s);
                if(s->at==s->bytes || s->text[s->at++]!=':'){invalid(s,"Expecting ':' delimiter");return JP_NONE;}
            }
            uint32_t child=parse_value(s,depth+1);if(child==JP_NONE)return JP_NONE;
            jp_value *cv=&p->values[child];cv->key=key;cv->key_bytes=key_bytes;
            if(tail==JP_NONE)v->first=child;else p->values[tail].next=child;
            tail=child;whitespace(s);
            if(s->at<s->bytes && s->text[s->at]==end) {
                ++s->at;if(v->kind==JP_OBJECT)object_duplicates(p,index);return index;
            }
            if(s->at==s->bytes || s->text[s->at++]!=','){invalid(s,"Expecting ',' delimiter");return JP_NONE;}
            whitespace(s);
        }
        return JP_NONE;
    }
    if(c=='"'){v->kind=JP_STRING;return string(s,&v->text,&v->text_bytes)?index:JP_NONE;}
    const char *literals[]={"true","false","null","NaN","Infinity","-Infinity"};
    for(unsigned i=0;i<6;++i) {
        size_t n=strlen(literals[i]);
        if(n<=s->bytes-s->at && !memcmp(s->text+s->at,literals[i],n)) {
            s->at+=n;
            if(i<3)v->kind=i==0?JP_TRUE:(i==1?JP_FALSE:JP_NULL);
            else {
                if(n>p->options.maximum_number_bytes){limited(s,"Grammar request number ceiling exceeded");return JP_NONE;}
                v->kind=JP_FLOAT;memcpy(v->floating,literals[i],n+1);v->text_bytes=n;
            }
            return index;
        }
    }
    size_t begin=s->at;int is_float=0;
    if(c=='-')++s->at;
    if(s->at==s->bytes || !digit(s->text[s->at])){invalid(s,"Expecting value");return JP_NONE;}
    if(s->text[s->at]=='0')++s->at;
    else while(s->at<s->bytes && digit(s->text[s->at]))++s->at;
    if(s->at<s->bytes && s->text[s->at]=='.') {
        is_float=1;++s->at;
        if(s->at==s->bytes || !digit(s->text[s->at])){invalid(s,"Expecting ',' delimiter");return JP_NONE;}
        while(s->at<s->bytes && digit(s->text[s->at]))++s->at;
    }
    if(s->at<s->bytes && (s->text[s->at]=='e' || s->text[s->at]=='E')) {
        is_float=1;++s->at;
        if(s->at<s->bytes && (s->text[s->at]=='+' || s->text[s->at]=='-'))++s->at;
        if(s->at==s->bytes || !digit(s->text[s->at])){invalid(s,"Expecting ',' delimiter");return JP_NONE;}
        while(s->at<s->bytes && digit(s->text[s->at]))++s->at;
    }
    size_t n=s->at-begin;
    if(n>p->options.maximum_number_bytes){limited(s,"Grammar request number ceiling exceeded");return JP_NONE;}
    if(!is_float) {
        v->kind=JP_INTEGER;v->integer=s->text+begin;v->text_bytes=n;
        v->zero=(n==1 && v->integer[0]=='0') || (n==2 && !memcmp(v->integer,"-0",2));
    }
    else {
        memcpy(p->number,s->text+begin,n);p->number[n]=0;v->kind=JP_FLOAT;double d=0;
        s->result=lie_json_float_format(p->floats,p->number,v->floating,sizeof(v->floating),&v->text_bytes,&d,s->error);
        if(s->result!=LIE_OK)return JP_NONE;
        v->zero=d==0;
    }
    return index;
}
uint32_t jp_member(const jp_tree *p,uint32_t object,const char *key) {
    if(object==JP_NONE || p->values[object].kind!=JP_OBJECT)return JP_NONE;
    size_t n=strlen(key);
    for(uint32_t i=p->values[object].first;i!=JP_NONE;i=p->values[i].next) {
        jp_value *v=&p->values[i];
        if(!v->duplicate && v->key_bytes==n && !memcmp(p->decoded+v->key,key,n))return v->selected;
    }
    return JP_NONE;
}
int jp_truth(const jp_tree *p,uint32_t i) {
    if(i==JP_NONE)return 0;
    jp_value *v=&p->values[i];
    switch(v->kind) {
    case JP_NULL:case JP_FALSE:return 0;
    case JP_ARRAY:case JP_OBJECT:return v->first!=JP_NONE;
    case JP_STRING:return v->text_bytes!=0;
    case JP_INTEGER:case JP_FLOAT:return !v->zero;
    default:return 1;
    }
}
int jp_equal_string(const jp_tree *p,uint32_t i,const char *text) {
    return i!=JP_NONE && p->values[i].kind==JP_STRING && p->values[i].text_bytes==strlen(text) &&
        !memcmp(p->decoded+p->values[i].text,text,strlen(text));
}
static int key_compare(jp_tree *p,jp_value *a,jp_value *b) {
    size_t n=a->key_bytes<b->key_bytes?a->key_bytes:b->key_bytes;
    int c=memcmp(p->decoded+a->key,p->decoded+b->key,n);
    if(c)return c;
    return a->key_bytes<b->key_bytes?-1:(a->key_bytes>b->key_bytes?1:0);
}
lie_status jp_parse(jp_tree *p,const char *body,size_t n,uint32_t *root,lie_error *e) {
    parser s={p,body,n,0,LIE_OK,e};uint32_t index=parse_value(&s,1);whitespace(&s);
    if(s.result==LIE_OK && s.at!=n)return fail(e,LIE_INVALID,"Extra data");
    if(s.result!=LIE_OK)return s.result;
    *root=index;return LIE_OK;
}
typedef struct {
    jp_value *values;char *decoded,*normalized;size_t spec_bytes;
    struct {size_t maximum_spec_bytes;} options;
} json_writer;
static lie_status json_write(json_writer *p,const char *text,size_t n,lie_error *e) {
    if(n>p->options.maximum_spec_bytes-p->spec_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Normalized grammar specification ceiling exceeded");
    memcpy(p->normalized+p->spec_bytes,text,n);p->spec_bytes+=n;return LIE_OK;
}
#define WRITE(text,n) do {lie_status r=json_write(p,(text),(n),e);if(r!=LIE_OK)return r;} while(0)
static lie_status json_quote(json_writer *p,const char *text,size_t n,lie_error *e) {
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
static lie_status json_serialize(json_writer *p,uint32_t i,lie_error *e) {
    jp_value *v=&p->values[i];lie_status r;
    switch(v->kind) {
    case JP_STRING:return json_quote(p,p->decoded+v->text,v->text_bytes,e);
    case JP_INTEGER:
        if(v->zero){WRITE("0",1);}else WRITE(v->integer,v->text_bytes);
        return LIE_OK;
    case JP_FLOAT:WRITE(v->floating,v->text_bytes);return LIE_OK;
    case JP_TRUE:WRITE("true",4);return LIE_OK;
    case JP_FALSE:WRITE("false",5);return LIE_OK;
    case JP_NULL:WRITE("null",4);return LIE_OK;
    case JP_ARRAY:case JP_OBJECT: {
        int object=v->kind==JP_OBJECT,first=1;WRITE(object?"{":"[",1);
        for(uint32_t child=v->first;child!=JP_NONE;child=p->values[child].next) {
            jp_value *c=&p->values[child];if(object && c->duplicate)continue;
            if(!first)WRITE(", ",2);
            first=0;
            if(object) {
                r=json_quote(p,p->decoded+c->key,c->key_bytes,e);if(r!=LIE_OK)return r;
                WRITE(": ",2);
            }
            r=json_serialize(p,object?c->selected:child,e);if(r!=LIE_OK)return r;
        }
        WRITE(object?"}":"]",1);return LIE_OK;
    }
    }
    return fail(e,LIE_INVALID,"Invalid normalized grammar node");
}
#undef WRITE
lie_status jp_json_write(jp_tree *tree,uint32_t node,char *out,size_t capacity,size_t *bytes,lie_error *e) {
    json_writer writer={.values=tree->values,.decoded=tree->decoded,.normalized=out,.options={capacity}};
    lie_status r=json_serialize(&writer,node,e);*bytes=writer.spec_bytes;return r;
}
