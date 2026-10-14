/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 engine/grammar.py request_spec readers/refusal, same order.
 * Counted JSON transport admission is separate from inference/HTTP policy. */
#include "lie/grammar_request.h"
#include "json_float.h"
#include "json_document_internal.h"
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef jp_value value;
#define NONE JP_NONE
#define OBJECT JP_OBJECT
#define ARRAY JP_ARRAY
#define STRING JP_STRING
#define INTEGER JP_INTEGER
#define FLOAT JP_FLOAT
#define TRUE_VALUE JP_TRUE
#define FALSE_VALUE JP_FALSE
#define NULL_VALUE JP_NULL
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
static jp_tree tree(lie_grammar_request *p) {
    return (jp_tree){.options={p->options.maximum_nodes,p->options.maximum_depth,p->options.maximum_body_bytes,p->options.maximum_number_bytes,p->options.maximum_body_bytes*2},
        .nodes=p->nodes,.decoded_bytes=p->decoded_bytes,.values=p->values,.sort=p->sort,.sort_scratch=p->sort_scratch,
        .decoded=p->decoded,.number=p->number,.floats=p->floats};
}
static size_t sorted_children(lie_grammar_request *p,uint32_t object) {jp_tree t=tree(p);return jp_sorted_children(&t,object);}
static uint32_t member(lie_grammar_request *p,uint32_t object,const char *key) {jp_tree t=tree(p);return jp_member(&t,object,key);}
static int nonnull(lie_grammar_request *p,uint32_t i) {return i!=NONE && p->values[i].kind!=NULL_VALUE;}
static int truth(lie_grammar_request *p,uint32_t i) {jp_tree t=tree(p);return jp_truth(&t,i);}
static int equal_string(lie_grammar_request *p,uint32_t i,const char *s) {jp_tree t=tree(p);return jp_equal_string(&t,i,s);}
static lie_status write(lie_grammar_request *p,const char *text,size_t n,lie_error *e) {
    if(n>p->options.maximum_spec_bytes-p->spec_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Normalized grammar specification ceiling exceeded");
    memcpy(p->normalized+p->spec_bytes,text,n);p->spec_bytes+=n;return LIE_OK;
}
static lie_status serialize(lie_grammar_request *p,uint32_t i,lie_error *e) {
    jp_tree document=tree(p);size_t written=0;
    lie_status r=jp_json_write(&document,i,p->normalized+p->spec_bytes,p->options.maximum_spec_bytes-p->spec_bytes,&written,e);
    p->spec_bytes+=written;return r;
}
static lie_status read_spec(lie_grammar_request *p,lie_grammar_kind kind,uint32_t i,const char *where,const char *field,lie_error *e) {
    value *v=&p->values[i];p->spec_bytes=0;lie_status r;
    if(kind==LIE_GRAMMAR_JSON_SCHEMA) {
        if(v->kind==STRING) {
            jp_tree document=tree(p);r=jp_parse(&document,p->decoded+v->text,v->text_bytes,&i,e);
            p->nodes=document.nodes;p->decoded_bytes=document.decoded_bytes;
            if(r!=LIE_OK) {
                if(r==LIE_INVALID && e){char why[160];snprintf(why,sizeof(why),"%.159s",e->message);snprintf(e->message,sizeof(e->message),"%s is not valid JSON: %s",where,why);}
                return r;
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
        size_t start=at;uint32_t c;if(!jp_scalar(text,v->text_bytes,&at,&c))return 0;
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
    jp_tree document=tree(p);uint32_t root=NONE;r=jp_parse(&document,body,n,&root,e);
    p->nodes=document.nodes;p->decoded_bytes=document.decoded_bytes;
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
