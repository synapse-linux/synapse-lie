/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "model_json.h"
#include "weight_json.h"
#include <errno.h>
#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { json input; mj_document *doc; locale_t numeric; } parser;
void mj_close(mj_document *doc) {
    if (!doc) return;
    for (uint32_t i=0;i<doc->count;++i) { free(doc->values[i].key);free(doc->values[i].text); }
    free(doc->values);*doc=(mj_document){0};
}
static bool literal(json *j,const char *s) {
    size_t n=strlen(s);space(j);
    if ((size_t)(j->end-j->p)<n || memcmp(j->p,s,n)) return false;
    j->p+=n;return true;
}
static bool numeric(parser *p,mj_value *v) {
    json *j=&p->input;const unsigned char *start=j->p;bool whole=true;
    if (j->p<j->end && *j->p=='-') { whole=false;++j->p; }
    if (j->p==j->end) return false;
    if (*j->p=='0') ++j->p;
    else {
        if (*j->p<'1' || *j->p>'9') return false;
        do { ++j->p; } while (j->p<j->end && *j->p>='0' && *j->p<='9');
    }
    if (j->p<j->end && *j->p=='.') {
        whole=false;++j->p;const unsigned char *digits=j->p;
        while (j->p<j->end && *j->p>='0' && *j->p<='9') ++j->p;
        if (j->p==digits) return false;
    }
    if (j->p<j->end && (*j->p=='e' || *j->p=='E')) {
        whole=false;++j->p;
        if (j->p<j->end && (*j->p=='+' || *j->p=='-')) ++j->p;
        const unsigned char *digits=j->p;
        while (j->p<j->end && *j->p>='0' && *j->p<='9') ++j->p;
        if (j->p==digits) return false;
    }
    size_t n=(size_t)(j->p-start);char text[128];
    if (n>=sizeof(text)) return false;
    memcpy(text,start,n);text[n]=0;
    errno=0;char *end=NULL;v->number=strtod_l(text,&end,p->numeric);
    if (errno || !isfinite(v->number) || end!=text+n) return false;
    if (whole) { json integer={start,j->p};if (!number(&integer,&v->integer) || integer.p!=integer.end) return false;v->is_uint=1; }
    return true;
}
static bool value(parser *p,unsigned depth,uint32_t *out) {
    mj_document *d=p->doc;json *j=&p->input;
    if (depth>32 || d->count==MJ_LIMIT) return false;
    if (d->count==d->capacity) {
        uint32_t capacity=d->capacity?2*d->capacity:64;
        mj_value *next=realloc(d->values,(size_t)capacity*sizeof(*next));
        if (!next) return false;
        d->values=next;d->capacity=capacity;
    }
    uint32_t index=d->count++;
    d->values[index]=(mj_value){.first=MJ_NONE,.next=MJ_NONE};*out=index;
    space(j);if (j->p==j->end) return false;
    unsigned char c=*j->p;
    if (c=='{' || c=='[') {
        bool object=c=='{';unsigned char stop=object?'}':']';++j->p;
        d->values[index].kind=object?MJ_OBJECT:MJ_ARRAY;
        if (take(j,stop)) return true;
        uint32_t previous=MJ_NONE;
        do {
            char key[512];char *owned=NULL;
            if (object) {
                if (!string(j,key,sizeof(key)) || !take(j,':')) return false;
                for (uint32_t at=d->values[index].first;at!=MJ_NONE;at=d->values[at].next)
                    if (!strcmp(d->values[at].key,key)) return false;
                owned=strdup(key);if (!owned) return false;
            }
            uint32_t child;
            if (!value(p,depth+1,&child)) { free(owned);return false; }
            d->values[child].key=owned;
            if (previous==MJ_NONE) d->values[index].first=child;
            else d->values[previous].next=child;
            previous=child;++d->values[index].count;
            if (take(j,stop)) return true;
        } while (take(j,','));
        return false;
    }
    mj_value *v=&d->values[index];
    if (c=='"') {
        char text[4096];v->kind=MJ_STRING;
        if (!string(j,text,sizeof(text))) return false;
        v->text=strdup(text);return v->text!=NULL;
    }
    if (c=='t' || c=='f') { v->kind=MJ_BOOL;v->integer=c=='t';return literal(j,c=='t'?"true":"false"); }
    if (c=='n') { v->kind=MJ_NULL;return literal(j,"null"); }
    v->kind=MJ_NUMBER;return numeric(p,v);
}
lie_status mj_parse(const void *raw,size_t bytes,mj_document *out,lie_error *e) {
    if (!raw || !bytes || bytes>1024u*1024u || !out || out->values || out->count) {
        if (e) snprintf(e->message,sizeof(e->message),"Invalid bounded configuration JSON input");
        return LIE_INVALID;
    }
    parser p={{raw,(const unsigned char *)raw+bytes},out,newlocale(LC_NUMERIC_MASK,"C",(locale_t)0)};
    if (!p.numeric) return LIE_RESOURCE_LIMIT;
    uint32_t root;bool ok=value(&p,0,&root);space(&p.input);freelocale(p.numeric);
    if (!ok || p.input.p!=p.input.end || out->values[0].kind!=MJ_OBJECT) {
        mj_close(out);
        if (e) snprintf(e->message,sizeof(e->message),"Malformed, duplicate or oversized configuration JSON");
        return LIE_INVALID;
    }
    return LIE_OK;
}
const mj_value *mj_member(const mj_document *d,const mj_value *object,const char *key) {
    if (!d || !object || object->kind!=MJ_OBJECT || !key) return NULL;
    for (uint32_t at=object->first;at!=MJ_NONE;at=d->values[at].next)
        if (!strcmp(d->values[at].key,key)) return &d->values[at];
    return NULL;
}
const mj_value *mj_at(const mj_document *d,const mj_value *array,uint32_t index) {
    if (!d || !array || array->kind!=MJ_ARRAY) return NULL;
    uint32_t at=array->first;
    while (at!=MJ_NONE && index--) at=d->values[at].next;
    return at==MJ_NONE?NULL:&d->values[at];
}
