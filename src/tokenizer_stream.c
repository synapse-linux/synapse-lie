/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* C17 translation of TensorFold v0.6.1 CUDA StreamDecoder/StopStrings and
 * server StopPolicy.visible, 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
 * Copyright 2026 TensorFold contributors. Retain third_party/tensorfold-v061-path
 * LICENSE/NOTICE. Native bounded resource/loan adaptation: Synapse (MIT).
 * No worker is added. */
#include "lie/tokenizer_stream.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_tokenizer_stream {
    pthread_t creator;const lie_tokenizer_decoder *decoder;
    int32_t *ids,*skip;uint32_t count,prefix,read,limit,skip_count;
    char *text;size_t used,capacity;uint64_t owned;
};
typedef struct {char *data;size_t bytes;} stop_string;
struct lie_tokenizer_stops {
    pthread_t creator;const lie_tokenizer_decoder *decoder;
    stop_string *strings;uint32_t count,skip_count;int32_t *skip;
    size_t tail;uint64_t owned;
};
static lie_status fail(lie_error *e,lie_status r,const char *s) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",s);
    return r;
}
static bool span(const void *p,size_t n,size_t align) {
    return p && (uintptr_t)p%align==0 && n<=UINTPTR_MAX-(uintptr_t)p;
}
static bool overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return n && m && (x<=y?y-x<n:x-y<m);
}
static bool id_span(const int32_t *p,uint32_t n) {
    return (uint64_t)n*sizeof(*p)<=SIZE_MAX && (!n || span(p,(size_t)n*sizeof(*p),_Alignof(int32_t)));
}
static bool skipped(const int32_t *skip,uint32_t n,int32_t id) {
    for(uint32_t i=0;i<n;++i)if(skip[i]==id)return true;
    return false;
}
static bool ids_valid(const int32_t *p,uint32_t n) {
    if(!id_span(p,n))return false;
    for(uint32_t i=0;i<n;++i)if(p[i]<0)return false;
    return true;
}
static bool account(uint64_t *total,uint64_t n,uint64_t limit) {
    if(*total>limit || n>limit-*total)return false;
    *total+=n;return true;
}
static unsigned width(unsigned char c) {
    return c<128?1:c>=0xc2 && c<=0xdf?2:c>=0xe0 && c<=0xef?3:c>=0xf0 && c<=0xf4?4:0;
}
static bool characters(const char *text,size_t bytes,size_t *count) {
    const unsigned char *p=(const unsigned char *)text;size_t at=0,n=0;
    if(bytes && !span(text,bytes,1))return false;
    while(at<bytes) {
        unsigned w=width(p[at]);if(!w || w>bytes-at)return false;
        for(unsigned i=1;i<w;++i) {
            unsigned char c=p[at+i];
            if(c<128 || c>191 || (i==1 && ((p[at]==0xe0 && c<0xa0) || (p[at]==0xed && c>=0xa0) ||
                (p[at]==0xf0 && c<0x90) || (p[at]==0xf4 && c>=0x90))))return false;
        }
        at+=w;++n;
    }
    *count=n;return true;
}
/* Called only for validated UTF8. Python str offsets count codepoints, not bytes. */
static size_t character_offset(const char *s,size_t bytes,size_t count) {
    size_t at=0;
    while(at<bytes && count){at+=width((unsigned char)s[at]);--count;}
    return at;
}
static bool stream_alias(const lie_tokenizer_stream *p,const void *loan,size_t bytes) {
    return overlap(loan,bytes,p,sizeof(*p)) || overlap(loan,bytes,p->ids,(size_t)p->limit*sizeof(*p->ids)) ||
        overlap(loan,bytes,p->skip,(size_t)p->skip_count*sizeof(*p->skip)) || overlap(loan,bytes,p->text,p->capacity);
}
static lie_status stream_owner(const lie_tokenizer_stream *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing tokenizer stream owner");
    if(!pthread_equal(p->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Tokenizer stream requires its creator");
    return LIE_OK;
}
static void stream_release(lie_tokenizer_stream *p) {
    if(p){free(p->ids);free(p->skip);free(p->text);free(p);}
}
lie_status lie_tokenizer_stream_create(const lie_tokenizer_decoder *decoder,const int32_t *skip,uint32_t count,
    const lie_tokenizer_stream_options *v,lie_tokenizer_stream **out,lie_error *e) {
    if(!decoder || !v || !out || *out || v->abi_version!=LIE_TOKENIZER_STREAM_ABI || v->struct_bytes!=sizeof(*v) ||
       !v->max_tokens || !ids_valid(skip,count))return fail(e,LIE_INVALID,"Invalid tokenizer stream options or skip IDs");
    uint64_t history=(uint64_t)v->max_tokens*sizeof(int32_t),skips=(uint64_t)count*sizeof(int32_t),owned=sizeof(lie_tokenizer_stream);
    if(history>SIZE_MAX || skips>SIZE_MAX || v->max_text_bytes>SIZE_MAX ||
       !account(&owned,history,v->max_owned_host_bytes) || !account(&owned,skips,v->max_owned_host_bytes) ||
       !account(&owned,v->max_text_bytes,v->max_owned_host_bytes))return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer stream exceeds admitted HOST storage");
    lie_tokenizer_stream *p=calloc(1,sizeof(*p));if(!p)return LIE_RESOURCE_LIMIT;
    p->ids=malloc((size_t)history);p->skip=count?malloc((size_t)skips):NULL;
    p->text=v->max_text_bytes?malloc((size_t)v->max_text_bytes):NULL;
    if(!p->ids || (count && !p->skip) || (v->max_text_bytes && !p->text)){stream_release(p);return LIE_RESOURCE_LIMIT;}
    if(count)memcpy(p->skip,skip,(size_t)skips);
    p->creator=pthread_self();p->decoder=decoder;p->limit=v->max_tokens;p->skip_count=count;
    p->capacity=(size_t)v->max_text_bytes;p->owned=owned;*out=p;return LIE_OK;
}
uint64_t lie_tokenizer_stream_owned_host_bytes(const lie_tokenizer_stream *p) {return p?p->owned:0;}
lie_status lie_tokenizer_stream_plan(const lie_tokenizer_stream *p,const int32_t *ids,uint32_t count,
    lie_tokenizer_stream_layout *out,lie_error *e) {
    lie_status r=stream_owner(p,e);if(r!=LIE_OK)return r;
    if(!ids_valid(ids,count) || !span(out,sizeof(*out),_Alignof(lie_tokenizer_stream_layout)) || stream_alias(p,out,sizeof(*out)) ||
       overlap(ids,(size_t)count*sizeof(*ids),out,sizeof(*out)))return fail(e,LIE_INVALID,"Invalid tokenizer stream plan loans");
    size_t before_raw,before_text,after_raw,after_text;
    r=lie_tokenizer_decoder_layout(p->decoder,p->ids+p->prefix,p->read-p->prefix,&before_raw,&before_text,e);
    if(r!=LIE_OK)return r;
    r=lie_tokenizer_decoder_layout(p->decoder,p->ids+p->prefix,p->count-p->prefix,&after_raw,&after_text,e);
    if(r!=LIE_OK)return r;
    uint32_t added=0;
    for(uint32_t i=0;i<count;++i)if(!skipped(p->skip,p->skip_count,ids[i])) {
        if(added==p->limit-p->count)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer stream history capacity exhausted");
        ++added;size_t raw,text;
        r=lie_tokenizer_decoder_layout(p->decoder,ids+i,1,&raw,&text,e);if(r!=LIE_OK)return r;
        if(raw>SIZE_MAX-after_raw || text>SIZE_MAX-after_text)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer stream workspace overflows");
        after_raw+=raw;after_text+=text;
    }
    *out=(lie_tokenizer_stream_layout){before_raw>after_raw?before_raw:after_raw,before_text,after_text};return LIE_OK;
}
static lie_status work_valid(const lie_tokenizer_stream *p,const lie_tokenizer_stream_work *w,
    const lie_tokenizer_stream_layout *v,const int32_t *ids,uint32_t count,lie_error *e) {
    if(!w || stream_alias(p,w,sizeof(*w)))return fail(e,LIE_INVALID,"Missing or aliased tokenizer stream workspace");
    const void *loans[3]={w->raw,w->before,w->after};size_t caps[3]={w->raw_capacity,w->before_capacity,w->after_capacity};
    size_t needs[3]={v->raw_bytes,v->before_bytes,v->after_bytes};
    for(unsigned i=0;i<3;++i) {
        if(caps[i] && (!span(loans[i],caps[i],1) || stream_alias(p,loans[i],caps[i]) ||
           overlap(loans[i],caps[i],w,sizeof(*w)) || overlap(loans[i],caps[i],ids,(size_t)count*sizeof(*ids))))
            return fail(e,LIE_INVALID,"Tokenizer stream workspace aliases borrowed or owned storage");
        if(caps[i]<needs[i] || (needs[i] && !loans[i]))return fail(e,LIE_BUFFER_SMALL,"Tokenizer stream workspace is smaller than its plan");
        for(unsigned j=0;j<i;++j)if(overlap(loans[i],caps[i],loans[j],caps[j]))return fail(e,LIE_INVALID,"Tokenizer stream workspaces must be disjoint");
    }
    return LIE_OK;
}
static lie_status windows(const lie_tokenizer_stream *p,uint32_t count,const lie_tokenizer_stream_work *w,
    size_t *before_bytes,size_t *after_bytes,lie_error *e) {
    lie_status r=lie_tokenizer_decoder_decode(p->decoder,p->ids+p->prefix,p->read-p->prefix,
        w->raw,w->raw_capacity,w->before,w->before_capacity,before_bytes,e);
    if(r!=LIE_OK)return r;
    return lie_tokenizer_decoder_decode(p->decoder,p->ids+p->prefix,count-p->prefix,
        w->raw,w->raw_capacity,w->after,w->after_capacity,after_bytes,e);
}
lie_status lie_tokenizer_stream_add(lie_tokenizer_stream *p,const int32_t *ids,uint32_t count,
    const lie_tokenizer_stream_work *w,lie_error *e) {
    lie_tokenizer_stream_layout v;lie_status r=lie_tokenizer_stream_plan(p,ids,count,&v,e);if(r!=LIE_OK)return r;
    if(count && stream_alias(p,ids,(size_t)count*sizeof(*ids)))return fail(e,LIE_INVALID,"New tokenizer stream IDs alias owned storage");
    r=work_valid(p,w,&v,ids,count,e);if(r!=LIE_OK)return r;
    uint32_t total=p->count;
    for(uint32_t i=0;i<count;++i)if(!skipped(p->skip,p->skip_count,ids[i]))p->ids[total++]=ids[i];
    size_t before_bytes,after_bytes,before_chars,after_chars;
    r=windows(p,total,w,&before_bytes,&after_bytes,e);if(r!=LIE_OK)return r;
    if(!characters(w->before,before_bytes,&before_chars) || !characters(w->after,after_bytes,&after_chars))
        return fail(e,LIE_INVALID,"Tokenizer stream decoder did not produce valid UTF8");
    bool trailing=after_bytes>=3 && !memcmp(w->after+after_bytes-3,"\xef\xbf\xbd",3);
    if(after_chars>before_chars && !trailing) {
        size_t at=character_offset(w->after,after_bytes,before_chars),append=after_bytes-at;
        if(append>p->capacity-p->used)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer stream visible text capacity exhausted");
        if(append)memcpy(p->text+p->used,w->after+at,append);
        p->used+=append;p->prefix=p->read;p->read=total;
    }
    p->count=total;return LIE_OK;
}
lie_status lie_tokenizer_stream_view(const lie_tokenizer_stream *p,const char **text,size_t *bytes,lie_error *e) {
    lie_status r=stream_owner(p,e);if(r!=LIE_OK)return r;
    if(!span(text,sizeof(*text),_Alignof(const char *)) || !span(bytes,sizeof(*bytes),_Alignof(size_t)) ||
       overlap(text,sizeof(*text),bytes,sizeof(*bytes)) || stream_alias(p,text,sizeof(*text)) || stream_alias(p,bytes,sizeof(*bytes)))
        return fail(e,LIE_INVALID,"Invalid tokenizer stream view loans");
    *text=p->text;*bytes=p->used;return LIE_OK;
}
lie_status lie_tokenizer_stream_final(const lie_tokenizer_stream *p,const lie_tokenizer_stream_work *w,
    char *out,size_t capacity,size_t *bytes,lie_error *e) {
    lie_tokenizer_stream_layout v;lie_status r=lie_tokenizer_stream_plan(p,NULL,0,&v,e);if(r!=LIE_OK)return r;
    r=work_valid(p,w,&v,NULL,0,e);if(r!=LIE_OK)return r;
    if(!span(bytes,sizeof(*bytes),_Alignof(size_t)) || stream_alias(p,bytes,sizeof(*bytes)) ||
       (capacity && (!span(out,capacity,1) || stream_alias(p,out,capacity))) || overlap(out,capacity,bytes,sizeof(*bytes)) ||
       overlap(bytes,sizeof(*bytes),w,sizeof(*w)) || overlap(out,capacity,w,sizeof(*w)))return fail(e,LIE_INVALID,"Invalid tokenizer final output loans");
    const void *loans[3]={w->raw,w->before,w->after};size_t caps[3]={w->raw_capacity,w->before_capacity,w->after_capacity};
    for(unsigned i=0;i<3;++i)if(overlap(out,capacity,loans[i],caps[i]) || overlap(bytes,sizeof(*bytes),loans[i],caps[i]))
        return fail(e,LIE_INVALID,"Tokenizer final output aliases workspace");
    size_t before_bytes,after_bytes,before_chars,after_chars;
    r=windows(p,p->count,w,&before_bytes,&after_bytes,e);if(r!=LIE_OK)return r;
    if(!characters(w->before,before_bytes,&before_chars) || !characters(w->after,after_bytes,&after_chars))
        return fail(e,LIE_INVALID,"Tokenizer final decoder did not produce valid UTF8");
    size_t at=character_offset(w->after,after_bytes,before_chars),append=after_bytes-at;
    if(append>SIZE_MAX-p->used)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer final output overflows");
    size_t needed=p->used+append;*bytes=needed;
    if(needed && (!out || capacity<needed))return LIE_BUFFER_SMALL;
    if(p->used)memcpy(out,p->text,p->used);
    if(append)memcpy(out+p->used,w->after+at,append);
    return LIE_OK;
}
lie_status lie_tokenizer_stream_close(lie_tokenizer_stream **out,lie_error *e) {
    if(!span(out,sizeof(*out),_Alignof(lie_tokenizer_stream *)))return fail(e,LIE_INVALID,"Missing tokenizer stream owner");
    if(!*out)return LIE_OK;
    if(stream_alias(*out,out,sizeof(*out)))return fail(e,LIE_INVALID,"Tokenizer stream close handle aliases owned storage");
    lie_status r=stream_owner(*out,e);if(r!=LIE_OK)return r;
    stream_release(*out);*out=NULL;return LIE_OK;
}
static bool stop_alias(const lie_tokenizer_stops *p,const void *loan,size_t bytes) {
    if(overlap(loan,bytes,p,sizeof(*p)) || overlap(loan,bytes,p->skip,(size_t)p->skip_count*sizeof(*p->skip)) ||
       overlap(loan,bytes,p->strings,(size_t)p->count*sizeof(*p->strings)))return true;
    for(uint32_t i=0;i<p->count;++i)if(overlap(loan,bytes,p->strings[i].data,p->strings[i].bytes))return true;
    return false;
}
static void stops_release(lie_tokenizer_stops *p) {
    if(p){for(uint32_t i=0;i<p->count;++i)free(p->strings[i].data);free(p->strings);free(p->skip);free(p);}
}
lie_status lie_tokenizer_stops_create(const lie_tokenizer_decoder *decoder,const lie_tokenizer_stop_string *strings,uint32_t count,
    const int32_t *skip,uint32_t skip_count,const lie_tokenizer_stop_options *v,lie_tokenizer_stops **out,lie_error *e) {
    if(!decoder || !v || !out || *out || v->abi_version!=LIE_TOKENIZER_STREAM_ABI || v->struct_bytes!=sizeof(*v) ||
       !ids_valid(skip,skip_count) || (uint64_t)count*sizeof(*strings)>SIZE_MAX ||
       (count && !span(strings,(size_t)count*sizeof(*strings),_Alignof(lie_tokenizer_stop_string))))
        return fail(e,LIE_INVALID,"Invalid tokenizer stop options, strings or skip IDs");
    uint64_t owned=sizeof(lie_tokenizer_stops),table=(uint64_t)count*sizeof(stop_string),skips=(uint64_t)skip_count*sizeof(int32_t);
    if(table>SIZE_MAX || skips>SIZE_MAX || !account(&owned,table,v->max_owned_host_bytes) || !account(&owned,skips,v->max_owned_host_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer stops exceed admitted HOST storage");
    size_t longest=0;
    for(uint32_t i=0;i<count;++i) {
        size_t chars;
        if(!strings[i].bytes || !characters(strings[i].data,strings[i].bytes,&chars))return fail(e,LIE_INVALID,"Tokenizer stops require nonempty UTF8 strings");
        if(!account(&owned,strings[i].bytes,v->max_owned_host_bytes))return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer stop bytes exceed admitted HOST storage");
        if(strings[i].bytes>longest)longest=strings[i].bytes;
    }
    if(longest>SIZE_MAX-8)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer stop tail overflows");
    lie_tokenizer_stops *p=calloc(1,sizeof(*p));if(!p)return LIE_RESOURCE_LIMIT;
    p->strings=count?calloc(count,sizeof(stop_string)):NULL;p->skip=skip_count?malloc((size_t)skips):NULL;
    if((count && !p->strings) || (skip_count && !p->skip)){stops_release(p);return LIE_RESOURCE_LIMIT;}
    p->count=count;
    for(uint32_t i=0;i<count;++i) {
        p->strings[i].data=malloc(strings[i].bytes);p->strings[i].bytes=strings[i].bytes;
        if(!p->strings[i].data){stops_release(p);return LIE_RESOURCE_LIMIT;}
        memcpy(p->strings[i].data,strings[i].data,strings[i].bytes);
    }
    if(skip_count)memcpy(p->skip,skip,(size_t)skips);
    p->skip_count=skip_count;p->tail=longest+8;p->creator=pthread_self();p->decoder=decoder;p->owned=owned;*out=p;return LIE_OK;
}
uint64_t lie_tokenizer_stops_owned_host_bytes(const lie_tokenizer_stops *p) {return p?p->owned:0;}
static uint32_t tail_start(const lie_tokenizer_stops *p,uint32_t count) {
    return p->tail<count?count-(uint32_t)p->tail:0;
}
lie_status lie_tokenizer_stops_plan(const lie_tokenizer_stops *p,const int32_t *ids,uint32_t count,
    lie_tokenizer_stop_layout *out,lie_error *e) {
    if(!p || !id_span(ids,count) || !span(out,sizeof(*out),_Alignof(lie_tokenizer_stop_layout)) ||
       stop_alias(p,out,sizeof(*out)) || overlap(ids,(size_t)count*sizeof(*ids),out,sizeof(*out)))return fail(e,LIE_INVALID,"Invalid tokenizer stop plan loans");
    lie_tokenizer_stop_layout v={0};
    for(uint32_t i=tail_start(p,count);i<count;++i) {
        if(ids[i]<0)return fail(e,LIE_INVALID,"Tokenizer stop IDs must be nonnegative");
        if(skipped(p->skip,p->skip_count,ids[i]))continue;
        size_t raw,text;lie_status r=lie_tokenizer_decoder_layout(p->decoder,ids+i,1,&raw,&text,e);if(r!=LIE_OK)return r;
        if(raw>SIZE_MAX-v.raw_bytes || text>SIZE_MAX-v.text_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer stop workspace overflows");
        v.raw_bytes+=raw;v.text_bytes+=text;++v.filtered_tokens;
    }
    *out=v;return LIE_OK;
}
static size_t find(const char *text,size_t bytes,const char *stop,size_t n) {
    if(n>bytes)return SIZE_MAX;
    for(size_t at=0;at<=bytes-n;++at)if(!memcmp(text+at,stop,n))return at;
    return SIZE_MAX;
}
lie_status lie_tokenizer_stops_hit(const lie_tokenizer_stops *p,const int32_t *ids,uint32_t count,
    const lie_tokenizer_stop_work *w,bool *hit,lie_error *e) {
    lie_tokenizer_stop_layout v;lie_status r=lie_tokenizer_stops_plan(p,ids,count,&v,e);if(r!=LIE_OK)return r;
    if(!w || !span(hit,sizeof(*hit),_Alignof(bool)) || stop_alias(p,hit,sizeof(*hit)) ||
       overlap(hit,sizeof(*hit),w,sizeof(*w)) || overlap(hit,sizeof(*hit),ids,(size_t)count*sizeof(*ids)) ||
       (uint64_t)w->id_capacity*sizeof(*w->ids)>SIZE_MAX)return fail(e,LIE_INVALID,"Invalid tokenizer stop result or workspace");
    const void *loans[3]={w->ids,w->raw,w->text};size_t caps[3]={(size_t)w->id_capacity*sizeof(*w->ids),w->raw_capacity,w->text_capacity};
    size_t needs[3]={(size_t)v.filtered_tokens*sizeof(*w->ids),v.raw_bytes,v.text_bytes};
    for(unsigned i=0;i<3;++i) {
        if(caps[i] && (!span(loans[i],caps[i],i?1:_Alignof(int32_t)) || stop_alias(p,loans[i],caps[i]) ||
           overlap(loans[i],caps[i],w,sizeof(*w)) || overlap(loans[i],caps[i],ids,(size_t)count*sizeof(*ids)) || overlap(loans[i],caps[i],hit,sizeof(*hit))))
            return fail(e,LIE_INVALID,"Tokenizer stop workspace aliases borrowed or owned storage");
        if(caps[i]<needs[i] || (needs[i] && !loans[i]))return fail(e,LIE_BUFFER_SMALL,"Tokenizer stop workspace is smaller than its plan");
        for(unsigned j=0;j<i;++j)if(overlap(loans[i],caps[i],loans[j],caps[j]))return fail(e,LIE_INVALID,"Tokenizer stop workspaces must be disjoint");
    }
    uint32_t used=0;
    for(uint32_t i=tail_start(p,count);i<count;++i)if(!skipped(p->skip,p->skip_count,ids[i]))w->ids[used++]=ids[i];
    size_t bytes;r=lie_tokenizer_decoder_decode(p->decoder,w->ids,used,w->raw,w->raw_capacity,w->text,w->text_capacity,&bytes,e);
    if(r!=LIE_OK)return r;
    bool matched=false;
    for(uint32_t i=0;i<p->count;++i)if(find(w->text,bytes,p->strings[i].data,p->strings[i].bytes)!=SIZE_MAX){matched=true;break;}
    *hit=matched;return LIE_OK;
}
lie_status lie_tokenizer_stops_visible(const lie_tokenizer_stops *p,const char *text,size_t bytes,bool partial,size_t *visible,lie_error *e) {
    size_t chars;
    if(!p || !characters(text,bytes,&chars) || !span(visible,sizeof(*visible),_Alignof(size_t)) ||
       stop_alias(p,visible,sizeof(*visible)) || overlap(text,bytes,visible,sizeof(*visible)))return fail(e,LIE_INVALID,"Invalid counted tokenizer stop text/result");
    size_t first=SIZE_MAX;
    for(uint32_t i=0;i<p->count;++i) {
        size_t at=find(text,bytes,p->strings[i].data,p->strings[i].bytes);if(at<first)first=at;
    }
    if(first!=SIZE_MAX){*visible=first;return LIE_OK;}
    size_t held=0;
    if(partial)for(uint32_t i=0;i<p->count;++i) {
        const stop_string *s=p->strings+i;size_t prefix=0;
        for(;;) {
            prefix+=width((unsigned char)s->data[prefix]);
            if(prefix==s->bytes || prefix>bytes)break;
            if(prefix>held && !memcmp(text+bytes-prefix,s->data,prefix))held=prefix;
        }
    }
    *visible=bytes-held;return LIE_OK;
}
lie_status lie_tokenizer_stops_close(lie_tokenizer_stops **out,lie_error *e) {
    if(!span(out,sizeof(*out),_Alignof(lie_tokenizer_stops *)))return fail(e,LIE_INVALID,"Missing tokenizer stop owner");
    if(!*out)return LIE_OK;
    if(stop_alias(*out,out,sizeof(*out)))return fail(e,LIE_INVALID,"Tokenizer stop close handle aliases owned storage");
    if(!pthread_equal((*out)->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Tokenizer stop close requires its creator");
    stops_release(*out);*out=NULL;return LIE_OK;
}
