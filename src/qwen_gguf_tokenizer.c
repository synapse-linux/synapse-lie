/* SPDX-License-Identifier: MIT */
/* Adapted from ds4.c@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e:
 * hash_bytes, table_get/put, byte_encode, bpe_rank/emit_piece, qwen35 split.
 * Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
 * LIE owns bounded allocation, checked GGUF loans and error returns. */
#include "lie/qwen_gguf_tokenizer.h"
#include "lie/text.h"
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>
typedef struct { const char *ptr;size_t len; } piece;
typedef struct { piece key;int32_t value;bool used; } entry;
typedef struct { entry *items;size_t capacity; } table;
struct lie_qwen_gguf_tokenizer {
    lie_gguf_string *tokens,*merges;
    uint32_t *types,*controls;
    size_t control_count;
    size_t count,merge_count;
    table vocab,ranks;
    uint16_t byte_cp[256];
    int32_t eos,document_end;
    uint64_t budget,owned;
};
typedef struct {
    int32_t *ids;size_t count,capacity;
    char *encoded,*rank;piece *symbols;size_t scratch_bytes;
    lie_status status;
} token_vec;
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static uint64_t hash_bytes(const void *ptr,size_t len) {
    const uint8_t *p=ptr;uint64_t h=UINT64_C(1469598103934665603);
    for(size_t i=0;i<len;++i){h^=p[i];h*=UINT64_C(1099511628211);}return h;
}
static int lookup(const table *t,const char *p,size_t n) {
    size_t at=hash_bytes(p,n)&(t->capacity-1u);
    while(t->items[at].used) {
        const entry *x=&t->items[at];
        if(x->key.len==n&&!memcmp(x->key.ptr,p,n))return x->value;
        at=(at+1u)&(t->capacity-1u);
    }
    return -1;
}
static int insert(table *t,piece p,int32_t id) {
    size_t at=hash_bytes(p.ptr,p.len)&(t->capacity-1u);
    while(t->items[at].used) {
        if(t->items[at].key.len==p.len&&!memcmp(t->items[at].key.ptr,p.ptr,p.len))return 0;
        at=(at+1u)&(t->capacity-1u);
    }
    t->items[at]=(entry){p,id,true};return 1;
}
static size_t table_size(size_t n) {size_t c=16u;while(c<n*2u+16u)c*=2u;return c;}
static bool special(const lie_qwen_gguf_tokenizer *v,size_t i) {return v->types[i]==3u||v->types[i]==4u;}
/* Adjacent symbols always refer to adjacent ranges in encoded. The source
 * lowest-rank/leftmost merge algorithm is unchanged; ranges replace per-merge
 * malloc/copies. Neither original token bytes nor ranks are rewritten. */
static void bpe_emit_piece(const lie_qwen_gguf_tokenizer *v,piece raw,token_vec *out) {
    size_t bytes=0,n=0;
    for(size_t i=0;i<raw.len;++i) {
        uint32_t cp=v->byte_cp[(uint8_t)raw.ptr[i]];size_t start=bytes;
        if(cp<128u)out->encoded[bytes++]=(char)cp;
        else {out->encoded[bytes++]=(char)(0xc0u|(cp>>6u));out->encoded[bytes++]=(char)(0x80u|(cp&63u));}
        out->symbols[n++]=(piece){out->encoded+start,bytes-start};
    }
    while(n>1u) {
        size_t best=SIZE_MAX;int rank=INT_MAX;
        for(size_t i=0;i+1u<n;++i) {
            piece a=out->symbols[i],b=out->symbols[i+1u];
            memcpy(out->rank,a.ptr,a.len);out->rank[a.len]=' ';
            memcpy(out->rank+a.len+1u,b.ptr,b.len);
            int r=lookup(&v->ranks,out->rank,a.len+1u+b.len);
            if(r>=0&&r<rank){rank=r;best=i;}
        }
        if(best==SIZE_MAX)break;
        out->symbols[best].len+=out->symbols[best+1u].len;
        memmove(out->symbols+best+1u,out->symbols+best+2u,(n-best-2u)*sizeof(piece));--n;
    }
    for(size_t i=0;i<n;++i) {
        const piece p=out->symbols[i];int id=lookup(&v->vocab,p.ptr,p.len);
        /* A complete byte vocabulary guarantees a token at every frontier.
         * Do not silently omit bytes for malformed GGUF vocabularies. */
        if(id<0||out->count==out->capacity){out->status=LIE_INVALID;return;}
        out->ids[out->count++]=id;
    }
}
#include "qwen_gguf_split.inc"
static lie_status array_count(const lie_gguf_file *f,const char *key,size_t *n,lie_error *e) {
    uint32_t t,a;uint64_t c;
    lie_status s=lie_gguf_metadata_type(f,lie_gguf_metadata_find(f,key),&t,&a,&c,e);
    if(s!=LIE_OK)return s;
    if(t!=LIE_GGUF_ARRAY||a!=LIE_GGUF_STRING||c>1048576u)
        return fail(e,LIE_INVALID,"Unsupported Qwen vocabulary extent");
    *n=(size_t)c;return LIE_OK;
}
void lie_qwen_gguf_tokenizer_close(lie_qwen_gguf_tokenizer **p) {
    if(!p||!*p)return;
    lie_qwen_gguf_tokenizer *v=*p;
    free(v->tokens);free(v->merges);free(v->types);free(v->controls);free(v->vocab.items);free(v->ranks.items);free(v);*p=NULL;
}
lie_status lie_qwen_gguf_tokenizer_create(const lie_gguf_file *f,uint64_t budget,
    lie_qwen_gguf_tokenizer **out,lie_error *e) {
    if(!f||!out||*out||!budget)return fail(e,LIE_INVALID,"Invalid Qwen tokenizer options");
    const char *pre;size_t bytes;
    lie_status s=lie_gguf_metadata_string(f,"tokenizer.ggml.pre",&pre,&bytes,e);
    if(s!=LIE_OK)return s;
    if(bytes!=6u||memcmp(pre,"qwen35",6u))return fail(e,LIE_UNSUPPORTED,"Tokenizer requires the original Qwen35 profile");
    size_t n,m;s=array_count(f,"tokenizer.ggml.tokens",&n,e);
    if(s==LIE_OK)s=array_count(f,"tokenizer.ggml.merges",&m,e);
    if(s!=LIE_OK)return s;
    if(!n)return fail(e,LIE_INVALID,"Empty Qwen vocabulary");
    const size_t vc=table_size(n),mc=table_size(m);
    const uint64_t owned=sizeof(lie_qwen_gguf_tokenizer)+(n+m)*sizeof(lie_gguf_string)+2u*n*sizeof(uint32_t)+(vc+mc)*sizeof(entry);
    if(owned>budget)return fail(e,LIE_RESOURCE_LIMIT,"Qwen vocabulary exceeds host budget");
    lie_qwen_gguf_tokenizer *v=calloc(1,sizeof(*v));
    if(!v)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen tokenizer");
    v->count=n;v->merge_count=m;v->budget=budget;v->owned=owned;v->eos=v->document_end=-1;
    v->tokens=calloc(n,sizeof(*v->tokens));v->merges=calloc(m?m:1u,sizeof(*v->merges));v->types=calloc(n,sizeof(*v->types));v->controls=calloc(n,sizeof(*v->controls));
    v->vocab=(table){calloc(vc,sizeof(entry)),vc};v->ranks=(table){calloc(mc,sizeof(entry)),mc};
    if(!v->tokens||!v->merges||!v->types||!v->controls||!v->vocab.items||!v->ranks.items){s=LIE_RESOURCE_LIMIT;goto bad;}
    size_t got;s=lie_gguf_metadata_array_strings(f,"tokenizer.ggml.tokens",v->tokens,n,&got,e);
    if(s==LIE_OK)s=lie_gguf_metadata_array_strings(f,"tokenizer.ggml.merges",v->merges,m,&got,e);
    if(s==LIE_OK)s=lie_gguf_metadata_array_u32(f,"tokenizer.ggml.token_type",v->types,n,&got,e);
    if(s!=LIE_OK||got!=n){s=LIE_INVALID;goto bad;}
    for(size_t i=0;i<n;++i) {
        if(special(v,i))v->controls[v->control_count++]=(uint32_t)i;
        lie_gguf_string p=v->tokens[i];
        if(!p.bytes||!lie_utf8_valid(p.data,p.bytes,true)||!insert(&v->vocab,(piece){p.data,p.bytes},(int32_t)i)){s=LIE_INVALID;goto bad;}
    }
    for(size_t i=0;i<m;++i) {
        lie_gguf_string p=v->merges[i];
        if(!p.bytes||!insert(&v->ranks,(piece){p.data,p.bytes},(int32_t)i)){s=LIE_INVALID;goto bad;}
    }
    unsigned extra=0;
    for(unsigned b=0;b<256u;++b) {
        unsigned cp=(b>=33u&&b<=126u)||(b>=161u&&b<=172u)||b>=174u?b:256u+extra++;
        v->byte_cp[b]=(uint16_t)cp;char encoded[2];size_t len=1;
        if(cp<128u)encoded[0]=(char)cp;
        else {encoded[0]=(char)(0xc0u|(cp>>6u));encoded[1]=(char)(0x80u|(cp&63u));len=2;}
        if(lookup(&v->vocab,encoded,len)<0){s=LIE_INVALID;goto bad;}
    }
    v->eos=lookup(&v->vocab,"<|im_end|>",10u);v->document_end=lookup(&v->vocab,"<|endoftext|>",13u);
    if(v->eos<0||v->document_end<0){s=LIE_INVALID;goto bad;}
    *out=v;return LIE_OK;
bad:
    lie_qwen_gguf_tokenizer_close(&v);return fail(e,s,"Invalid or unavailable Qwen tokenizer metadata");
}
lie_status lie_qwen_gguf_tokenizer_encode(const lie_qwen_gguf_tokenizer *v,
    const char *text,size_t bytes,uint32_t framing,int32_t *ids,size_t cap,size_t *required,lie_error *e) {
    if(!v||(!text&&bytes)||!required||(!ids&&cap)||framing>1u||bytes>LIE_CHAT_BODY_BYTES||
       (bytes&&!lie_utf8_valid(text,bytes,true)))return fail(e,LIE_INVALID,"Invalid Qwen tokenizer input");
    if(!bytes){*required=0;return LIE_OK;}
    const uint64_t work=bytes*(sizeof(piece)+sizeof(int32_t)+4u)+2u;
    if(work>v->budget-v->owned)return fail(e,LIE_RESOURCE_LIMIT,"Qwen tokenization exceeds host budget");
    token_vec out={.capacity=bytes,.scratch_bytes=bytes*2u+1u};
    out.ids=malloc(bytes*sizeof(int32_t));out.encoded=malloc(out.scratch_bytes);
    out.rank=malloc(out.scratch_bytes);out.symbols=malloc(bytes*sizeof(piece));
    if(!out.ids||!out.encoded||!out.rank||!out.symbols)out.status=LIE_RESOURCE_LIMIT;
    size_t start=0,pos=0;
    while(out.status==LIE_OK&&pos<bytes) {
        int found=-1;size_t longest=0;
        if(framing)for(size_t c=0;c<v->control_count;++c) {
            size_t i=v->controls[c];
            lie_gguf_string p=v->tokens[i];
            if(p.bytes>longest&&p.bytes<=bytes-pos&&!memcmp(text+pos,p.data,p.bytes)){found=(int)i;longest=p.bytes;}
        }
        if(found<0){++pos;continue;}
        bpe_tokenize_text_qwen35(v,text+start,pos-start,&out);
        if(out.status!=LIE_OK)break;
        out.ids[out.count++]=found;pos+=longest;start=pos;
    }
    if(out.status==LIE_OK)bpe_tokenize_text_qwen35(v,text+start,bytes-start,&out);
    lie_status s=out.status;
    if(s==LIE_OK) {
        *required=out.count;
        if(cap<out.count)s=LIE_BUFFER_SMALL;
        else if(out.count)memcpy(ids,out.ids,out.count*sizeof(*ids));
    }
    free(out.ids);free(out.encoded);free(out.rank);free(out.symbols);
    return s==LIE_OK?s:fail(e,s,"Qwen tokenization failed or output capacity is insufficient");
}
lie_status lie_qwen_gguf_tokenizer_flags(const lie_qwen_gguf_tokenizer *v,int32_t id,
    uint32_t *control,uint32_t *stop,lie_error *e) {
    if(!v||id<0||(size_t)id>=v->count||!control||!stop)return fail(e,LIE_INVALID,"Invalid Qwen token ID");
    *control=special(v,(size_t)id);*stop=id==v->eos||id==v->document_end;return LIE_OK;
}
lie_status lie_qwen_gguf_tokenizer_piece(const lie_qwen_gguf_tokenizer *v,int32_t id,
    char *out,size_t cap,size_t *required,lie_error *e) {
    if(!v||id<0||(size_t)id>=v->count||!required||(!out&&cap))return fail(e,LIE_INVALID,"Invalid Qwen token piece");
    lie_gguf_string p=v->tokens[id];size_t n=0;
    if(special(v,(size_t)id)) {
        *required=p.bytes;if(cap<p.bytes)return LIE_BUFFER_SMALL;
        if(p.bytes)memcpy(out,p.data,p.bytes);
        return LIE_OK;
    }
    for(unsigned pass=0;pass<2;++pass) {
        n=0;uint64_t at=0;
        while(at<p.bytes) {
            uint32_t cp=utf8_peek_one(p.data,p.bytes,at,&at);unsigned b=0;
            while(b<256u&&v->byte_cp[b]!=cp)++b;
            if(b==256u)return fail(e,LIE_INVALID,"Invalid byte-level Qwen token");
            if(pass)out[n]=(char)b;
            ++n;
        }
        if(!pass){*required=n;if(cap<n)return LIE_BUFFER_SMALL;}
    }
    return LIE_OK;
}

/* Preserve ordinary BPE boundaries while preventing literal content from
 * becoming control IDs. Only segments selected by the shared prompt policy
 * are separated; plain text spanning template/content boundaries stays joined. */
lie_status lie_qwen_gguf_tokenizer_prompt(const lie_qwen_gguf_tokenizer *v,
    const char *text,size_t bytes,const lie_prompt_span *content,size_t count,
    int32_t *out,size_t capacity,size_t *required,lie_error *e) {
    if(!v||!required||(!out&&capacity)||bytes>LIE_CHAT_BODY_BYTES||
       v->control_count>LIE_PROMPT_MAX_SPECIALS)return LIE_INVALID;
    lie_prompt_special *specials=calloc(v->control_count?v->control_count:1,sizeof(*specials));
    if(!specials)return LIE_RESOURCE_LIMIT;
    for(size_t i=0;i<v->control_count;++i) {
        const lie_gguf_string p=v->tokens[v->controls[i]];
        specials[i]=(lie_prompt_special){p.data,p.bytes};
    }
    lie_prompt_description d;lie_prompt_description_init(&d);
    d.text=text;d.bytes=bytes;d.end=bytes;d.content=content;d.content_count=count;
    d.specials=specials;d.special_count=v->control_count;
    size_t segments=0;lie_prompt_status ps=lie_prompt_plan(&d,NULL,0,&segments);
    if(ps!=LIE_PROMPT_OK&&ps!=LIE_PROMPT_BUFFER_SMALL){free(specials);return LIE_INVALID;}
    uint64_t temporary=(uint64_t)segments*sizeof(lie_prompt_segment)+(uint64_t)bytes*sizeof(int32_t)+
        (uint64_t)v->control_count*sizeof(*specials);
    if(temporary>v->budget-v->owned){free(specials);return LIE_RESOURCE_LIMIT;}
    lie_prompt_segment *plan=calloc(segments?segments:1,sizeof(*plan));
    int32_t *ids=malloc((bytes?bytes:1)*sizeof(*ids));
    if(!plan||!ids){free(plan);free(ids);free(specials);return LIE_RESOURCE_LIMIT;}
    ps=lie_prompt_plan(&d,plan,segments,&segments);
    lie_status s=ps==LIE_PROMPT_OK?LIE_OK:LIE_INVALID;size_t total=0;
    /* Charge the outer temporary allocation against every inner BPE pass. */
    lie_qwen_gguf_tokenizer bounded=*v;bounded.budget-=temporary;
    for(size_t i=0;s==LIE_OK&&i<segments;++i) {
        size_t n=0;s=lie_qwen_gguf_tokenizer_encode(&bounded,text+plan[i].offset,plan[i].bytes,
            plan[i].parse_special,ids+total,bytes-total,&n,e);
        if(s==LIE_OK)total+=n;
    }
    if(s==LIE_OK) {
        if(total>capacity)s=LIE_BUFFER_SMALL;
        else if(total)memcpy(out,ids,total*sizeof(*out));
        *required=total;
    }
    free(ids);free(plan);free(specials);return s;
}
