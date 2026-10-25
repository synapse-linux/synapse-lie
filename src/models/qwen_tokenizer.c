/* SPDX-License-Identifier: MIT */
/* Owned Qwen35 vocabulary/tokenization path. Semantics follow the independently
 * pinned MIT Gufo qwen/tokenizer.cpp (f783fedb); product selection is separate. */
#include "lie/qwen_tokenizer.h"
#include "byte_bpe.h"
#include "qwen35_split.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const unsigned char *name; size_t bytes; } token;
struct lie_qwen_tokenizer {
    token *tokens;
    unsigned char *token_data;
    uint32_t count, byte_ids[256], *index, *special_ids, special_count;
    uint32_t eos_id, endoftext_id;
    size_t index_cap, merge_cap;
    lie_byte_bpe_merge *merges;
    lie_prompt_special *specials;
    uint16_t decoded_byte[324]; /* GPT-2 byte alphabet, indexed by code point. */
};
static lie_status fail(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static uint64_t le(const unsigned char *p, size_t n) {
    uint64_t value=0;
    for (size_t i=0;i<n;++i) value|=(uint64_t)p[i]<<(8*i);
    return value;
}
static uint64_t hash(const unsigned char *p, size_t n) {
    uint64_t value=UINT64_C(14695981039346656037);
    for (size_t i=0;i<n;++i) value=(value^p[i])*UINT64_C(1099511628211);
    return value;
}
static int next_string(const lie_gguf_value *v, size_t *at, const unsigned char **p, size_t *n) {
    if (*at>v->bytes || v->bytes-*at<8) return 0;
    uint64_t bytes=le(v->data+*at,8); *at+=8;
    if (bytes>v->bytes-*at) return 0;
    *n=(size_t)bytes; *p=v->data+*at; *at+=*n;
    return 1;
}
static uint32_t lookup(const lie_qwen_tokenizer *t, const unsigned char *p, size_t n) {
    size_t slot=(size_t)hash(p,n)&(t->index_cap-1);
    while (t->index[slot]) {
        uint32_t id=t->index[slot]-1;
        if (t->tokens[id].bytes==n && !memcmp(t->tokens[id].name,p,n)) return id;
        slot=(slot+1)&(t->index_cap-1);
    }
    return UINT32_MAX;
}
/* GPT-2 maps byte 0..255 to ASCII/Latin-1 or U+0100 upward. This builds the
 * raw token spelling for one byte without decoding the complete vocabulary. */
static size_t byte_name(unsigned b, unsigned char out[3]) {
    unsigned cp=b;
    if (!((b>=33 && b<=126) || (b>=161 && b<=172) || (b>=174 && b<=255))) {
        unsigned ordinal=0;
        for (unsigned i=0;i<b;++i)
            if (!((i>=33 && i<=126) || (i>=161 && i<=172) || (i>=174 && i<=255))) ++ordinal;
        cp=256+ordinal;
    }
    if (cp<128) { out[0]=(unsigned char)cp; return 1; }
    out[0]=(unsigned char)(0xc0|(cp>>6)); out[1]=(unsigned char)(0x80|(cp&63));
    return 2;
}
static int special_name(const unsigned char *p, size_t n) {
    static const char *const named[]={
        "<tool_call>","</tool_call>","<tool_response>","</tool_response>",
        "<think>","</think>","<tts_pad>","<tts_text_bos>",
        "<tts_text_eod>","<tts_text_bos_single>"
    };
    if (n>=4 && p[0]=='<' && p[1]=='|' && p[n-2]=='|' && p[n-1]=='>') return 1;
    for (size_t i=0;i<sizeof(named)/sizeof(*named);++i)
        if (strlen(named[i])==n && !memcmp(p,named[i],n)) return 1;
    return 0;
}
void lie_qwen_tokenizer_close(lie_qwen_tokenizer **ptr) {
    if (!ptr || !*ptr) return;
    lie_qwen_tokenizer *t=*ptr; *ptr=NULL;
    free(t->token_data); free(t->tokens); free(t->index); free(t->special_ids);
    free(t->merges); free(t->specials); free(t);
}
uint32_t lie_qwen_tokenizer_vocab_size(const lie_qwen_tokenizer *t) {
    return t ? t->count : 0;
}
int32_t lie_qwen_tokenizer_eos_id(const lie_qwen_tokenizer *t) {
    return t && t->eos_id<=INT32_MAX ? (int32_t)t->eos_id : -1;
}
lie_status lie_qwen_tokenizer_open(const lie_gguf_catalog *c, lie_qwen_tokenizer **out,
                                  lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing Qwen tokenizer output");
    *out=NULL;
    lie_gguf_value v, merges;
    if (!c || !lie_gguf_metadata(c,"tokenizer.ggml.model",&v) || !lie_gguf_string_equal(&v,"gpt2") ||
        !lie_gguf_metadata(c,"tokenizer.ggml.pre",&v) || !lie_gguf_string_equal(&v,"qwen35") ||
        !lie_gguf_metadata(c,"tokenizer.ggml.tokens",&v) || v.type!=9 || v.element_type!=8 ||
        v.count<256 || v.count>500000 ||
        !lie_gguf_metadata(c,"tokenizer.ggml.merges",&merges) || merges.type!=9 ||
        merges.element_type!=8 || merges.count>1000000)
        return fail(e,LIE_UNSUPPORTED,"Unsupported qwen35 vocabulary metadata");
    lie_qwen_tokenizer *t=calloc(1,sizeof(*t));
    if (!t) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen tokenizer");
    t->count=(uint32_t)v.count;
    t->eos_id=t->endoftext_id=UINT32_MAX;
    for (size_t cp=0;cp<324;++cp) t->decoded_byte[cp]=UINT16_MAX;
    for (unsigned b=0;b<256;++b) {
        unsigned char spelling[3]; size_t length=byte_name(b,spelling);
        unsigned cp=length==1?spelling[0]:
            ((unsigned)(spelling[0]&0x1f)<<6)|(spelling[1]&0x3f);
        t->decoded_byte[cp]=(uint16_t)b;
    }
    t->index_cap=512; while (t->index_cap<2*v.count) t->index_cap*=2;
    t->merge_cap=2; while (t->merge_cap<2*merges.count) t->merge_cap*=2;
    t->tokens=calloc(t->count,sizeof(*t->tokens));
    /* One immutable owner for all spellings. Individual views stay valid until
     * close, without one heap allocation/retirement per vocabulary entry. */
    t->token_data=malloc(v.bytes);
    t->index=calloc(t->index_cap,sizeof(*t->index));
    t->special_ids=calloc(t->count,sizeof(*t->special_ids));
    t->merges=calloc(t->merge_cap,sizeof(*t->merges));
    lie_status status=LIE_INVALID;
    const char *why="Malformed qwen35 vocabulary";
    if (!t->tokens || !t->token_data || !t->index || !t->special_ids || !t->merges) goto memory;
    memcpy(t->token_data,v.data,v.bytes);
    v.data=t->token_data;
    size_t at=0;
    for (uint32_t i=0;i<t->count;++i) {
        const unsigned char *p; size_t n;
        if (!next_string(&v,&at,&p,&n) || !n || n>65536) goto invalid;
        token *tok=&t->tokens[i];
        tok->name=p; tok->bytes=n;
        if (special_name(p,n)) t->special_ids[t->special_count++]=i;
        size_t slot=(size_t)hash(p,n)&(t->index_cap-1);
        while (t->index[slot]) {
            token *old=&t->tokens[t->index[slot]-1];
            if (old->bytes==n && !memcmp(old->name,p,n)) goto invalid;
            slot=(slot+1)&(t->index_cap-1);
        }
        t->index[slot]=i+1;
    }
    if (at!=v.bytes) goto invalid;
    t->specials=calloc(t->special_count?t->special_count:1,sizeof(*t->specials));
    if (!t->specials) goto memory;
    for (uint32_t i=0;i<t->special_count;++i) {
        const token *tok=&t->tokens[t->special_ids[i]];
        t->specials[i]=(lie_prompt_special){(const char *)tok->name,tok->bytes};
    }
    for (unsigned b=0;b<256;++b) {
        unsigned char name[3], hex[7];
        size_t n=byte_name(b,name);
        uint32_t id=lookup(t,name,n);
        if (id==UINT32_MAX) {
            name[0]=(unsigned char)b;
            id=lookup(t,name,1);
        }
        if (id==UINT32_MAX) {
            snprintf((char *)hex,sizeof(hex),"<0x%02X>",b);
            id=lookup(t,hex,6);
        }
        if (id==UINT32_MAX) goto invalid;
        t->byte_ids[b]=id;
    }
    at=0;
    for (uint32_t i=0;i<merges.count;++i) {
        const unsigned char *p; size_t n;
        if (!next_string(&merges,&at,&p,&n) || n>131072) goto invalid;
        const unsigned char *space=memchr(p,' ',n);
        if (!space || space==p || space==p+n-1) continue; /* Upstream skips malformed pairs. */
        size_t na=(size_t)(space-p), nb=(size_t)(p+n-space-1);
        uint32_t a=lookup(t,p,na), b=lookup(t,space+1,nb);
        if (a==UINT32_MAX || b==UINT32_MAX) continue;
        unsigned char *joined=malloc(na+nb);
        if (!joined) goto memory;
        memcpy(joined,p,na); memcpy(joined+na,space+1,nb);
        uint32_t result=lookup(t,joined,na+nb);
        free(joined);
        uint64_t key=((uint64_t)a<<32)|b;
        size_t slot=lie_byte_bpe_pair_slot(key,t->merge_cap);
        while (t->merges[slot].rank && t->merges[slot].key!=key) slot=(slot+1)&(t->merge_cap-1);
        t->merges[slot]=(lie_byte_bpe_merge){key,i+1,result};
    }
    if (at!=merges.bytes) goto invalid;
    t->endoftext_id=lookup(t,(const unsigned char *)"<|endoftext|>",sizeof("<|endoftext|>")-1);
    t->eos_id=lookup(t,(const unsigned char *)"<|im_end|>",sizeof("<|im_end|>")-1);
    if (t->eos_id==UINT32_MAX) t->eos_id=t->endoftext_id;
    lie_gguf_value eos;
    uint64_t eos_value;
    if (lie_gguf_metadata(c,"tokenizer.ggml.eos_token_id",&eos) && eos.type==4 &&
        lie_gguf_unsigned(&eos,&eos_value))
        t->eos_id=(uint32_t)eos_value;
    *out=t;
    return LIE_OK;
memory:
    status=LIE_RESOURCE_LIMIT; why="Cannot allocate Qwen tokenizer tables";
invalid:
    lie_qwen_tokenizer_close(&t);
    return fail(e,status,why);
}
bool lie_qwen_token_is_stop(const lie_qwen_tokenizer *t, int32_t id) {
    if (!t || id<0 || (uint32_t)id>=t->count) return false;
    uint32_t token_id=(uint32_t)id;
    return token_id==t->eos_id || token_id==t->endoftext_id;
}
bool lie_qwen_token_is_control(const lie_qwen_tokenizer *t, int32_t id) {
    return t && id>=0 && (uint32_t)id<t->count &&
        special_name(t->tokens[id].name,t->tokens[id].bytes);
}
static lie_status reserve(int32_t **ids, size_t *capacity, size_t used, size_t add) {
    if (add>SIZE_MAX-used || used+add>SIZE_MAX/sizeof(**ids)) return LIE_RESOURCE_LIMIT;
    size_t need=used+add;
    if (need<=*capacity) return LIE_OK;
    size_t next=*capacity ? *capacity : 16;
    while (next<need) {
        if (next>SIZE_MAX/(2*sizeof(**ids))) { next=need; break; }
        next*=2;
    }
    int32_t *grown=realloc(*ids,next*sizeof(**ids));
    if (!grown) return LIE_RESOURCE_LIMIT;
    *ids=grown; *capacity=next;
    return LIE_OK;
}
static lie_status ordinary(const lie_qwen_tokenizer *t, const char *text, size_t n,
                           int32_t **ids, size_t *capacity, size_t *used) {
    if (!n) return LIE_OK;
    lie_qwen35_pieces pieces={0};
    lie_status status=lie_qwen35_split(text,n,&pieces);
    if (status!=LIE_OK) return status;
    status=reserve(ids,capacity,*used,pieces.bytes);
    if (status!=LIE_OK) { lie_qwen35_pieces_close(&pieces); return status; }
    for (size_t i=0;i<pieces.count;++i) {
        size_t start=pieces.offsets[i];
        status=lie_byte_bpe_piece(t->byte_ids,t->merges,t->merge_cap,
                                  (unsigned char *)pieces.text+start,
                                  pieces.offsets[i+1]-start,*ids,used);
        if (status!=LIE_OK) break;
    }
    lie_qwen35_pieces_close(&pieces);
    return status;
}
/* Cached next occurrences retain the pinned scanner's earliest/longest
 * selection and avoid rescanning the whole suffix after every delimiter. */
static size_t find_special(const char *text,size_t bytes,const token *tok,size_t start) {
    if (start>bytes || tok->bytes>bytes-start) return SIZE_MAX;
    size_t last=bytes-tok->bytes;
    while (start<=last) {
        const char *p=memchr(text+start,tok->name[0],last-start+1);
        if (!p) break;
        start=(size_t)(p-text);
        if (!memcmp(p,tok->name,tok->bytes)) return start;
        ++start;
    }
    return SIZE_MAX;
}
static lie_status tokenize_owned(const lie_qwen_tokenizer *t,const char *text,size_t n,
                                 int special,int32_t **out,size_t *count,
                                 const char **reason) {
    size_t work_capacity=n<4096?n:4096;
    int32_t *ids=malloc(work_capacity*sizeof(*ids));
    size_t *occurrence=special && t->special_count?malloc(t->special_count*sizeof(*occurrence)):NULL;
    if (!ids || (special && t->special_count && !occurrence)) {
        free(ids);free(occurrence);
        *reason="Cannot allocate token work space";
        return LIE_RESOURCE_LIMIT;
    }
    size_t used=0,pos=0;
    lie_status status=LIE_OK;
    if (!occurrence) status=ordinary(t,text,n,&ids,&work_capacity,&used);
    else {
        for (uint32_t k=0;k<t->special_count;++k)
            occurrence[k]=find_special(text,n,&t->tokens[t->special_ids[k]],0);
        while (pos<n) {
            size_t next=SIZE_MAX,length=0;uint32_t best=UINT32_MAX;
            for (uint32_t k=0;k<t->special_count;++k) {
                const token *tok=&t->tokens[t->special_ids[k]];
                if (occurrence[k]!=SIZE_MAX && occurrence[k]<pos)
                    occurrence[k]=find_special(text,n,tok,pos);
                size_t found=occurrence[k];
                if (found!=SIZE_MAX && (next==SIZE_MAX || found<next ||
                    (found==next && tok->bytes>length))) {
                    next=found;length=tok->bytes;best=t->special_ids[k];
                }
            }
            if (next==SIZE_MAX) {
                status=ordinary(t,text+pos,n-pos,&ids,&work_capacity,&used);
                break;
            }
            if (next>pos) {
                status=ordinary(t,text+pos,next-pos,&ids,&work_capacity,&used);
                if (status!=LIE_OK) break;
            }
            status=reserve(&ids,&work_capacity,used,1);
            if (status!=LIE_OK) break;
            ids[used++]=(int32_t)best;pos=next+length;
        }
    }
    free(occurrence);
    if (status!=LIE_OK) {
        free(ids);
        *reason="Cannot tokenize qwen35 input";
        return status;
    }
    *out=ids;*count=used;
    return LIE_OK;
}
lie_status lie_qwen_tokenize(const lie_qwen_tokenizer *t, const char *text, size_t n,
                            int special, int32_t *out, size_t capacity, size_t *required,
                            lie_error *e) {
    if (required) *required=0;
    if (!t || !required || (!text && n) || (!out && capacity) || (special!=0 && special!=1))
        return fail(e,LIE_INVALID,"Invalid Qwen tokenizer arguments");
    if (n>LIE_QWEN_TOKENIZER_MAX_INPUT_BYTES) return fail(e,LIE_RESOURCE_LIMIT,"Qwen tokenizer input exceeds 32 MiB");
    if (!n) return LIE_OK;
    int32_t *ids=NULL;size_t used=0;const char *reason=NULL;
    lie_status status=tokenize_owned(t,text,n,special,&ids,&used,&reason);
    if (status!=LIE_OK) return fail(e,status,reason);
    *required=used;
    if (used>capacity) status=LIE_BUFFER_SMALL;
    else if (used && out) memcpy(out,ids,used*sizeof(*ids));
    free(ids);
    return status==LIE_OK ? status :
        fail(e,status,status==LIE_BUFFER_SMALL ? "Qwen token buffer is too small" :
            "Cannot tokenize qwen35 input");
}
lie_status lie_qwen_tokenize_alloc(const lie_qwen_tokenizer *t,const char *text,size_t n,
                                  int special,int32_t **out,size_t *count,lie_error *e) {
    if (count) *count=0;
    if (!t || !out || *out || !count || (!text && n) || (special!=0 && special!=1))
        return fail(e,LIE_INVALID,"Invalid Qwen tokenizer arguments");
    if (n>LIE_QWEN_TOKENIZER_MAX_INPUT_BYTES)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen tokenizer input exceeds 32 MiB");
    if (!n) return LIE_OK;
    const char *reason=NULL;
    lie_status status=tokenize_owned(t,text,n,special,out,count,&reason);
    return status==LIE_OK ? status : fail(e,status,reason);
}
void lie_qwen_token_ids_free(int32_t **ptr) {
    if (!ptr) return;
    free(*ptr);*ptr=NULL;
}

lie_status lie_qwen_tokenize_prompt(const lie_qwen_tokenizer *t,
    const char *text, size_t bytes, const lie_prompt_span *content,
    size_t content_count, size_t begin, size_t end, int32_t *out,
    size_t capacity, size_t *required, lie_error *e) {
    if (required) *required=0;
    if (!t || !required || (!out && capacity) || content_count>LIE_PROMPT_MAX_SPANS)
        return fail(e,LIE_INVALID,"Invalid Qwen prompt token destination");
    if (bytes>LIE_QWEN_TOKENIZER_MAX_INPUT_BYTES)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen prompt exceeds 32 MiB");
    lie_prompt_description d;
    lie_prompt_description_init(&d);
    d.text=text; d.bytes=bytes; d.begin=begin; d.end=end;
    d.content=content; d.content_count=content_count;
    d.specials=t->specials; d.special_count=t->special_count;
    size_t count=0, total=0, plan_capacity=content_count*2+1;
    lie_prompt_segment *plan=malloc(plan_capacity*sizeof(*plan));
    if (!plan) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen prompt plan");
    lie_status status=LIE_INVALID;
    if (lie_prompt_plan(&d,plan,plan_capacity,&count)!=LIE_PROMPT_OK) {
        free(plan);
        return fail(e,LIE_INVALID,"Invalid literal-content tokenization plan");
    }
    for (size_t i=0;i<count;++i) {
        size_t need=0;
        status=lie_qwen_tokenize(t,text+plan[i].offset,plan[i].bytes,
            plan[i].parse_special,NULL,0,&need,e);
        if ((status!=LIE_OK && status!=LIE_BUFFER_SMALL) || need>SIZE_MAX/sizeof(int32_t)-total) {
            free(plan);
            return status==LIE_OK || status==LIE_BUFFER_SMALL ? LIE_RESOURCE_LIMIT : status;
        }
        total+=need;
    }
    if (total>capacity) {
        *required=total; free(plan);
        return fail(e,LIE_BUFFER_SMALL,"Qwen prompt token buffer is too small");
    }
    int32_t *ids=total?malloc(total*sizeof(*ids)):NULL;
    if (total && !ids) { free(plan); return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen prompt tokens"); }
    size_t used=0;
    status=LIE_OK;
    for (size_t i=0;i<count;++i) {
        size_t need=0;
        status=lie_qwen_tokenize(t,text+plan[i].offset,plan[i].bytes,
            plan[i].parse_special,ids?ids+used:NULL,total-used,&need,e);
        if (status!=LIE_OK) break;
        used+=need;
    }
    if (status==LIE_OK) {
        if (used) memcpy(out,ids,used*sizeof(*ids));
        *required=used;
    }
    free(ids); free(plan);
    return status;
}

static int hex_digit(unsigned char c) {
    if (c>='0' && c<='9') return c-'0';
    if (c>='a' && c<='f') return c-'a'+10;
    if (c>='A' && c<='F') return c-'A'+10;
    return -1;
}

/* Match the pinned Gufo byte-unescape rule: an unmapped UTF-8 sequence stays
 * byte-for-byte intact, even when its continuation bytes are malformed. */
static size_t decoded_unit(const lie_qwen_tokenizer *t, const unsigned char *p,
                           size_t left, uint16_t *value) {
    unsigned cp=p[0]; size_t width=1;
    if ((p[0]&0xe0)==0xc0 && left>=2) {
        cp=((unsigned)(p[0]&0x1f)<<6)|(p[1]&0x3f); width=2;
    } else if ((p[0]&0xf0)==0xe0 && left>=3) {
        cp=((unsigned)(p[0]&0x0f)<<12)|((unsigned)(p[1]&0x3f)<<6)|(p[2]&0x3f);
        width=3;
    } else if ((p[0]&0xf8)==0xf0 && left>=4) {
        cp=((unsigned)(p[0]&0x07)<<18)|((unsigned)(p[1]&0x3f)<<12)|
            ((unsigned)(p[2]&0x3f)<<6)|(p[3]&0x3f);
        width=4;
    }
    *value=cp<324?t->decoded_byte[cp]:UINT16_MAX;
    return width;
}

lie_status lie_qwen_token_text(const lie_qwen_tokenizer *t, int32_t id,
                               char *out, size_t capacity, size_t *required,
                               lie_error *e) {
    if (required) *required=0;
    if (!t || id<0 || (uint32_t)id>=t->count || !required || (!out && capacity))
        return fail(e,LIE_INVALID,"Invalid Qwen token text arguments");
    const token *tok=&t->tokens[id];
    if (special_name(tok->name,tok->bytes)) {
        *required=tok->bytes;
        if (capacity<tok->bytes) return fail(e,LIE_BUFFER_SMALL,"Qwen token text buffer is too small");
        if (tok->bytes) memcpy(out,tok->name,tok->bytes);
        return LIE_OK;
    }
    if (tok->bytes==6 && !memcmp(tok->name,"<0x",3) && tok->name[5]=='>' &&
        hex_digit(tok->name[3])>=0 && hex_digit(tok->name[4])>=0) {
        *required=1;
        if (!capacity) return fail(e,LIE_BUFFER_SMALL,"Qwen token text buffer is too small");
        out[0]=(char)((hex_digit(tok->name[3])<<4)|hex_digit(tok->name[4]));
        return LIE_OK;
    }
    size_t bytes=0;
    for (size_t at=0;at<tok->bytes;) {
        uint16_t value;
        size_t width=decoded_unit(t,tok->name+at,tok->bytes-at,&value);
        bytes+=value!=UINT16_MAX?1:width;
        at+=width;
    }
    *required=bytes;
    if (capacity<bytes) return fail(e,LIE_BUFFER_SMALL,"Qwen token text buffer is too small");
    size_t written=0;
    for (size_t at=0;at<tok->bytes;) {
        uint16_t value;
        size_t width=decoded_unit(t,tok->name+at,tok->bytes-at,&value);
        if (value!=UINT16_MAX) out[written++]=(char)value;
        else { memcpy(out+written,tok->name+at,width); written+=width; }
        at+=width;
    }
    return LIE_OK;
}
