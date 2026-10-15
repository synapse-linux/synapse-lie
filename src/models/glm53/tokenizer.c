/* SPDX-License-Identifier: MIT */
#include "lie/glm53_tokenizer.h"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INPUT_LIMIT (8u * 1024u * 1024u)
typedef struct { unsigned char *data; size_t size; uint32_t type; } token;
typedef struct { uint64_t key; uint32_t rank, result; } merge;
struct lie_glm53_tokenizer {
    token *tokens;
    uint32_t count, byte_ids[256], *index, *special_ids, special_count;
    size_t index_cap, merge_cap;
    merge *merges;
    pcre2_code *pattern;
};
static lie_status fail(lie_error *e, lie_status s, const char *msg) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", msg);
    return s;
}
static uint64_t le(const unsigned char *p, size_t n) {
    uint64_t v = 0;
    for (size_t i=0; i<n; ++i) v |= (uint64_t)p[i] << (8*i);
    return v;
}
static uint64_t hash(const unsigned char *p, size_t n) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i=0; i<n; ++i) h = (h ^ p[i]) * UINT64_C(1099511628211);
    return h;
}
static uint64_t pair_hash(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
/* GPT-2 byte alphabet is entirely within U+0021..U+0143. */
static unsigned char *unmap(const unsigned char *p, size_t n, size_t *bytes) {
    unsigned char *out = malloc(n ? n : 1);
    if (!out) return NULL;
    *bytes=0;
    for (size_t i=0; i<n;) {
        uint32_t cp=p[i++];
        if (cp>=128) {
            if (cp<0xc2 || cp>0xc5 || i==n || (p[i]&0xc0)!=0x80) { free(out); return NULL; }
            cp=((cp&31)<<6)|(p[i++]&63);
        }
        int b = cp>=256 && cp<=288 ? (int)cp-256 :
                cp>=289 && cp<=322 ? (int)cp-162 : cp==323 ? 173 :
                (cp>=33 && cp<=126) || (cp>=161 && cp<=172) || (cp>=174 && cp<=255) ? (int)cp : -1;
        if (b<0) { free(out); return NULL; }
        out[(*bytes)++]=(unsigned char)b;
    }
    return out;
}
static int next_string(const lie_gguf_value *v, size_t *off, const unsigned char **p, size_t *n) {
    if (*off>v->bytes || v->bytes-*off<8) return 0;
    uint64_t len=le(v->data+*off,8); *off+=8;
    if (len>v->bytes-*off) return 0;
    *n=(size_t)len; *p=v->data+*off; *off+=*n; return 1;
}
static uint32_t lookup(const lie_glm53_tokenizer *t, const unsigned char *p, size_t n) {
    size_t slot=(size_t)hash(p,n)&(t->index_cap-1);
    while (t->index[slot]) {
        uint32_t id=t->index[slot]-1;
        if (t->tokens[id].size==n && !memcmp(t->tokens[id].data,p,n)) return id;
        slot=(slot+1)&(t->index_cap-1);
    }
    return UINT32_MAX;
}
static const merge *find_merge(const lie_glm53_tokenizer *t, uint32_t a, uint32_t b) {
    uint64_t key=((uint64_t)a<<32)|b;
    size_t slot=(size_t)pair_hash(key)&(t->merge_cap-1);
    while (t->merges[slot].rank) {
        if (t->merges[slot].key==key) return &t->merges[slot];
        slot=(slot+1)&(t->merge_cap-1);
    }
    return NULL;
}
void lie_glm53_tokenizer_close(lie_glm53_tokenizer **ptr) {
    if (!ptr || !*ptr) return;
    lie_glm53_tokenizer *t=*ptr; *ptr=NULL;
    if (t->tokens) for (uint32_t i=0; i<t->count; ++i) free(t->tokens[i].data);
    free(t->tokens); free(t->special_ids); free(t->index); free(t->merges); pcre2_code_free(t->pattern); free(t);
}
lie_status lie_glm53_tokenizer_open(const lie_gguf_catalog *c, lie_glm53_tokenizer **out, lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing tokenizer output");
    *out=NULL;
    lie_gguf_value v, types, merges;
    if (!c || !lie_gguf_metadata(c,"tokenizer.ggml.model",&v) || !lie_gguf_string_equal(&v,"gpt2") ||
        !lie_gguf_metadata(c,"tokenizer.ggml.pre",&v) || !lie_gguf_string_equal(&v,"glm4") ||
        !lie_gguf_metadata(c,"tokenizer.ggml.tokens",&v) || v.type!=9 || v.element_type!=8 || v.count<256 || v.count>200000 ||
        !lie_gguf_metadata(c,"tokenizer.ggml.token_type",&types) || types.type!=9 || types.element_type!=5 || types.count!=v.count || types.bytes!=4*v.count ||
        !lie_gguf_metadata(c,"tokenizer.ggml.merges",&merges) || merges.type!=9 || merges.element_type!=8 || merges.count>1000000)
        return fail(e,LIE_UNSUPPORTED,"Unsupported glm4 vocabulary metadata");
    lie_glm53_tokenizer *t=calloc(1,sizeof(*t));
    if (!t) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate tokenizer");
    t->count=(uint32_t)v.count;
    t->index_cap=512; while (t->index_cap<2*v.count) t->index_cap*=2;
    t->merge_cap=2; while (t->merge_cap<2*merges.count) t->merge_cap*=2;
    t->tokens=calloc(t->count,sizeof(*t->tokens));
    t->index=calloc(t->index_cap,sizeof(*t->index));
    t->special_ids=calloc(t->count,sizeof(*t->special_ids));
    t->merges=calloc(t->merge_cap,sizeof(*t->merges));
    lie_status status=LIE_INVALID;
    const char *why="Malformed glm4 vocabulary";
    if (!t->tokens || !t->index || !t->merges || !t->special_ids) goto memory;
    size_t off=0;
    for (uint32_t i=0; i<t->count; ++i) {
        const unsigned char *p; size_t n;
        if (!next_string(&v,&off,&p,&n) || !n || n>65536) goto error;
        token *tok=&t->tokens[i]; tok->type=(uint32_t)le(types.data+4*i,4);
        if (tok->type==1) tok->data=unmap(p,n,&tok->size);
        else if (tok->type==3 || tok->type==4 || tok->type==5) {
            tok->data=malloc(n); tok->size=n;
            if (tok->data) memcpy(tok->data,p,n);
        } else goto error;
        if (!tok->data) goto error;
        if (tok->type==5) continue;
        if (tok->type==3 || tok->type==4) t->special_ids[t->special_count++]=i;
        size_t slot=(size_t)hash(tok->data,tok->size)&(t->index_cap-1);
        while (t->index[slot]) {
            token *old=&t->tokens[t->index[slot]-1];
            if (old->size==tok->size && !memcmp(old->data,tok->data,tok->size)) goto error;
            slot=(slot+1)&(t->index_cap-1);
        }
        t->index[slot]=i+1;
    }
    if (off!=v.bytes) goto error;
    for (unsigned b=0; b<256; ++b) {
        unsigned char byte=(unsigned char)b;
        t->byte_ids[b]=lookup(t,&byte,1);
        if (t->byte_ids[b]==UINT32_MAX || t->tokens[t->byte_ids[b]].type!=1) goto error;
    }
    off=0;
    for (uint32_t i=0; i<merges.count; ++i) {
        const unsigned char *p; size_t n;
        if (!next_string(&merges,&off,&p,&n) || n>131072) goto error;
        const unsigned char *space=memchr(p,' ',n);
        if (!space || space==p || space==p+n-1 || memchr(space+1,' ',(size_t)(p+n-space-1))) goto error;
        size_t na=0, nb=0;
        unsigned char *a=unmap(p,(size_t)(space-p),&na), *b=unmap(space+1,(size_t)(p+n-space-1),&nb);
        if (!a || !b) { free(a); free(b); goto error; }
        uint32_t ia=lookup(t,a,na), ib=lookup(t,b,nb);
        unsigned char *joined=realloc(a,na+nb);
        if (!joined) { free(a); free(b); goto memory; }
        memcpy(joined+na,b,nb); free(b);
        uint32_t target=lookup(t,joined,na+nb); free(joined);
        if (ia==UINT32_MAX || ib==UINT32_MAX || target==UINT32_MAX ||
            t->tokens[ia].type!=1 || t->tokens[ib].type!=1 || t->tokens[target].type!=1) goto error;
        uint64_t key=((uint64_t)ia<<32)|ib;
        size_t slot=(size_t)pair_hash(key)&(t->merge_cap-1);
        while (t->merges[slot].rank) {
            if (t->merges[slot].key==key) goto error;
            slot=(slot+1)&(t->merge_cap-1);
        }
        t->merges[slot]=(merge){key,i+1,target};
    }
    if (off!=merges.bytes) goto error;
    /* glm4/ChatGLM4 split, evaluated with Unicode properties rather than
     * approximating non-ASCII letters. PCRE2 is an existing system dependency. */
    static const char pattern[]="(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    int code; PCRE2_SIZE where;
    t->pattern=pcre2_compile((PCRE2_SPTR)pattern,PCRE2_ZERO_TERMINATED,PCRE2_UTF|PCRE2_UCP,&code,&where,NULL);
    if (!t->pattern) { why="Cannot compile glm4 token split"; goto error; }
    *out=t; return LIE_OK;
memory:
    status=LIE_RESOURCE_LIMIT; why="Cannot allocate tokenizer tables";
error:
    lie_glm53_tokenizer_close(&t); return fail(e,status,why);
}

typedef struct { uint32_t id, prev, next, version; } node;
typedef struct { uint32_t rank, left, right, lv, rv, result; } candidate;
static int before(candidate a, candidate b) { return a.rank<b.rank || (a.rank==b.rank && a.left<b.left); }
static void push(candidate *heap, size_t *count, candidate c) {
    size_t i=(*count)++;
    while (i && before(c,heap[(i-1)/2])) { heap[i]=heap[(i-1)/2]; i=(i-1)/2; }
    heap[i]=c;
}
static candidate pop(candidate *heap, size_t *count) {
    candidate out=heap[0], last=heap[--*count]; size_t i=0;
    while (2*i+1<*count) {
        size_t child=2*i+1;
        if (child+1<*count && before(heap[child+1],heap[child])) ++child;
        if (!before(heap[child],last)) break;
        heap[i]=heap[child]; i=child;
    }
    if (*count) heap[i]=last;
    return out;
}
static void enqueue(const lie_glm53_tokenizer *t, node *nodes, candidate *heap, size_t *n, uint32_t a) {
    if (a==UINT32_MAX) return;
    uint32_t b=nodes[a].next;
    if (b==UINT32_MAX) return;
    const merge *m=find_merge(t,nodes[a].id,nodes[b].id);
    if (m) push(heap,n,(candidate){m->rank,a,b,nodes[a].version,nodes[b].version,m->result});
}
static lie_status piece(const lie_glm53_tokenizer *t, const unsigned char *p, size_t n, int32_t *out, size_t *used) {
    if (!n) return LIE_OK;
    node *nodes=malloc(n*sizeof(*nodes));
    /* At most n-1 initial candidates plus two per successful merge. */
    candidate *heap=malloc(3*n*sizeof(*heap)); size_t count=0;
    if (!nodes || !heap) { free(nodes); free(heap); return LIE_RESOURCE_LIMIT; }
    for (uint32_t i=0; i<n; ++i) nodes[i]=(node){t->byte_ids[p[i]],i?i-1:UINT32_MAX,i+1<n?i+1:UINT32_MAX,0};
    for (uint32_t i=0; i<n; ++i) enqueue(t,nodes,heap,&count,i);
    while (count) {
        candidate c=pop(heap,&count);
        node *a=&nodes[c.left], *b=&nodes[c.right];
        if (a->version!=c.lv || b->version!=c.rv || a->next!=c.right) continue;
        a->id=c.result; a->next=b->next; ++a->version; ++b->version;
        if (b->next!=UINT32_MAX) nodes[b->next].prev=c.left;
        enqueue(t,nodes,heap,&count,a->prev); enqueue(t,nodes,heap,&count,c.left);
    }
    for (uint32_t i=0; i!=UINT32_MAX; i=nodes[i].next) out[(*used)++]=(int32_t)nodes[i].id;
    free(nodes); free(heap); return LIE_OK;
}
static lie_status ordinary(const lie_glm53_tokenizer *t, pcre2_match_data *match, const char *text, size_t n, int32_t *out, size_t *used) {
    for (size_t pos=0; pos<n;) {
        int rc=pcre2_match(t->pattern,(PCRE2_SPTR)text,n,pos,PCRE2_ANCHORED|(pos?PCRE2_NO_UTF_CHECK:0),match,NULL);
        if (rc<0) return LIE_INVALID;
        PCRE2_SIZE *range=pcre2_get_ovector_pointer(match);
        if (range[0]!=pos || range[1]<=pos) return LIE_INVALID;
        lie_status s=piece(t,(const unsigned char *)text+pos,range[1]-pos,out,used);
        if (s!=LIE_OK) return s;
        pos=range[1];
    }
    return LIE_OK;
}
lie_status lie_glm53_tokenize(const lie_glm53_tokenizer *t, const char *text, size_t n, int special,
                            int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    if (required) *required=0;
    if (!t || !required || (!text && n) || (!out && capacity) || (special!=0 && special!=1))
        return fail(e,LIE_INVALID,"Invalid tokenizer arguments");
    if (n>INPUT_LIMIT) return fail(e,LIE_RESOURCE_LIMIT,"Tokenizer input exceeds 8 MiB");
    int32_t *ids=malloc((n?n:1)*sizeof(*ids));
    pcre2_match_data *match=pcre2_match_data_create_from_pattern(t->pattern,NULL);
    if (!ids || !match) { free(ids); pcre2_match_data_free(match); return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate tokenizer work space"); }
    size_t used=0, start=0, pos=0; lie_status status=LIE_OK;
    if (special) while (pos<n) {
        uint32_t best=UINT32_MAX; size_t length=0;
        for (uint32_t k=0; k<t->special_count; ++k) {
            uint32_t i=t->special_ids[k];
            const token *tok=&t->tokens[i];
            if ((tok->type==3 || tok->type==4) && tok->size>length && tok->size<=n-pos && !memcmp(text+pos,tok->data,tok->size)) { best=i; length=tok->size; }
        }
        if (best==UINT32_MAX) { ++pos; continue; }
        status=ordinary(t,match,text+start,pos-start,ids,&used);
        if (status!=LIE_OK) break;
        ids[used++]=(int32_t)best; pos+=length; start=pos;
    }
    if (status==LIE_OK && start<n) status=ordinary(t,match,text+start,n-start,ids,&used);
    if (status==LIE_OK) {
        *required=used;
        if (used>capacity) status=LIE_BUFFER_SMALL;
        else if (used) memcpy(out,ids,used*sizeof(*ids));
    }
    free(ids); pcre2_match_data_free(match);
    return status==LIE_OK ? status : fail(e,status,status==LIE_BUFFER_SMALL ? "Token buffer is too small" : "Cannot tokenize glm4 input");
}
lie_status lie_glm53_token_bytes(const lie_glm53_tokenizer *t, int32_t id, void *out, size_t capacity, size_t *required, lie_error *e) {
    if (required) *required=0;
    if (!t || !required || id<0 || (uint32_t)id>=t->count || (!out && capacity)) return fail(e,LIE_INVALID,"Invalid token byte arguments");
    const token *tok=&t->tokens[id];
    if (tok->type==5) return fail(e,LIE_UNSUPPORTED,"Unused vocabulary token");
    *required=tok->size;
    if (tok->size>capacity) return fail(e,LIE_BUFFER_SMALL,"Token byte buffer is too small");
    memcpy(out,tok->data,tok->size); return LIE_OK;
}
lie_status lie_glm53_token_is_control(const lie_glm53_tokenizer *t, int32_t id,
                                    uint32_t *out, lie_error *e) {
    if (!t || !out || id<0 || (uint32_t)id>=t->count)
        return fail(e,LIE_INVALID,"Invalid GLM control-token query");
    const uint32_t type=t->tokens[id].type;
    if (type==5) return fail(e,LIE_UNSUPPORTED,"Unused vocabulary token");
    *out=(type==3 || type==4)?1u:0u;
    return LIE_OK;
}
