/* SPDX-License-Identifier: MIT */
/* Keyed sampling derived from TensorFold engine/exact_sampling.py at
 * 191188075bca56a7c71074a79375eb4c1cb22e1c. Copyright (c) 2026 TensorFold
 * contributors; MIT notice: third_party/TensorFold-LICENSE. Bounded C17
 * ownership, full-vocabulary heap selection and validation are LIE-owned.
 * The separately attributed pairwise reducer retains its BSD-3-Clause notice. */
/* Physical candidate IDs and min-p threshold follow choose_rows at pinned
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; existing AR ABI/math is retained. */
#include "lie/sampling.h"
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sampling_sum.h"
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && sizeof(double)==8 && DBL_MANT_DIG==53,"Sampling requires IEEE binary32/binary64");
typedef struct { double value;uint32_t id; } candidate;
struct lie_sampler { lie_sampling options;uint32_t vocab,count;candidate *rows;double *mass; };
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static int span(const void *p,size_t n,size_t align) { uintptr_t x=(uintptr_t)p;return x && !(x%align) && n<=UINTPTR_MAX-x; }
static int overlap(const void *p,size_t n,const void *q,size_t m) { uintptr_t x=(uintptr_t)p,y=(uintptr_t)q;return x<y+m && y<x+n; }
lie_status lie_sampler_plan(uint32_t vocab,const lie_sampling *o,size_t *out,lie_error *e) {
    if(!vocab || vocab>INT32_MAX || !o || !out || !isfinite(o->temperature) || !isfinite(o->top_p) || o->top_p<0 || o->top_p>1)return fail(e,LIE_INVALID,"Invalid sampling configuration");
    uint64_t n=o->temperature<=0?0:(!o->top_k || o->top_k>vocab?vocab:o->top_k);
    if(n>(SIZE_MAX-sizeof(lie_sampler))/(sizeof(candidate)+sizeof(double)))return fail(e,LIE_INVALID,"Sampling workspace size overflows");
    *out=sizeof(lie_sampler)+(size_t)n*(sizeof(candidate)+sizeof(double));return LIE_OK;
}
lie_status lie_sampler_create(uint32_t vocab,const lie_sampling *o,size_t budget,lie_sampler **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid sampler destination");
    size_t bytes;lie_status r=lie_sampler_plan(vocab,o,&bytes,e);if(r!=LIE_OK)return r;
    if(bytes>budget)return fail(e,LIE_RESOURCE_LIMIT,"Sampling workspace exceeds budget");
    lie_sampler *s=calloc(1,bytes);if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate sampling workspace");
    s->options=*o;s->vocab=vocab;s->count=(uint32_t)((bytes-sizeof(*s))/(sizeof(candidate)+sizeof(double)));
    s->rows=(candidate*)(s+1);s->mass=(double*)(s->rows+s->count);*out=s;return LIE_OK;
}
void lie_sampler_destroy(lie_sampler **s) { if(s) { free(*s);*s=NULL; } }
static uint64_t mix(uint64_t x) { x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);return x^(x>>31); }
double lie_sampling_uniform(uint64_t seed,uint64_t position,uint32_t id) {
    uint64_t x=mix(seed+UINT64_C(0x9e3779b97f4a7c15));x=mix(x^(position*UINT64_C(0xd1b54a32d192ed03)));x=mix(x^id);
    return (double)(x>>11)*0x1p-53+0x1p-54;
}
static int better(const candidate *a,const candidate *b) { return a->value>b->value || (a->value==b->value && a->id<b->id); }
static void swap(candidate *a,candidate *b) { double value=a->value;uint32_t id=a->id;a->value=b->value;a->id=b->id;b->value=value;b->id=id; }
static void sift(candidate *a,uint32_t n) {
    uint32_t at=0;
    while(at<n/2) {
        uint32_t child=at*2+1;
        if(child+1<n && better(a+child,a+child+1))++child;
        if(!better(a+at,a+child))break;
        swap(a+at,a+child);at=child;
    }
}
static lie_status choose(lie_sampler *s,const void *data,const int32_t *ids,size_t count,unsigned bf16,uint64_t position,double min_p,int32_t *out,lie_error *e) {
    size_t unit=bf16?sizeof(uint16_t):sizeof(float);
    if(!s || (ids?(!count || count>s->vocab):count!=s->vocab) || !isfinite(min_p) || min_p<0 || count>SIZE_MAX/unit ||
       !span(data,count*unit,unit) || !span(out,sizeof(*out),_Alignof(int32_t)) || overlap(data,count*unit,out,sizeof(*out)) ||
       (ids && (count>SIZE_MAX/sizeof(*ids) || !span(ids,count*sizeof(*ids),_Alignof(int32_t)) || overlap(ids,count*sizeof(*ids),out,sizeof(*out)))))return fail(e,LIE_INVALID,"Invalid sampling row or token destination");
    if(fegetround()!=FE_TONEAREST)return fail(e,LIE_UNSUPPORTED,"Sampling requires round-to-nearest arithmetic");
    uint32_t n=0;candidate best={-INFINITY,0};
    for(uint32_t col=0;col<count;++col) {
        if(ids && ids[col]<0)return fail(e,LIE_INVALID,"Invalid physical sampling token ID");
        uint32_t id=ids?(uint32_t)ids[col]:col;
        float v;
        if(bf16) { uint32_t bits=(uint32_t)((const uint16_t*)data)[col]<<16;memcpy(&v,&bits,4); }
        else v=((const float*)data)[col];
        if(isnan(v) || v==INFINITY)return fail(e,LIE_BACKEND_FAILED,"Sampling logits contain NaN or positive infinity");
        if(v==-INFINITY)continue;
        candidate c={(double)v,id};
        if(!s->count) { if(better(&c,&best))best=c;continue; }
        if(n<s->count) {
            uint32_t at=n++;s->rows[at]=c;
            while(at && better(s->rows+(at-1)/2,s->rows+at)) { swap(s->rows+(at-1)/2,s->rows+at);at=(at-1)/2; }
        } else if(better(&c,s->rows)) { s->rows[0]=c;sift(s->rows,n); }
    }
    if(!s->count) { if(best.value==-INFINITY)return fail(e,LIE_BACKEND_FAILED,"Sampling row has no eligible token");*out=(int32_t)best.id;return LIE_OK; }
    if(!n)return fail(e,LIE_BACKEND_FAILED,"Sampling row has no eligible token");
    for(uint32_t k=n;k>1;--k) { swap(s->rows,s->rows+k-1);sift(s->rows,k-1); }
    double temperature=fmax(s->options.temperature,1e-6);
    for(uint32_t i=0;i<n;++i)s->rows[i].value/=temperature;
    uint32_t keep=n;
    if(s->options.top_p>0 && s->options.top_p<1) {
        for(uint32_t i=0;i<n;++i)s->mass[i]=exp(s->rows[i].value-s->rows[0].value);
        double total=sampling_sum(s->mass,n),cumulative=0;
        for(uint32_t i=0;i<n;++i) { cumulative+=s->mass[i]/total;if(cumulative>=s->options.top_p) { keep=i+1;break; } }
    }
    if(min_p>0) {double threshold=s->rows[0].value+log(min_p);uint32_t retained=0;while(retained<keep && s->rows[retained].value>=threshold)++retained;keep=retained;}
    double maximum=-INFINITY;uint32_t token=s->rows[0].id;
    for(uint32_t i=0;i<keep;++i) {
        double u=lie_sampling_uniform(s->options.seed,position,s->rows[i].id);
        double score=u==1?INFINITY:s->rows[i].value-log(-log(u));
        if(score>maximum) { maximum=score;token=s->rows[i].id; }
    }
    *out=(int32_t)token;return LIE_OK;
}
lie_status lie_sampler_bf16(lie_sampler *s,const uint16_t *v,size_t n,uint64_t p,int32_t *out,lie_error *e) { return choose(s,v,NULL,n,1,p,0,out,e); }
lie_status lie_sampler_f32(lie_sampler *s,const float *v,size_t n,uint64_t p,int32_t *out,lie_error *e) { return choose(s,v,NULL,n,0,p,0,out,e); }
lie_status lie_sampler_candidates_f32(lie_sampler *s,const float *v,const int32_t *ids,size_t n,uint64_t p,double min_p,int32_t *out,lie_error *e) {
    if(!ids)return fail(e,LIE_INVALID,"Missing physical candidate IDs");
    return choose(s,v,ids,n,0,p,min_p,out,e);
}

/* Fixed-size streaming SHA-256 for TensorFold's prompt-derived seed, not a
 * cryptographic service or persisted model identity. No prompt-sized string. */
typedef struct { uint32_t h[8];uint64_t bytes;unsigned used;unsigned char block[64]; } sha;
static uint32_t ror(uint32_t x,unsigned n) { return (x>>n)|(x<<(32-n)); }
static void compress(sha *s) {
    static const uint32_t k[64]={
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t w[64];for(unsigned i=0;i<16;++i)w[i]=((uint32_t)s->block[4*i]<<24)|((uint32_t)s->block[4*i+1]<<16)|((uint32_t)s->block[4*i+2]<<8)|s->block[4*i+3];
    for(unsigned i=16;i<64;++i) { uint32_t x=w[i-15],y=w[i-2];w[i]=w[i-16]+(ror(x,7)^ror(x,18)^(x>>3))+w[i-7]+(ror(y,17)^ror(y,19)^(y>>10)); }
    uint32_t a=s->h[0],b=s->h[1],c=s->h[2],d=s->h[3],e=s->h[4],f=s->h[5],g=s->h[6],h=s->h[7];
    for(unsigned i=0;i<64;++i) { uint32_t t=h+(ror(e,6)^ror(e,11)^ror(e,25))+((e&f)^(~e&g))+k[i]+w[i];uint32_t u=(ror(a,2)^ror(a,13)^ror(a,22))+((a&b)^(a&c)^(b&c));h=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u; }
    s->h[0]+=a;s->h[1]+=b;s->h[2]+=c;s->h[3]+=d;s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=h;
}
static void byte(sha *s,unsigned char c) { s->block[s->used++]=c;++s->bytes;if(s->used==64) { compress(s);s->used=0; } }
static void decimal(sha *s,uint64_t n) { unsigned char d[20];unsigned count=0;do { d[count++]=(unsigned char)('0'+n%10);n/=10; }while(n);while(count)byte(s,d[--count]); }
static lie_status seed_hash(const int32_t *tokens,size_t count,const char *salt,size_t salt_bytes,uint64_t *out,lie_error *e) {
    if(!salt || !salt_bytes || !out || salt_bytes>UINT64_MAX/8-1 || count>(UINT64_MAX/8-salt_bytes-1)/11 ||
       count>SIZE_MAX/sizeof(*tokens) || (count && !span(tokens,count*sizeof(*tokens),_Alignof(int32_t))))
        return fail(e,LIE_INVALID,"Invalid prompt seed input");
    sha s={.h={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19}};
    for(size_t i=0;i<count;++i) { if(tokens[i]<0)return fail(e,LIE_INVALID,"Invalid prompt seed token");if(i)byte(&s,',');decimal(&s,(uint32_t)tokens[i]); }
    byte(&s,'|');for(size_t i=0;i<salt_bytes;++i)byte(&s,(unsigned char)salt[i]);
    uint64_t bits=s.bytes*8;byte(&s,0x80);while(s.used!=56)byte(&s,0);for(unsigned i=0;i<8;++i)byte(&s,(unsigned char)(bits>>(56-8*i)));
    uint64_t seed=0;for(unsigned i=0;i<8;++i)seed|=(uint64_t)((s.h[i/4]>>(24-8*(i%4)))&255)<<(i*8);
    *out=seed&INT64_MAX;return LIE_OK;
}
lie_status lie_sampling_seed(const int32_t *tokens,size_t count,int64_t salt,uint64_t *out,lie_error *e) {
    char text[32];int n=snprintf(text,sizeof(text),"%lld",(long long)salt);
    if(n<=0 || (size_t)n>=sizeof(text))return fail(e,LIE_INVALID,"Invalid prompt seed salt");
    return seed_hash(tokens,count,text,(size_t)n,out,e);
}
lie_status lie_sampling_seed_from_environment(const int32_t *tokens,size_t count,uint64_t *out,lie_error *e) {
    enum { MAX_SALT_DIGITS=4300 };
    const char *raw=getenv("TENSORFOLD_SEED_SALT");
    if(!raw)return lie_sampling_seed(tokens,count,0,out,e);
    size_t bytes=strlen(raw);
    size_t first=0,last=bytes;
    while(first<last && (raw[first]==' ' || (raw[first]>='\t' && raw[first]<='\r')))++first;
    while(last>first && (raw[last-1]==' ' || (raw[last-1]>='\t' && raw[last-1]<='\r')))--last;
    if(first==last)return lie_sampling_seed(tokens,count,0,out,e);
    int negative=0;
    if(raw[first]=='+' || raw[first]=='-') { negative=raw[first]=='-';++first; }
    char digits[MAX_SALT_DIGITS+1];size_t n=0;
    for(size_t i=first;i<last;++i) {
        unsigned char c=(unsigned char)raw[i];
        if(c>='0' && c<='9') {
            if(n==MAX_SALT_DIGITS)return fail(e,LIE_INVALID,"TENSORFOLD_SEED_SALT has too many digits");
            digits[n++]=(char)c;
        } else if(c=='_' && i>first && i+1<last && raw[i-1]>='0' && raw[i-1]<='9' && raw[i+1]>='0' && raw[i+1]<='9') {
            continue;
        } else return fail(e,LIE_INVALID,"TENSORFOLD_SEED_SALT must be an integer");
    }
    if(!n)return fail(e,LIE_INVALID,"TENSORFOLD_SEED_SALT must be an integer");
    size_t zero=0;while(zero+1<n && digits[zero]=='0')++zero;
    int is_zero=1;for(size_t i=zero;i<n;++i)if(digits[i]!='0') { is_zero=0;break; }
    const char *salt=digits+zero;size_t salt_bytes=n-zero;
    if(is_zero) { salt="0";salt_bytes=1;negative=0; }
    char canonical[MAX_SALT_DIGITS+2];size_t at=0;
    if(negative)canonical[at++]='-';
    memcpy(canonical+at,salt,salt_bytes);at+=salt_bytes;
    return seed_hash(tokens,count,canonical,at,out,e);
}
