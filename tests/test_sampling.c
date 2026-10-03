/* SPDX-License-Identifier: MIT */
#include "lie/sampling.h"
#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sampling_golden.h"
static unsigned allocations,fail_allocation;static lie_error error;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t z) { ++allocations;if(fail_allocation) { fail_allocation=0;return NULL; }return __real_calloc(n,z); }
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"Sampling error: %s\n",error.message);assert(s==LIE_OK); }
static lie_sampler *create(unsigned vocab,lie_sampling o) { size_t n;lie_sampler *s=NULL;ok(lie_sampler_plan(vocab,&o,&n,&error));ok(lie_sampler_create(vocab,&o,n,&s,&error));return s; }
static float value(unsigned id,unsigned pattern) {
    uint32_t x=id*UINT32_C(1664525)+UINT32_C(1013904223);x^=x>>16;x*=UINT32_C(2246822519);x^=x>>13;
    float f=(float)((int32_t)(x&65535)-32768)/4096;
    if(pattern==1)f=(float)(x%3);else if(pattern==2)f=(float)(id%51)/8;else if(pattern==3)f=0;else if(pattern==4)f*=100;else if(pattern==5 && id%4==1)f=-INFINITY;
    return f;
}
static void golden(void) {
    for(size_t i=0;i<sizeof(uniform_cases)/sizeof(*uniform_cases);++i) {
        const struct uniform_case *c=uniform_cases+i;double f=lie_sampling_uniform(c->seed,c->position,c->token);uint64_t bits;memcpy(&bits,&f,8);assert(bits==c->bits);
    }
    int32_t tokens[1024];for(unsigned i=0;i<1024;++i)tokens[i]=(int32_t)((i*7919)%248320);
    for(size_t i=0;i<sizeof(seed_cases)/sizeof(*seed_cases);++i) { uint64_t seed;const struct seed_case *c=seed_cases+i;ok(lie_sampling_seed(tokens,c->count,c->salt,&seed,&error));assert(seed==c->seed); }
    for(size_t i=0;i<sizeof(sample_cases)/sizeof(*sample_cases);++i) {
        const struct sample_case *c=sample_cases+i;lie_sampler *s=create(c->vocab,(lie_sampling){c->seed,c->temperature,c->top_p,c->top_k});
        float *f=malloc((size_t)c->vocab*4),*saved=malloc((size_t)c->vocab*4);uint16_t *b=malloc((size_t)c->vocab*2);assert(f && saved && b);
        for(unsigned j=0;j<c->vocab;++j) { float v=value(j,c->pattern);uint32_t bits;memcpy(&bits,&v,4);b[j]=(uint16_t)(bits>>16);if(c->bf16)bits&=UINT32_C(0xffff0000);memcpy(f+j,&bits,4); }
        memcpy(saved,f,(size_t)c->vocab*4);unsigned before=allocations;
        for(unsigned repeat=0;repeat<3;++repeat) {
            int32_t token=-1;uint64_t p=repeat==1?c->position^13:c->position;
            if(c->bf16)ok(lie_sampler_bf16(s,b,c->vocab,p,&token,&error));else ok(lie_sampler_f32(s,f,c->vocab,p,&token,&error));
            if(repeat!=1 && token!=c->token)fprintf(stderr,"Golden mismatch case=%zu token=%d expected=%d\n",i,token,c->token);
            if(repeat!=1)assert(token==c->token);
            int32_t second;ok(lie_sampler_f32(s,f,c->vocab,p,&second,&error));assert(second==token);
        }
        assert(allocations==before && !memcmp(saved,f,(size_t)c->vocab*4));lie_sampler_destroy(&s);assert(!s);free(f);free(saved);free(b);
    }
    printf("Keyed sampler: %zu TensorFold choice vectors, %zu exact uniform bits, %zu prompt seeds PASS (CPU LOGITS ONLY)\n",sizeof(sample_cases)/sizeof(*sample_cases),sizeof(uniform_cases)/sizeof(*uniform_cases),sizeof(seed_cases)/sizeof(*seed_cases));
}
static void validation(void) {
    lie_sampling o={0,1,.95,20};size_t bytes=0;lie_sampler *s=NULL;int32_t token=42;float f[3]={1,3,2};
    assert(lie_sampler_plan(0,&o,&bytes,&error)==LIE_INVALID && !bytes);
    assert(lie_sampler_plan(UINT32_MAX,&o,&bytes,&error)==LIE_INVALID);
    ok(lie_sampler_plan(3,&o,&bytes,&error));assert(lie_sampler_create(3,&o,bytes-1,&s,&error)==LIE_RESOURCE_LIMIT && !s);
    fail_allocation=1;assert(lie_sampler_create(3,&o,bytes,&s,&error)==LIE_RESOURCE_LIMIT && !s && !fail_allocation);
    lie_sampling bad=o;bad.temperature=NAN;assert(lie_sampler_create(3,&bad,SIZE_MAX,&s,&error)==LIE_INVALID && !s);
    bad=o;bad.top_p=1.1;assert(lie_sampler_create(3,&bad,SIZE_MAX,&s,&error)==LIE_INVALID && !s);
    s=create(3,o);assert(lie_sampler_f32(s,f,2,0,&token,&error)==LIE_INVALID && token==42);
    assert(lie_sampler_f32(s,f,3,0,(int32_t*)f,&error)==LIE_INVALID);
    f[1]=NAN;assert(lie_sampler_f32(s,f,3,0,&token,&error)==LIE_BACKEND_FAILED && token==42);
    f[1]=INFINITY;assert(lie_sampler_f32(s,f,3,0,&token,&error)==LIE_BACKEND_FAILED && token==42);
    f[0]=f[1]=f[2]=-INFINITY;assert(lie_sampler_f32(s,f,3,0,&token,&error)==LIE_BACKEND_FAILED && token==42);
    f[1]=1;ok(lie_sampler_f32(s,f,3,0,&token,&error));assert(token==1);
    assert(!fesetround(FE_DOWNWARD));assert(lie_sampler_f32(s,f,3,0,&token,&error)==LIE_UNSUPPORTED && token==1);assert(!fesetround(FE_TONEAREST));
    ok(lie_sampler_f32(s,f,3,0,&token,&error));assert(token==1);lie_sampler_destroy(&s);lie_sampler_destroy(&s);
    o.temperature=-1;s=create(3,o);f[0]=-0.f;f[1]=0;f[2]=-1;ok(lie_sampler_f32(s,f,3,999,&token,&error));assert(!token);lie_sampler_destroy(&s);
    uint64_t seed=42;int32_t invalid[]={1,-1};assert(lie_sampling_seed(invalid,2,0,&seed,&error)==LIE_INVALID && seed==42);
    assert(lie_sampling_seed(NULL,1,0,&seed,&error)==LIE_INVALID && seed==42);
    ok(lie_sampling_seed(NULL,0,0,&seed,&error));assert(seed==seed_cases[0].seed);
    puts("Sampling refusal, immutable input, retained output, stateless replay and allocation boundaries: PASS");
}
int main(void) { validation();golden();return 0; }
