/* SPDX-License-Identifier: MIT */
/* CPU replay of one saved synthetic fixture, never original model weights. */
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

typedef struct { uint16_t d; int8_t q[32]; } Weight;
typedef struct { uint16_t ds[2]; int8_t q[32]; } Input;
_Static_assert(sizeof(Weight)==34 && sizeof(Input)==36, "Original Q8 formats");
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && FLT_MAX_EXP==128,
    "IEEE binary32 fixture");
static uint32_t bits(float x) { uint32_t result; memcpy(&result,&x,4); return result; }
static float rounded_add(float a,float b) { volatile float value=a+b; return value; }
static float rounded_mul(float a,float b) { volatile float value=a*b; return value; }
static float half(uint16_t h) {
    const unsigned exponent=(h>>10)&31, fraction=h&1023;
    assert(exponent!=31);
    float value=exponent?ldexpf((float)(1024+fraction),(int)exponent-25):ldexpf((float)fraction,-24);
    return h&0x8000?-value:value;
}
static void take(gzFile file,void *buffer,size_t bytes) {
    assert(bytes<=INT32_MAX && gzread(file,buffer,(unsigned)bytes)==(int)bytes);
}
static uint32_t rank(float x) { uint32_t b=bits(x); return b>>31?~b:b^UINT32_C(0x80000000); }

int main(int argc,char **argv) {
    assert(argc==2);
    gzFile file=gzopen(argv[1],"rb"); assert(file);
    char magic[8]; take(file,magic,8); assert(!memcmp(magic,"LIEQ8R01",8));
    uint64_t h[8]; take(file,h,sizeof h);
    const size_t m=16384, guard=16, count=m+2*guard;
    assert(h[0]==0 && h[1]==m && h[2]==0 && h[3]==0 && h[4]==m*80+2*guard &&
        h[5]==80+2*guard && h[6]==count && h[7]==0);
    Weight *weights=malloc(h[4]*sizeof(*weights)); Input *input=malloc(h[5]*sizeof(*input));
    float *native=malloc(count*sizeof(float)),*candidate=malloc(count*sizeof(float));
    assert(weights && input && native && candidate);
    take(file,weights,h[4]*sizeof(*weights)); take(file,input,h[5]*sizeof(*input));
    take(file,native,count*4); take(file,candidate,count*4);
    assert(gzgetc(file)==-1 && gzclose(file)==Z_OK);
    unsigned native_matches=0,emitted_matches=0,different=0,mod32[32]={0};
    uint32_t max_ulp=0; unsigned example_count=0;
    puts("{\"synthetic_fixture_CPU_replay\":true,\"GPU_used\":false,\"model_forward\":false,\"examples\":[");
    for(size_t row=0;row<m;++row) {
        float partial[32]={0};
        for(unsigned lane=0;lane<32;++lane) {
            float sum=0;
            for(unsigned step=0;step<10;++step) {
                const unsigned block=lane/4+step*8, first=(lane%4)*8;
                const Weight *w=weights+guard+row*80+block;
                const Input *x=input+guard+block;
                int dot=0;
                for(unsigned i=0;i<8;++i)dot+=(int)w->q[first+i]*(int)x->q[first+i];
                const float product=rounded_mul(half(w->d),(float)dot);
                sum=fmaf(product,half(x->ds[0]),sum);
            }
            partial[lane]=sum;
        }
        for(unsigned offset=16;offset>=4;offset/=2) {
            float before[32]; memcpy(before,partial,sizeof before);
            for(unsigned lane=0;lane<32;++lane)
                partial[lane]=rounded_add(before[lane],before[lane^offset]);
        }
        const float low=rounded_add(partial[0],partial[2]);
        const float high=rounded_add(partial[1],partial[3]);
        const float ordered=rounded_add(low,high);
        /* Exact dependency graph emitted at candidate ISA offsets0x1D58/64/74. */
        const float emitted=rounded_add(rounded_add(low,partial[3]),partial[1]);
        native_matches+=bits(ordered)==bits(native[guard+row]);
        emitted_matches+=bits(emitted)==bits(candidate[guard+row]);
        assert(isfinite(native[guard+row]) && isfinite(candidate[guard+row]));
        if(bits(native[guard+row])!=bits(candidate[guard+row])) {
            ++different; ++mod32[row%32];
            const uint32_t a=rank(native[guard+row]),b=rank(candidate[guard+row]);
            const uint32_t ulp=a>b?a-b:b-a;
            if(ulp>max_ulp)max_ulp=ulp;
            if(example_count<6) {
                printf("%s{\"row\":%zu,\"parent_bits\":%u,\"candidate_bits\":%u,\"ordered_bits\":%u,\"emitted_bits\":%u,\"ULP\":%u}",
                    example_count?",\n":"",row,bits(native[guard+row]),bits(candidate[guard+row]),bits(ordered),bits(emitted),ulp);
                ++example_count;
            }
        }
    }
    for(size_t i=0;i<count;++i)if(i<guard || i>=guard+m)
        assert(bits(native[i])==bits(-83.125f) && bits(candidate[i])==bits(-83.125f));
    printf("],\"rows\":%zu,\"ordered_replay_matches_parent\":%u,\"emitted_replay_matches_candidate\":%u,"
        "\"parent_candidate_different\":%u,\"max_ULP\":%u,\"mismatches_by_row_mod32\":[",m,native_matches,emitted_matches,different,max_ulp);
    for(unsigned i=0;i<32;++i)printf("%s%u",i?",":"",mod32[i]);
    const int passed=native_matches==m && emitted_matches==m && different>0;
    printf("],\"guards_unchanged\":true,\"compiler_reassociation_explains_all_rows\":%s}\n",passed?"true":"false");
    free(weights); free(input); free(native); free(candidate);
    return passed?0:1;
}
