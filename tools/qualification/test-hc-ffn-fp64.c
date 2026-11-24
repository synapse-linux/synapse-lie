/* SPDX-License-Identifier: MIT */
/* Tiny synthetic HOST ABI fixture; original-model dimensions are refused. */
#include "hc_ffn_fp64.h"
#include "qual_gpu_module.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
const unsigned char lie_qual_ffn_fp64_code[]={0};
static unsigned mode,live,calls;static void *stream,*module;static int function;
uint32_t hipMalloc(void **p,size_t n) {assert(n<=4096);if(mode==1)return 1;*p=malloc(n);if(*p)++live;return !*p;}
uint32_t hipFree(void *p) {assert(p&&live);free(p);--live;return 0;}
uint32_t hipStreamCreateWithFlags(void **p,unsigned f) {assert(f==1);*p=stream=malloc(1);++live;return 0;}
uint32_t hipStreamDestroy(void *p) {assert(p==stream&&live==1);free(p);stream=NULL;--live;return 0;}
uint32_t hipStreamSynchronize(void *s) {assert(s==stream);return 0;}
uint32_t hipModuleLoadData(void **p,const void *c) {assert(c==lie_qual_ffn_fp64_code);*p=module=malloc(1);++live;return mode==2;}
uint32_t hipModuleUnload(void *p) {assert(p==module&&live>=2);free(p);module=NULL;--live;return 0;}
uint32_t hipMemcpyHtoDAsync(void *d,const void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==3)return 1;memcpy(d,s,n);return 0;}
uint32_t hipMemcpyDtoHAsync(void *d,void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==4)return 1;memcpy(d,s,n);return 0;}
uint32_t hipModuleGetFunction(void **p,void *m,const char *n) {
    assert(m==module&&!strcmp(n,"lie_qual_ffn_fp64"));++calls;
    if(mode==5)return 1;
    *p=&function;return 0;
}
uint32_t hipModuleLaunchKernel(void *fn,unsigned gx,unsigned gy,unsigned gz,unsigned bx,
    unsigned by,unsigned bz,unsigned bytes,void *q,void **a,void **extra) {
    assert(fn==&function&&gx==1&&gy==1&&gz==1&&bx==256&&by==1&&bz==1&&!bytes&&q==stream&&!extra);++calls;
    if(mode==6)return 1;
    assert(*(unsigned *)a[10]==2&&*(unsigned *)a[11]==32&&*(unsigned *)a[12]==3);
    const float *nd=*(const float **)a[2];const signed char *packed=*(const signed char **)a[8];
    double *out=*(double **)a[9];
    for(unsigned i=0;i<456;++i)out[i]=1e-5;
    for(unsigned i=0;i<6;++i){out[i]=64;out[12+i]=.25*nd[i]/(1+exp(-.25*nd[i]));}
    for(unsigned i=0;i<64;++i){
        float scale;memcpy(&scale,packed+512+(i/32)*4,4);
        out[24+i]=2.5/(1+exp(-1.5));out[200+i]=127*(double)scale;out[328+i]=0;
    }
    for(unsigned i=0;i<24;++i)out[152+i]=i%3?0:80;
    if(mode==7)out[3]+=1;
    if(mode==8)out[3]=NAN;
    return 0;
}
#ifndef LIE_QUAL_FFN_STUBS_ONLY
int main(void) {
    assert(lie_qual_ffn_fp64_fixture()&&live==0&&calls>0);
    for(mode=1;mode<=8;++mode){calls=0;assert(!lie_qual_ffn_fp64_fixture()&&live==0);}
    uint16_t v[512]={0};const void *in[]={v,v,v,v,v,v,v,v,v};double out[456];calls=0;
    assert(!lie_qual_ffn_fp64(NULL,2,32,3,out));
    assert(!lie_qual_ffn_fp64(in,16,2560,320,out));
    v[1]=0x7e00;assert(!lie_qual_ffn_fp64(in,2,32,3,out));v[1]=0;
    assert(!lie_qual_ffn_fp64(in,2,31,3,out));
    assert(calls==0&&live==0);
    puts("HOST synthetic HC FFN owner:13 cases PASS; NOT INFERENCE");return 0;
}
#endif
