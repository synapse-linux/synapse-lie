/* SPDX-License-Identifier: MIT */
/* Tiny synthetic HOST ABI fixture; original-model dimensions are refused. */
#include "projection_fp64_oracle.h"
#include "qual_gpu_module.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
const unsigned char lie_qual_ssm_fp64_code[]={0};
static unsigned mode,live,calls;static void *stream,*module;static int function;
uint32_t hipMalloc(void **p,size_t n) {assert(n<=1024);if(mode==1)return 1;*p=malloc(n);if(*p)++live;return !*p;}
uint32_t hipFree(void *p) {assert(p&&live);free(p);--live;return 0;}
uint32_t hipStreamCreateWithFlags(void **p,unsigned f) {assert(f==1);*p=stream=malloc(1);++live;return 0;}
uint32_t hipStreamDestroy(void *p) {assert(p==stream&&live==1);free(p);stream=NULL;--live;return 0;}
uint32_t hipStreamSynchronize(void *s) {assert(s==stream);return 0;}
uint32_t hipModuleLoadData(void **p,const void *c) {assert(c==lie_qual_ssm_fp64_code);*p=module=malloc(1);++live;return mode==2;}
uint32_t hipModuleUnload(void *p) {assert(p==module&&live>=2);free(p);module=NULL;--live;return 0;}
uint32_t hipMemcpyHtoDAsync(void *d,const void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==3)return 1;memcpy(d,s,n);return 0;}
uint32_t hipMemcpyDtoHAsync(void *d,void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==4)return 1;memcpy(d,s,n);return 0;}
uint32_t hipModuleGetFunction(void **p,void *m,const char *n) {
    assert(m==module&&!strcmp(n,"lie_qual_ssm_dot_fp64"));++calls;
    if(mode==5)return 1;
    *p=&function;return 0;
}
uint32_t hipModuleLaunchKernel(void *fn,unsigned gx,unsigned gy,unsigned gz,unsigned bx,
    unsigned by,unsigned bz,unsigned bytes,void *q,void **a,void **extra) {
    assert(fn==&function&&gx==1&&gy==1&&gz==1&&bx==256&&by==1&&bz==1&&!bytes&&q==stream&&!extra);++calls;
    if(mode==6)return 1;
    const double *w=*(const double **)a[0],*x=*(const double **)a[1];double *out=*(double **)a[2];
    assert(*(unsigned *)a[3]==3&&*(unsigned *)a[4]==5);
    for(unsigned t=0;t<4;++t)for(unsigned m=0;m<3;++m) {
        out[t*3+m]=0;for(unsigned k=0;k<5;++k)out[t*3+m]+=w[m*5+k]*x[t*5+k];
    }
    if(mode==7)out[3]+=1;
    if(mode==8)out[3]=NAN;
    return 0;
}
#ifndef LIE_QUAL_PROJECTION_STUBS_ONLY
int main(void) {
    assert(lie_qual_projection_fp64_fixture()&&live==0&&calls>0);
    for(mode=1;mode<=8;++mode) {calls=0;assert(!lie_qual_projection_fp64_fixture()&&live==0);}
    double w[15]={0},x[20]={0},y[12];calls=0;
    assert(!lie_qual_projection_fp64(NULL,x,3,5,y));
    assert(!lie_qual_projection_fp64(w,x,2560,6144,y));
    w[1]=NAN;assert(!lie_qual_projection_fp64(w,x,3,5,y));w[1]=0;
    x[2]=INFINITY;assert(!lie_qual_projection_fp64(w,x,3,5,y));
    assert(calls==0&&live==0);
    puts("HOST synthetic projection owner:13 cases PASS; NOT INFERENCE");return 0;
}
#endif
