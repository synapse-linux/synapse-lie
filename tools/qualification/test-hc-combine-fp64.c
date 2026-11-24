/* SPDX-License-Identifier: MIT */
/* Tiny synthetic HOST ABI fixture; original-model dimensions are refused. */
#include "hc_combine_fp64.h"
#include "qual_gpu_module.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
const unsigned char lie_qual_hc_fp64_code[]={0};
static unsigned mode,live,calls;static void *stream,*module;static int function;
uint32_t hipMalloc(void **p,size_t n) {assert(n<=1024);if(mode==1)return 1;*p=malloc(n);if(*p)++live;return !*p;}
uint32_t hipFree(void *p) {assert(p&&live);free(p);--live;return 0;}
uint32_t hipStreamCreateWithFlags(void **p,unsigned f) {assert(f==1);*p=stream=malloc(1);++live;return 0;}
uint32_t hipStreamDestroy(void *p) {assert(p==stream&&live==1);free(p);stream=NULL;--live;return 0;}
uint32_t hipStreamSynchronize(void *s) {assert(s==stream);return 0;}
uint32_t hipModuleLoadData(void **p,const void *c) {assert(c==lie_qual_hc_fp64_code);*p=module=malloc(1);++live;return mode==2;}
uint32_t hipModuleUnload(void *p) {assert(p==module&&live>=2);free(p);module=NULL;--live;return 0;}
uint32_t hipMemcpyHtoDAsync(void *d,const void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==3)return 1;memcpy(d,s,n);return 0;}
uint32_t hipMemcpyDtoHAsync(void *d,void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==4)return 1;memcpy(d,s,n);return 0;}
uint32_t hipModuleGetFunction(void **p,void *m,const char *n) {
    assert(m==module&&!strcmp(n,"lie_qual_hc_combine_fp64"));++calls;
    if(mode==5)return 1;
    *p=&function;return 0;
}
uint32_t hipModuleLaunchKernel(void *fn,unsigned gx,unsigned gy,unsigned gz,unsigned bx,
    unsigned by,unsigned bz,unsigned bytes,void *q,void **a,void **extra) {
    assert(fn==&function&&gx==1&&gy==1&&gz==1&&bx==256&&by==1&&bz==1&&!bytes&&q==stream&&!extra);++calls;
    if(mode==6)return 1;
    const float *before=*(const float **)a[0],*block=*(const float **)a[1],*inject=*(const float **)a[2],*gamma=*(const float **)a[3],*after=*(const float **)a[4];
    double *r=*(double **)a[5],*n=*(double **)a[6],*bound=*(double **)a[7];
    assert(*(unsigned *)a[8]==2&&*(unsigned *)a[9]==3&&*(unsigned *)a[10]==2&&*(unsigned *)a[11]==3);
    double eps=*(double *)a[12];
    for(unsigned id=0;id<4;++id){
        double logit=(double)inject[id*3]+(double)inject[id*3+1]+(double)inject[id*3+2];
        double weight=2/(1+exp(-logit/2)),squares=0;
        for(unsigned j=0;j<3;++j){double v=after[id*3+j];squares+=v*v;}
        double scale=1/sqrt(squares/3+eps);
        for(unsigned j=0;j<3;++j){unsigned i=id*3+j;
            r[i]=before[i]+block[(id/2)*3+j]*weight;n[i]=after[i]*scale*gamma[(id%2)*3+j];bound[i]=1e-5;
        }
    }
    if(mode==7)n[3]+=1;
    if(mode==8)r[3]=NAN;
    return 0;
}
#ifndef LIE_QUAL_HC_STUBS_ONLY
int main(void) {
    assert(lie_qual_hc_fp64_fixture()&&live==0&&calls>0);
    for(mode=1;mode<=8;++mode){calls=0;assert(!lie_qual_hc_fp64_fixture()&&live==0);}
    float v[12]={0};double r[12],n[12],b[12];calls=0;
    assert(!lie_qual_hc_fp64(NULL,v,v,v,v,2,3,2,3,1e-6,r,n,b));
    assert(!lie_qual_hc_fp64(v,v,v,v,v,4,2560,4,3,1e-6,r,n,b));
    v[1]=NAN;assert(!lie_qual_hc_fp64(v,v,v,v,v,2,3,2,3,1e-6,r,n,b));v[1]=0;
    assert(!lie_qual_hc_fp64(v,v,v,v,v,2,3,2,3,0,r,n,b));
    assert(calls==0&&live==0);
    puts("HOST synthetic HC owner:13 cases PASS; NOT INFERENCE");return 0;
}
#endif
