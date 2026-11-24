/* SPDX-License-Identifier: MIT */
/* Tiny synthetic HOST ABI fixture; original-model dimensions are refused. */
#include "moe_input_fp64.h"
#include "qual_gpu_module.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
const unsigned char lie_qual_moe_fp64_code[]={0};
static unsigned mode,live,calls;static void *stream,*module;static int function;
uint32_t hipMalloc(void **p,size_t n) {assert(n<=8192);if(mode==1)return 1;*p=malloc(n);if(*p)++live;return !*p;}
uint32_t hipFree(void *p) {assert(p&&live);free(p);--live;return 0;}
uint32_t hipStreamCreateWithFlags(void **p,unsigned f) {assert(f==1);*p=stream=malloc(1);++live;return 0;}
uint32_t hipStreamDestroy(void *p) {assert(p==stream&&live==1);free(p);stream=NULL;--live;return 0;}
uint32_t hipStreamSynchronize(void *s) {assert(s==stream);return 0;}
uint32_t hipModuleLoadData(void **p,const void *c) {assert(c==lie_qual_moe_fp64_code);*p=module=malloc(1);++live;return mode==2;}
uint32_t hipModuleUnload(void *p) {assert(p==module&&live>=2);free(p);module=NULL;--live;return 0;}
uint32_t hipMemcpyHtoDAsync(void *d,const void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==3)return 1;memcpy(d,s,n);return 0;}
uint32_t hipMemcpyDtoHAsync(void *d,void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==4)return 1;memcpy(d,s,n);return 0;}
uint32_t hipModuleGetFunction(void **p,void *m,const char *n) {
    assert(m==module);++calls;if(mode==5)return 1;
    if(!strcmp(n,"lie_qual_moe_up_fp64"))function=1;
    else {assert(!strcmp(n,"lie_qual_moe_down_fp64"));function=2;}
    *p=&function;return 0;
}
uint32_t hipModuleLaunchKernel(void *fn,unsigned gx,unsigned gy,unsigned gz,unsigned bx,
    unsigned by,unsigned bz,unsigned bytes,void *q,void **a,void **extra) {
    assert(fn==&function&&gx==1&&gy==1&&gz==1&&bx==256&&by==1&&bz==1&&!bytes&&q==stream&&!extra);++calls;
    if(mode==6)return 1;
    if(function==1){
        assert(*(unsigned *)a[8]==2&&*(unsigned *)a[9]==32&&*(unsigned *)a[10]==32&&*(unsigned *)a[11]==3);
        double *out=*(double **)a[7];
        for(unsigned i=0;i<716;++i)out[i]=1e-4;
        for(unsigned i=0;i<6;++i)out[i]=16;
        for(unsigned i=0;i<64;++i){out[12+i]=out[76+i]=8;out[140+i]=out[268+i]=out[332+i]=64/(1+exp(-8));}
        if(mode==7)out[3]+=1;
        if(mode==8)out[3]=NAN;
    }else{
        assert(*(unsigned *)a[3]==2&&*(unsigned *)a[4]==32&&*(unsigned *)a[5]==32&&*(unsigned *)a[6]==3);
        double *out=*(double **)a[2];assert(out[12]==8&&out[140]==64/(1+exp(-8)));
        for(unsigned i=0;i<64;++i){out[396+i]=16;out[460+i]=1e-4;out[524+i]=out[588+i]=out[652+i]=1023.5;}
    }
    return 0;
}
#ifndef LIE_QUAL_MOE_STUBS_ONLY
int main(void) {
    assert(lie_qual_moe_fp64_fixture()&&live==0&&calls>0);
    for(mode=1;mode<=8;++mode){calls=0;assert(!lie_qual_moe_fp64_fixture()&&live==0);}
    uint16_t v[512]={0};const void *in[]={v,v,v,v,v,v,v};double out[716];calls=0;
    assert(!lie_qual_moe_fp64(NULL,2,32,32,3,out));
    assert(!lie_qual_moe_fp64(in,16,2560,640,513,out));
    v[1]=0x7fc0;assert(!lie_qual_moe_fp64(in,2,32,32,3,out));v[1]=0;
    assert(!lie_qual_moe_fp64(in,2,31,32,3,out));
    assert(calls==0&&live==0);
    puts("HOST synthetic MoE input owner:13 cases PASS; NOT INFERENCE");return 0;
}
#endif
