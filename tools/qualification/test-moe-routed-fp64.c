/* SPDX-License-Identifier: MIT */
/* Tiny synthetic HOST ABI fixture; original-model dimensions are refused. */
#include "moe_routed_fp64.h"
#include "qual_gpu_module.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
const unsigned char lie_qual_mr_fp64_code[]={0};
static unsigned mode,live,calls;static void *stream,*module;static int function;static bool varied;
uint32_t hipMalloc(void **p,size_t n) {assert(n<=100000);if(mode==1)return 1;*p=malloc(n);if(*p)++live;return !*p;}
uint32_t hipFree(void *p) {assert(p&&live);free(p);--live;return 0;}
uint32_t hipStreamCreateWithFlags(void **p,unsigned f) {assert(f==1);*p=stream=malloc(1);++live;return 0;}
uint32_t hipStreamDestroy(void *p) {assert(p==stream&&live==1);free(p);stream=NULL;--live;return 0;}
uint32_t hipStreamSynchronize(void *s) {assert(s==stream);return 0;}
uint32_t hipModuleLoadData(void **p,const void *c) {assert(c==lie_qual_mr_fp64_code);*p=module=malloc(1);++live;return mode==2;}
uint32_t hipModuleUnload(void *p) {assert(p==module&&live>=2);free(p);module=NULL;--live;return 0;}
uint32_t hipMemcpyHtoDAsync(void *d,const void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==3)return 1;memcpy(d,s,n);return 0;}
uint32_t hipMemcpyDtoHAsync(void *d,void *s,size_t n,void *q) {assert(q==stream);++calls;if(mode==4)return 1;memcpy(d,s,n);return 0;}
uint32_t hipModuleGetFunction(void **p,void *m,const char *n) {
    assert(m==module);++calls;if(mode==5)return 1;
    const char *names[]={"lie_qual_mr_top_fp64","lie_qual_mr_pair_fp64","lie_qual_mr_down_fp64","lie_qual_mr_final_fp64"};
    function=0;for(unsigned i=0;i<4;++i)if(!strcmp(n,names[i]))function=(int)i+1;
    assert(function);
    *p=&function;return 0;
}
uint32_t hipModuleLaunchKernel(void *fn,unsigned gx,unsigned gy,unsigned gz,unsigned bx,
    unsigned by,unsigned bz,unsigned bytes,void *q,void **a,void **extra) {
    assert(fn==&function&&gx>=1&&gx<=4&&gy==1&&gz==1&&bx==256&&by==1&&bz==1&&!bytes&&q==stream&&!extra);++calls;
    if(mode==6)return 1;
    unsigned outarg=function==1?1:function==3?3:4;
    double *out=*(double **)a[outarg];
    if(function==1){
        assert(*(unsigned *)a[2]==2&&*(unsigned *)a[3]==2);
        varied=(*(float **)a[0])[1]==2;
        for(unsigned i=0;i<4880;++i)out[i]=1e-4;
        for(unsigned i=0;i<4;++i){out[i]=i&1;out[4+i]=varied?.5:(i&1)?1/(1+exp(1)):1/(1+exp(-1));}
        if(mode==7){out[0]+=1;}if(mode==8){out[0]=NAN;}
    }else if(function==2){
        for(unsigned i=0;i<128;++i){out[12+i]=out[140+i]=varied?-192:64;out[268+i]=out[524+i]=varied?36864/(1+exp(192)):4096/(1+exp(-64));out[652+i]=8192;}
        for(unsigned i=0;i<4;++i)out[780+i]=0x1p-13;
    }else if(function==3){for(unsigned i=0;i<1024;++i)out[784+i]=out[2832+i]=varied?-32:32;}
    else{for(unsigned i=0;i<512;++i)out[3856+i]=varied?-31.75:32.25;}

    return 0;
}
#ifndef LIE_QUAL_MR_STUBS_ONLY
int main(void) {
    assert(lie_qual_mr_fp64_fixture()&&live==0&&calls>0);
    for(mode=1;mode<=8;++mode){calls=0;assert(!lie_qual_mr_fp64_fixture()&&live==0);}
    uint16_t v[512]={0};const void *in[]={v,v,v,v,v,v,v,v,v,v,v,v};double out[4880];calls=0;
    assert(!lie_qual_mr_fp64(NULL,2,2,256,32,out));
    assert(!lie_qual_mr_fp64(in,4,10,2560,640,out));
    v[0]=0x7c00;assert(!lie_qual_mr_fp64(in,2,2,256,32,out));v[0]=0;
    assert(!lie_qual_mr_fp64(in,2,2,255,32,out));
    assert(calls==0&&live==0);
    puts("HOST synthetic MoE input owner:13 cases PASS; NOT INFERENCE");return 0;
}
#endif
