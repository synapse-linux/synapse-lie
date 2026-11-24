/* SPDX-License-Identifier: MIT */
/* HOST-only synthetic module ABI fixture. Strictly 3x5 and four synthetic
 * rows; this build cannot execute original-weight model arithmetic. */
#include "ssm_fp64_oracle.h"
#include "lie/hip_qwen_activations.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
const unsigned char lie_qual_ssm_fp64_code[]={0};
static unsigned mode,live,calls;
static void *stream,*module;
static int dot_id,conv_id;
uint32_t hipMalloc(void **p,size_t n) { assert(n<=256);*p=malloc(n);if(*p)++live;return !*p; }
uint32_t hipFree(void *p) { assert(p && live);free(p);--live;return 0; }
uint32_t hipStreamCreateWithFlags(void **p,unsigned flags) { assert(flags==1);*p=stream=malloc(1);++live;return 0; }
uint32_t hipStreamDestroy(void *p) { assert(p==stream && live==1);free(p);stream=NULL;--live;return 0; }
uint32_t hipStreamSynchronize(void *p) { assert(p==stream);return 0; }
uint32_t hipMemcpyHtoDAsync(void *d,const void *s,size_t n,void *q) { assert(q==stream);++calls;if(mode==10)return 1;memcpy(d,s,n);return 0; }
uint32_t hipMemcpyDtoHAsync(void *d,void *s,size_t n,void *q) { assert(q==stream);++calls;if(mode==6)return 1;memcpy(d,s,n);return 0; }
uint32_t hipModuleLoadData(void **p,const void *code) { assert(code==lie_qual_ssm_fp64_code);*p=module=malloc(1);++live;return mode==8; }
uint32_t hipModuleUnload(void *p) { assert(p==module && live>=2);free(p);module=NULL;--live;return 0; }
uint32_t hipModuleGetFunction(void **p,void *mod,const char *name) {
 assert(mod==module);bool dot=strcmp(name,"lie_qual_ssm_dot_fp64")==0;
 assert(dot || strcmp(name,"lie_qual_ssm_conv_fp64")==0);
 *p=dot?&dot_id:&conv_id;return mode==(dot?9u:11u);
}
uint32_t hipModuleLaunchKernel(void *f,unsigned gx,unsigned gy,unsigned gz,
 unsigned bx,unsigned by,unsigned bz,unsigned shared,void *q,void **args,void **extra) {
 assert(gx==1 && gy==1 && gz==1 && bx==256 && by==1 && bz==1 && !shared && q==stream && !extra);
 assert(f==&dot_id || f==&conv_id);++calls;
 const double *a=*(const double **)args[0],*b=*(const double **)args[1];
 double *out=*(double **)args[2];unsigned m=*(unsigned *)args[3],last=*(unsigned *)args[4];
 assert(m==3);
 if(f==&dot_id) {
  assert(last==5);if(mode==4)return 1;
  for(unsigned t=0;t<4;++t)for(unsigned r=0;r<m;++r){
   double value=0;for(unsigned k=0;k<last;++k)value+=a[r*last+k]*b[t*last+k];out[t*m+r]=value;
  }
  if(mode==1)out[4]+=1;
 }else{
  assert(last==3);if(mode==5)return 1;
  for(unsigned c=0;c<last;++c){double value=0;for(unsigned j=0;j<4;++j)value+=a[j*m+c]*b[j*last+c];out[c]=value;}
  if(mode==2)out[1]+=1;
 }
 return 0;
}
bool lie_hip_qwen_silu_scale(float *x,float scale,size_t n,void *q) {
 assert(q==stream && n==3 && scale==1);++calls;if(mode==7)return false;
 for(unsigned i=0;i<n;++i)x[i]=x[i]/(1+expf(-x[i]));if(mode==3)x[1]+=1;return true;
}
int main(void) {
 assert(lie_qual_ssm_fp64_fixture() && live==0 && calls>0);
 for(mode=1;mode<=11;++mode){calls=0;assert(!lie_qual_ssm_fp64_fixture());assert(live==0);}
 mode=0;calls=0;
 double w[15]={0},x[20]={0},c[12]={0},raw[12],pre[3];float act[3];
 assert(!lie_qual_ssm_fp64(NULL,x,c,3,5,3,raw,pre,act));
 assert(!lie_qual_ssm_fp64(w,x,c,16385,5,3,raw,pre,act));
 assert(!lie_qual_ssm_fp64(w,x,c,3,5,4,raw,pre,act));
 w[0]=NAN;assert(!lie_qual_ssm_fp64(w,x,c,3,5,3,raw,pre,act));
 w[0]=0;x[0]=INFINITY;assert(!lie_qual_ssm_fp64(w,x,c,3,5,3,raw,pre,act));
 assert(calls==0 && live==0);
 puts("HOST synthetic GPU module/layout/lifetime:17 cases PASS; NOT INFERENCE");return 0;
}
