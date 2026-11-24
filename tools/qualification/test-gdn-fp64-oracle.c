/* SPDX-License-Identifier: MIT */
/* HOST ABI/retirement fixture, strictly tiny synthetic geometry. */
#include "gdn_fp64_oracle.h"
#include "qual_gpu_module.h"
#include "lie/hip_qwen_activations.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
const unsigned char lie_qual_gdn_fp64_code[]={0};
static unsigned mode,live,calls;static void *stream,*module;static int ids[3];
uint32_t hipMalloc(void **p,size_t n){assert(n<=1024);*p=malloc(n);if(*p)++live;return !*p;}
uint32_t hipFree(void *p){assert(p&&live);free(p);--live;return 0;}
uint32_t hipStreamCreateWithFlags(void **p,unsigned f){assert(f==1);*p=stream=malloc(1);++live;return 0;}
uint32_t hipStreamDestroy(void *p){assert(p==stream&&live==1);free(p);stream=NULL;--live;return 0;}
uint32_t hipStreamSynchronize(void *s){assert(s==stream);return 0;}
uint32_t hipModuleLoadData(void **p,const void *c){assert(c==lie_qual_gdn_fp64_code);*p=module=malloc(1);++live;return mode==12;}
uint32_t hipModuleUnload(void *p){assert(p==module&&live>=2);free(p);module=NULL;--live;return 0;}
uint32_t hipMemcpyHtoDAsync(void *d,const void *s,size_t n,void *q){assert(q==stream);++calls;if(mode==10)return 1;memcpy(d,s,n);return 0;}
uint32_t hipMemcpyDtoHAsync(void *d,void *s,size_t n,void *q){assert(q==stream);++calls;if(mode==11)return 1;memcpy(d,s,n);return 0;}
uint32_t hipModuleGetFunction(void **p,void *m,const char *n){
 assert(m==module);++calls;if(mode==13)return 1;
 const char *names[]={"lie_qual_gdn_prep_stats_fp64","lie_qual_gdn_recurrence_fp64","lie_qual_gdn_norm_fp64"};
 for(unsigned i=0;i<3;++i)if(strcmp(n,names[i])==0){*p=ids+i;return 0;}assert(false);return 1;
}
uint32_t hipModuleLaunchKernel(void *fn,unsigned gx,unsigned gy,unsigned gz,unsigned bx,
 unsigned by,unsigned bz,unsigned bytes,void *q,void **a,void **extra){
 assert(gx==1&&gy==1&&gz==1&&bx==256&&by==1&&bz==1&&!bytes&&q==stream&&!extra);++calls;
 if(fn==ids){
  if(mode==6)return 1;
  const float *conv=*(const float **)a[0];double *out=*(double **)a[1];
  assert(*(unsigned *)a[2]==3&&*(unsigned *)a[3]==2&&*(unsigned *)a[4]==6&&*(unsigned *)a[5]==2);
  for(unsigned t=0;t<3;++t)for(unsigned h=0;h<2;++h){
   double x=conv[t*20+h*2],y=conv[t*20+h*2+1],k=conv[t*20+(h+2)*2],l=conv[t*20+(h+2)*2+1];
   out[(t*2+h)*4]=x*x+y*y;out[(t*2+h)*4+1]=k*k+l*l;
   out[(t*2+h)*4+2]=x*k+y*l;out[(t*2+h)*4+3]=fabs(x*k)+fabs(y*l);
  }if(mode==1)out[2]+=1;
 }else if(fn==ids+1){
  if(mode==7)return 1;
  const float *conv=*(const float **)a[0],*sc=*(const float **)a[1],*ab=*(const float **)a[2];
  double *state=*(double **)a[3],*raw=*(double **)a[4];
  assert(*(unsigned *)a[5]==3&&*(unsigned *)a[6]==2&&*(unsigned *)a[7]==6&&*(unsigned *)a[8]==2);
  for(unsigned id=0;id<12;++id)for(unsigned t=0;t<3;++t){
   unsigned h=id/2,kh=h%2;double *s=state+id*2;const float *c=conv+t*20,*scal=sc+(t*2+kh)*3;
   double decay=ab[(t*6+h)*2],beta=ab[(t*6+h)*2+1];
   double k[]={c[(2+kh)*2]*scal[0],c[(2+kh)*2+1]*scal[0]};
   double delta=beta*(c[8+id]-decay*(s[0]*k[0]+s[1]*k[1]));
   s[0]=decay*s[0]+k[0]*delta;s[1]=decay*s[1]+k[1]*delta;
   raw[t*12+id]=s[0]*c[kh*2]*scal[1]+s[1]*c[kh*2+1]*scal[1];
  }if(mode==2)raw[17]+=1;if(mode==3)state[4]+=1;
 }else{
  assert(fn==ids+2);if(mode==8)return 1;
  const float *raw=*(const float **)a[0],*w=*(const float **)a[1],*sigmoid=*(const float **)a[2];double *out=*(double **)a[3];
  assert(*(unsigned *)a[4]==6&&*(unsigned *)a[5]==2);double eps=*(double *)a[6];
  for(unsigned h=0;h<6;++h){double x=raw[h*2],y=raw[h*2+1],s=1/sqrt((x*x+y*y)/2+eps);out[h*2]=x*s*w[0]*sigmoid[h*2];out[h*2+1]=y*s*w[1]*sigmoid[h*2+1];}
  if(mode==4)out[3]+=1;
 }return 0;
}
bool lie_hip_qwen_sigmoid_mul(float *x,const float *gate,size_t n,void *s){
 assert(s==stream&&n==12);++calls;if(mode==9)return false;
 for(size_t i=0;i<n;++i)x[i]*=1/(1+expf(-gate[i]));if(mode==5)x[3]+=.1f;return true;
}
int main(void){
 assert(lie_qual_gdn_fp64_fixture()&&live==0&&calls>0);
 for(mode=1;mode<=13;++mode){calls=0;assert(!lie_qual_gdn_fp64_fixture()&&live==0);}
 float c[60]={0},s[18]={0},ab[36]={0},raw[12]={0},norm[2]={0},z[12]={0};double state[24]={0},out[36],stats[24],ep[12];
 calls=0;assert(!lie_qual_gdn_fp64(c,s,ab,raw,norm,z,NAN,3,2,6,2,state,out,stats,ep));
 assert(!lie_qual_gdn_fp64(c,s,ab,raw,norm,z,1e-6,2049,2,6,2,state,out,stats,ep));
 assert(!lie_qual_gdn_fp64(c,s,ab,raw,norm,z,1e-6,3,2,5,2,state,out,stats,ep));
 assert(!lie_qual_gdn_fp64(NULL,s,ab,raw,norm,z,1e-6,3,2,6,2,state,out,stats,ep));
 qual_gpu unused={0};assert(!qg_launch(&unused,"invalid",UINT32_MAX,NULL));
 assert(calls==0&&live==0);puts("HOST synthetic GDN module/lifetime:19 cases PASS; NOT INFERENCE");return 0;
}
