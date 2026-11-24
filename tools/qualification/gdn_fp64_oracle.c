/* SPDX-License-Identifier: MIT */
#include "gdn_fp64_oracle.h"
#include "qual_gpu_module.h"
#include "lie/hip_qwen_activations.h"
#include <math.h>
#include <stdlib.h>
extern const unsigned char lie_qual_gdn_fp64_code[];
bool lie_qual_gdn_fp64(const float *conv,const float *scales,const float *ab,
 const float *native_last,const float *norm,const float *z,double eps,unsigned t,
 unsigned kh,unsigned vh,unsigned d,double *state,double *raw,double *stats,double *epilogue){
 if(!conv||!scales||!ab||!native_last||!norm||!z||!state||!raw||!stats||!epilogue||
 !t||t>2048||!kh||kh>16||!vh||vh>48||vh%kh||!d||d>128||!isfinite(eps)||eps<0)return false;
#ifdef LIE_QUAL_GDN_ORACLE_HOST_FIXTURE
 if(t!=3||kh!=2||vh!=6||d!=2)return false;
#endif
 size_t cb=(size_t)t*(2*kh+vh)*d*4,sb=(size_t)t*kh*3*4,ab_bytes=(size_t)t*vh*2*4;
 size_t state_bytes=(size_t)vh*d*d*8,raw_bytes=(size_t)t*vh*d*8,stats_bytes=(size_t)t*kh*4*8,last_bytes=(size_t)vh*d*4;
 float *ones=malloc(last_bytes);if(!ones)return false;
 for(size_t i=0;i<(size_t)vh*d;++i)ones[i]=1;
 qual_gpu o={0};void *cv=NULL,*sc=NULL,*aa=NULL,*st=NULL,*rr=NULL,*ss=NULL,*nl=NULL,*nw=NULL,*zz=NULL,*sg=NULL,*ep=NULL;
 bool ok=qg_open(&o,lie_qual_gdn_fp64_code)&&qg_buffer(&o,cb,&cv)&&qg_buffer(&o,sb,&sc)&&
 qg_buffer(&o,ab_bytes,&aa)&&qg_buffer(&o,state_bytes,&st)&&qg_buffer(&o,raw_bytes,&rr)&&
 qg_buffer(&o,stats_bytes,&ss)&&qg_buffer(&o,last_bytes,&nl)&&qg_buffer(&o,d*4,&nw)&&
 qg_buffer(&o,last_bytes,&zz)&&qg_buffer(&o,last_bytes,&sg)&&qg_buffer(&o,last_bytes*2,&ep)&&
 qg_upload(&o,cv,conv,cb)&&qg_upload(&o,sc,scales,sb)&&qg_upload(&o,aa,ab,ab_bytes)&&
 qg_upload(&o,st,state,state_bytes)&&qg_upload(&o,nl,native_last,last_bytes)&&
 qg_upload(&o,nw,norm,d*4)&&qg_upload(&o,zz,z,last_bytes)&&qg_upload(&o,sg,ones,last_bytes);
 void *prep[]={&cv,&ss,&t,&kh,&vh,&d};
 void *recurrent[]={&cv,&sc,&aa,&st,&rr,&t,&kh,&vh,&d};
 void *normalized[]={&nl,&nw,&sg,&ep,&vh,&d,&eps};
 if(ok)ok=qg_launch(&o,"lie_qual_gdn_prep_stats_fp64",t*kh,prep)&&
 qg_launch(&o,"lie_qual_gdn_recurrence_fp64",vh*d,recurrent)&&
 lie_hip_qwen_sigmoid_mul(sg,zz,vh*d,o.stream)&&
 qg_launch(&o,"lie_qual_gdn_norm_fp64",vh,normalized)&&
 qg_read(&o,raw,rr,raw_bytes)&&qg_read(&o,state,st,state_bytes)&&
 qg_read(&o,stats,ss,stats_bytes)&&qg_read(&o,epilogue,ep,last_bytes*2);
 bool closed=qg_close(&o);
 if(closed)free(ones); /* Otherwise borrowed host upload storage stays live. */
 return ok&&closed;
}
bool lie_qual_gdn_fp64_fixture(void){
 /* Strictly synthetic asymmetric rational inputs, nonzero initial state,
  * three tokens, two key heads, six value heads and two dimensions. */
 float conv[60],scales[18],ab[36],native[12],norm[]={1,.5f},z[12]={0};
 double state[24],initial[24],raw[36],stats[24],epilogue[12],want[36];
 for(unsigned i=0;i<60;++i)conv[i]=((int)(i%13)-6)*.125f;
 for(unsigned i=0;i<18;++i)scales[i]=i%3==0?.5f:i%3==1?.25f:0;
 for(unsigned i=0;i<36;++i)ab[i]=i%2?.5f:.75f;
 for(unsigned i=0;i<24;++i)state[i]=initial[i]=((int)(i%7)-3)*.125;
 for(unsigned i=0;i<12;++i)native[i]=(float)((int)i-6)*.25f;
 /* CPU reference is permitted only for this tiny synthetic geometry. It uses
  * explicit full matrices and separate decay/update/output passes. */
 for(unsigned t=0;t<3;++t)for(unsigned h=0;h<6;++h)for(unsigned v=0;v<2;++v){
  double *s=initial+(h*2+v)*2,decayed[2],key[2],query[2];unsigned kh=h%2;
  for(unsigned k=0;k<2;++k){decayed[k]=s[k]*.75;key[k]=conv[t*20+(2+kh)*2+k]*.5;query[k]=conv[t*20+kh*2+k]*.25;}
  double prediction=decayed[0]*key[0]+decayed[1]*key[1];
  double delta=(conv[t*20+8+h*2+v]-prediction)*.5;
  for(unsigned k=0;k<2;++k)s[k]=decayed[k]+delta*key[k];
  want[t*12+h*2+v]=s[0]*query[0]+s[1]*query[1];
 }
 if(!lie_qual_gdn_fp64(conv,scales,ab,native,norm,z,1e-6,3,2,6,2,state,raw,stats,epilogue))return false;
 if(memcmp(raw,want,sizeof want)||memcmp(state,initial,sizeof state))return false;
 for(unsigned t=0;t<3;++t)for(unsigned h=0;h<2;++h){
  double q0=conv[t*20+h*2],q1=conv[t*20+h*2+1],k0=conv[t*20+(2+h)*2],k1=conv[t*20+(2+h)*2+1];
  double expected[]={q0*q0+q1*q1,k0*k0+k1*k1,q0*k0+q1*k1,fabs(q0*k0)+fabs(q1*k1)};
  if(memcmp(stats+(t*2+h)*4,expected,sizeof expected))return false;
 }
 for(unsigned h=0;h<6;++h){
  double x=native[h*2],y=native[h*2+1],scale=1/sqrt((x*x+y*y)/2+1e-6);
  if(fabs(epilogue[h*2]-x*scale*.5)>1e-12||fabs(epilogue[h*2+1]-y*scale*.25)>1e-12)return false;
 }
 return true;
}
