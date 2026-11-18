/* SPDX-License-Identifier: MIT */
/* Independent GPU-only scalar reference, no production WMMA/format helpers.
 * The alternate input representations are diagnostic axes, not a promotion. */
static __attribute__((device)) double absd(double x){return x<0?-x:x;}
static __attribute__((device)) double gamma32(unsigned n){double u=0x1p-24;return n*u/(1-n*u);}
static __attribute__((device)) double swiglu(double gate,double up){return gate/(1+__builtin_exp(-gate))*up;}
static __attribute__((device)) double weight(const signed char *w,unsigned m,unsigned k,unsigned width){
 const signed char *p=w+((unsigned long)m*(width/32)+k/32)*34;
 return (double)*reinterpret_cast<const _Float16 *>(p)*(double)p[2+k%32];
}
static __attribute__((device)) double activation(const signed char *q,unsigned t,unsigned k){
 const signed char *p=q+(unsigned long)(k/32)*576;
 return (double)*reinterpret_cast<const float *>(p+512+t*4)*(double)p[(k%32/16)*256+t*16+k%16];
}
extern "C" __attribute__((global)) void lie_qual_moe_up_fp64(
 const float *rw,const float *x,const signed char *gw,const signed char *uw,
 const signed char *qx,const _Float16 *native_pair,const signed char *dw,
 double *out,unsigned rows,unsigned hidden,unsigned mid,unsigned router) {
 (void)native_pair;(void)dw;
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
 unsigned rc=rows*router,uc=rows*mid;
 if(id<rc){
  unsigned t=id/router,m=id%router;double sum=0,l1=0;
  for(unsigned k=0;k<hidden;++k){double v=(double)rw[(unsigned long)m*hidden+k]*(double)x[(unsigned long)t*hidden+k];sum+=v;l1+=absd(v);}
  out[id]=sum;out[rc+id]=gamma32(hidden)*l1+1e-12;
 }
 if(id<uc){
  unsigned t=id/mid,m=id%mid;double g=0,u=0,g16=0,u16=0,g32=0,u32=0,gl1=0,ul1=0;
  for(unsigned k=0;k<hidden;++k){
   double a=weight(gw,m,k,hidden),b=weight(uw,m,k,hidden);
   double q=activation(qx,t,k),f=x[(unsigned long)t*hidden+k],h=(double)(_Float16)f;
   g+=a*q;u+=b*q;gl1+=absd(a*q);ul1+=absd(b*q);
   g16+=a*h;u16+=b*h;g32+=a*f;u32+=b*f;
  }
  double value=swiglu(g,u),eg=gamma32(hidden)*gl1,eu=gamma32(hidden)*ul1;
  /* SiLU is globally 1.1-Lipschitz; include isolated native exp diagnostic
   * envelope2^-20, F32 product rounding and the native F16 output rounding.
   * This is deliberately conservative; it is not a native libm proof. */
  double e=1.1*eg*(absd(u)+eu)+absd(g/(1+__builtin_exp(-g)))*eu+
      absd(g*u)*0x1p-20+gamma32(2)*absd(value);
  e+=(absd(value)+e)*0x1p-11+0x1p-25+1e-12;
  double *base=out+2*rc;
  base[id]=g;base[uc+id]=u;base[2*uc+id]=value;base[3*uc+id]=e;
  base[4*uc+id]=swiglu(g16,u16);base[5*uc+id]=swiglu(g32,u32);
 }
}
extern "C" __attribute__((global)) void lie_qual_moe_down_fp64(
 const _Float16 *native_pair,const signed char *dw,double *out,
 unsigned rows,unsigned hidden,unsigned mid,unsigned router) {
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
 unsigned hc=rows*hidden,uc=rows*mid;
 if(id>=hc)return;
 unsigned t=id/hidden,m=id%hidden;
 const double *pair=out+2*rows*router;
 double sum=0,l1=0,q8=0,f16=0,f32=0;
 for(unsigned k=0;k<mid;++k){
  /* Native down reconstructs Q8_0 weights in F16 before F32 WMMA. */
  double w=(double)(_Float16)weight(dw,m,k,mid);
  double v=w*(double)native_pair[(unsigned long)t*mid+k];sum+=v;l1+=absd(v);
  q8+=w*(double)(_Float16)pair[2*uc+t*mid+k];
  f16+=w*(double)(_Float16)pair[4*uc+t*mid+k];
  f32+=w*(double)(_Float16)pair[5*uc+t*mid+k];
 }
 double *base=out+2*rows*router+6*uc;
 base[id]=sum;base[hc+id]=gamma32(mid)*l1+1e-12;
 base[2*hc+id]=q8;base[3*hc+id]=f16;base[4*hc+id]=f32;
}
