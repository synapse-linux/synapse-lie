/* SPDX-License-Identifier: MIT */
/* Independent diagnostic equations, never a production dispatch. Each work
 * item owns a whole stream. No production wave reduction or normalization is
 * reused. Both the combined residual and isolated normalization are checked. */
extern "C" __attribute__((global)) void lie_qual_hc_combine_fp64(
 const float *before,const float *block,const float *inject,const float *gamma,
 const float *after,double *residual,double *normal,double *bound,
 unsigned rows,unsigned hidden,unsigned streams,unsigned parts,double eps) {
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
 if(id>=rows*streams)return;
 unsigned t=id/streams,s=id%streams;
 unsigned long base=(unsigned long)id*hidden;
 double logit=0;
 for(unsigned p=0;p<parts;++p)logit+=(double)inject[(unsigned long)id*parts+p];
 double weight=2.0/(1.0+__builtin_exp(-logit/(double)streams));
 double squares=0;
 for(unsigned j=0;j<hidden;++j){
  double r=before[base+j],b=block[(unsigned long)t*hidden+j],a=after[base+j];
  residual[base+j]=r+b*weight;
  double ar=r<0?-r:r,ab=b<0?-b:b;
  /* Declared diagnostic envelope: F32 scalar chain plus sigmoid absolute
   * weight error 2^-18. Not a proof of a platform libm implementation. */
  bound[base+j]=(ar+2.0*ab)*(16.0*0x1p-24/(1.0-16.0*0x1p-24))+ab*0x1p-18+1e-12;
  squares+=a*a;
 }
 double inverse=1.0/__builtin_sqrt(squares/(double)hidden+eps);
 for(unsigned j=0;j<hidden;++j)
  normal[base+j]=(double)after[base+j]*inverse*(double)gamma[(unsigned long)s*hidden+j];
}
