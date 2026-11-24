/* SPDX-License-Identifier: MIT */
/* Independent diagnostic equations, not a production kernel candidate.
 * Actual normalized scales, decay and beta are held fixed as input axes.
 * Each work item owns a complete value row; no DPP, LDS, delivery ring or
 * production algebraic output shortcut is reused. FMA contraction is off. */
extern "C" __attribute__((global)) void lie_qual_gdn_recurrence_fp64(
 const float *conv,const float *scales,const float *ab,double *state,double *raw,
 unsigned tokens,unsigned kh,unsigned vh,unsigned d) {
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
 if(id>=vh*d)return;
 unsigned h=id/d,v=id%d,khead=h%kh,channels=(2*kh+vh)*d;
 double *row=state+(unsigned long)id*d;
 for(unsigned t=0;t<tokens;++t) {
  const float *x=conv+(unsigned long)t*channels;
  const float *s=scales+((unsigned long)t*kh+khead)*3;
  double decay=ab[((unsigned long)t*vh+h)*2],beta=ab[((unsigned long)t*vh+h)*2+1];
  double inv_k=s[0],q_scale=s[1],prediction=0;
  for(unsigned k=0;k<d;++k)prediction+=row[k]*((double)x[(kh+khead)*d+k]*inv_k);
  double delta=beta*((double)x[2*kh*d+h*d+v]-decay*prediction),output=0;
  for(unsigned k=0;k<d;++k) {
   double key=(double)x[(kh+khead)*d+k]*inv_k;
   row[k]=decay*row[k]+key*delta;
   output+=row[k]*((double)x[khead*d+k]*q_scale);
  }
  raw[(unsigned long)t*vh*d+id]=output;
 }
}
extern "C" __attribute__((global)) void lie_qual_gdn_prep_stats_fp64(
 const float *conv,double *out,unsigned tokens,unsigned kh,unsigned vh,unsigned d) {
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
 if(id>=tokens*kh)return;
 unsigned t=id/kh,h=id%kh,channels=(2*kh+vh)*d;
 const float *x=conv+(unsigned long)t*channels;
 double qq=0,kk=0,qk=0,l1=0;
 for(unsigned k=0;k<d;++k) {
  double q=x[h*d+k],key=x[(kh+h)*d+k],product=q*key;
  qq+=q*q;kk+=key*key;qk+=product;l1+=product<0?-product:product;
 }
 out[(unsigned long)id*4]=qq;out[(unsigned long)id*4+1]=kk;
 out[(unsigned long)id*4+2]=qk;out[(unsigned long)id*4+3]=l1;
}
extern "C" __attribute__((global)) void lie_qual_gdn_norm_fp64(
 const float *raw,const float *weights,const float *sigmoid,double *out,
 unsigned vh,unsigned d,double eps) {
 unsigned h=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
 if(h>=vh)return;
 double squares=0;
 for(unsigned k=0;k<d;++k){double x=raw[h*d+k];squares+=x*x;}
 double inverse=1.0/__builtin_sqrt(squares/(double)d+eps);
 for(unsigned k=0;k<d;++k)
  out[h*d+k]=(double)raw[h*d+k]*inverse*(double)weights[k]*(double)sigmoid[h*d+k];
}
