/* SPDX-License-Identifier: MIT */
/* Independent scalar FP64 equations over captured operands, GPU only.
 * No native WMMA/reduction/packing helpers or production dispatch are reused. */
static __attribute__((device)) double absd(double x){return x<0?-x:x;}
static __attribute__((device)) double gamma32(unsigned n){double u=0x1p-24;return n*u/(1-n*u);}
static __attribute__((device)) double sigmoid(double x){return 1.0/(1.0+__builtin_exp(-x));}
extern "C" __attribute__((global)) void lie_qual_ffn_fp64(
 const _Float16 *dw,const _Float16 *dx,const float *native_down,
 const _Float16 *uw,const _Float16 *low,const float *xn,
 const float *iw,const float *native_mixed,const signed char *packed,
 double *out,unsigned rows,unsigned hidden,unsigned rank) {
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
 unsigned dc=rows*rank,mc=rows*hidden,ic=rows*12;
 double *down=out,*db=down+dc,*silu=db+dc,*sb=silu+dc;
 double *mixed=sb+dc,*mb=mixed+mc,*inject=mb+mc,*ib=inject+ic;
 double *decoded=ib+ic,*qb=decoded+mc,*scale_error=qb+mc,*scale_bound=scale_error+mc;
 if(id<dc){
  unsigned t=id/rank,m=id%rank;double sum=0,l1=0;
  for(unsigned k=0;k<4*hidden;++k){double v=(double)dw[(unsigned long)m*4*hidden+k]*(double)dx[(unsigned long)t*4*hidden+k];sum+=v;l1+=absd(v);}
  down[id]=sum;db[id]=gamma32(4*hidden)*l1+1e-12;
  double x=native_down[id];silu[id]=.25*x*sigmoid(.25*x);
  /* Explicit diagnostic transcendental envelope, not a native libm proof. */
  sb[id]=.25*absd(x)*(0x1p-20+8*0x1p-24)+1e-12;
 }
 if(id<mc){
  unsigned t=id/hidden,h=id%hidden;double value=0,bound=0,l1x=0;
  for(unsigned s=0;s<4;++s){
   double g=0,l1=0;
   for(unsigned k=0;k<rank;++k){double v=(double)uw[((unsigned long)s*hidden+h)*rank+k]*(double)low[(unsigned long)t*rank+k];g+=v;l1+=absd(v);}
   double x=xn[(unsigned long)t*4*hidden+s*hidden+h];
   value+=x*sigmoid(g);l1x+=absd(x);
   bound+=absd(x)*(.25*gamma32(rank)*l1+0x1p-20);
  }
  mixed[id]=.25*value;mb[id]=.25*(bound+gamma32(8)*l1x)+1e-12;
  unsigned block=h/32,pos=h%32;const signed char *tile=packed+(unsigned long)block*576;
  int code=tile[(pos/16)*256+t*16+pos%16];
  float d=*reinterpret_cast<const float *>(tile+512+t*4);
  double largest=0;
  for(unsigned j=0;j<32;++j){double v=absd(native_mixed[(unsigned long)t*hidden+block*32+j]);if(v>largest)largest=v;}
  double exact_scale=largest/127.0;
  decoded[id]=(double)code*(double)d;
  qb[id]=.5*absd(d)+8*0x1p-24*largest+1e-12;
  scale_error[id]=absd((double)d-exact_scale);
  scale_bound[id]=8*0x1p-24*exact_scale+1e-12;
  if(code==-128||d<0){qb[id]=-1;scale_bound[id]=-1;}
 }
 if(id<ic){
  unsigned t=id/12,o=(id%12)/3,p=id%3;double sum=0,l1=0;
  unsigned end=(p+1)*1024;if(end>hidden)end=hidden;
  for(unsigned s=0;s<4;++s)for(unsigned h=p*1024;h<end;++h){
   double v=(double)iw[(unsigned long)o*4*hidden+s*hidden+h]*(double)xn[(unsigned long)t*4*hidden+s*hidden+h];sum+=v;l1+=absd(v);
  }
  inject[id]=sum;ib[id]=gamma32(64)*l1+1e-12;
 }
}
