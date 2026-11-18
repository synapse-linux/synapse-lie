/* SPDX-License-Identifier: MIT */
/* Independent scalar GPU reference. Format table is an upstream constant;
 * no production decode, routing, WMMA or reduction helper is called. */
#include "moe-routed-grid.inc"
static __attribute__((device)) double ab(double x){return x<0?-x:x;}
static __attribute__((device)) double gm(unsigned n){double u=0x1p-24;return n*u/(1-n*u);}
static __attribute__((device)) double silu(double g,double u){return g/(1+__builtin_exp(-g))*u;}
static __attribute__((device)) unsigned u32(const unsigned char *p){return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);}
static __attribute__((device)) double iq(const unsigned char *w,unsigned k,bool native){
 const unsigned char *b=w+(k/256)*66;unsigned g=(k%256)/32,s=(k%32)/8,j=k%8;
 unsigned ix=u32(b+2+g*8),h=u32(b+6+g*8),signs=(h>>(7*s))&127;
 signs|=(__builtin_popcount(signs)&1)<<7;
 double magnitude=(double)((lie_qual_mr_grid[(ix>>(8*s))&255]>>(8*j))&255);
 if(signs&(1u<<j))magnitude=-magnitude;
 double scale=(double)*reinterpret_cast<const _Float16 *>(b)*(2*(h>>28)+1)*.125;
 return native?(double)(_Float16)(magnitude*(double)(_Float16)scale):magnitude*scale;
}
static __attribute__((device)) double q2(const unsigned char *w,unsigned k,bool native){
 const unsigned char *b=w+(k/256)*84;unsigned i=k%256,sm=b[i/16];
 unsigned code=(b[16+(i/128)*32+i%32]>>(2*((i%128)/32)))&3;
 double value=(double)*reinterpret_cast<const _Float16 *>(b+80)*(sm&15)*code-
              (double)*reinterpret_cast<const _Float16 *>(b+82)*(sm>>4);
 /* Products of a half scale and four-bit integers are exact in F32. The
  * native fused affine is rounded to F32, then its weight is rounded to F16. */
 return native?(double)(_Float16)(float)value:value;
}
extern "C" __attribute__((global)) void lie_qual_mr_top_fp64(const float *logits,double *out,unsigned rows,unsigned used){
 unsigned t=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();if(t>=rows)return;
 unsigned ids[10];double selected[10];
 for(unsigned s=0;s<used;++s){
  int best=-1;double v=-__builtin_inf();
  for(unsigned e=0;e<512;++e){bool found=false;for(unsigned j=0;j<s;++j)found|=ids[j]==e;
   if(!found&&(best<0||(double)logits[t*513+e]>v)){best=(int)e;v=logits[t*513+e];}}
  ids[s]=(unsigned)best;selected[s]=v;out[t*used+s]=best;
 }
 double maximum=selected[0],sum=0;for(unsigned s=0;s<used;++s){selected[s]=__builtin_exp(selected[s]-maximum);sum+=selected[s];}
 for(unsigned s=0;s<used;++s){double w=selected[s]/sum;out[rows*used+t*used+s]=w;out[2*rows*used+t*used+s]=gm(1024)*ab(w)+1e-12;}
}
extern "C" __attribute__((global)) void lie_qual_mr_pair_fp64(const unsigned char *gw,const unsigned char *uw,
 const _Float16 *x,const float *native_pair,double *out,unsigned rows,unsigned used,unsigned hidden,unsigned mid){
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();unsigned slots=rows*used,pc=slots*mid;
 double *base=out+3*slots;if(id>=pc)return;
 unsigned slot=id/mid,m=id%mid,t=slot/used;unsigned long rowbytes=(hidden/256)*66;
 const unsigned char *g=gw+((unsigned long)slot*mid+m)*rowbytes,*u=uw+((unsigned long)slot*mid+m)*rowbytes;
 double gate=0,up=0,gl=0,ul=0,rawg=0,rawu=0;
 for(unsigned k=0;k<hidden;++k){double a=x[t*hidden+k],gv=iq(g,k,true)*a,uv=iq(u,k,true)*a;
  gate+=gv;up+=uv;gl+=ab(gv);ul+=ab(uv);rawg+=iq(g,k,false)*a;rawu+=iq(u,k,false)*a;}
 double y=silu(gate,up),eg=gm(hidden)*gl,eu=gm(hidden)*ul;
 double bound=1.1*eg*(ab(up)+eu)+ab(gate/(1+__builtin_exp(-gate)))*eu+ab(gate*up)*0x1p-20+gm(2)*ab(y)+1e-12;
 base[id]=gate;base[pc+id]=up;base[2*pc+id]=y;base[3*pc+id]=bound;base[4*pc+id]=silu(rawg,rawu);
 /* Independently reconstruct the specified per-slot power-of-two pack from
  * its captured native F32 input. Max reduction order does not affect max. */
 if(m==0){
  float max=0;for(unsigned k=0;k<mid;++k){float v=native_pair[slot*mid+k];if(v<0)v=-v;if(v>max)max=v;}
  unsigned bits=__builtin_bit_cast(unsigned,max);int shift=max==0?0:13-(int((bits>>23)&255)-127);
  if(shift< -120)shift=-120;if(shift>120)shift=120;
  float scale=__builtin_bit_cast(float,unsigned(127+shift)<<23),inv=__builtin_bit_cast(float,unsigned(127-shift)<<23);
  base[6*pc+slot]=inv;
  for(unsigned k=0;k<mid;++k)base[5*pc+slot*mid+k]=(double)(_Float16)(native_pair[slot*mid+k]*scale);
 }
}
extern "C" __attribute__((global)) void lie_qual_mr_down_fp64(const unsigned char *w,const _Float16 *scaled,
 const float *inverse,double *out,unsigned rows,unsigned used,unsigned hidden,unsigned mid){
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();unsigned slots=rows*used,dc=slots*hidden;
 if(id>=dc)return;unsigned slot=id/hidden,m=id%hidden;
 const unsigned char *row=w+((unsigned long)slot*hidden+m)*((mid+255)/256)*84;
 double sum=0,l1=0,raw=0;
 for(unsigned k=0;k<mid;++k){double x=scaled[slot*mid+k],v=q2(row,k,true)*x;sum+=v;l1+=ab(v);raw+=q2(row,k,false)*x;}
 double inv=inverse[slot],value=sum*inv,e=gm(mid+1)*l1*ab(inv);
 double *base=out+4*slots+6*slots*mid;
 base[id]=value;base[dc+id]=e+(ab(value)+e)*0x1p-11+0x1p-25+1e-12;base[2*dc+id]=raw*inv;
}
extern "C" __attribute__((global)) void lie_qual_mr_final_fp64(const _Float16 *experts,const float *w,const float *shared,
 const float *gate,double *out,unsigned rows,unsigned used,unsigned hidden,unsigned mid){
 unsigned id=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x(),hc=rows*hidden;
 if(id>=hc)return;unsigned t=id/hidden,m=id%hidden;double sum=0,l1=0;
 for(unsigned s=0;s<used;++s){double v=(double)w[t*used+s]*(double)experts[(t*used+s)*hidden+m];sum+=v;l1+=ab(v);}
 double g=1/(1+__builtin_exp(-(double)gate[t])),v=g*(double)shared[id];sum+=v;l1+=ab(v);
 double *base=out+4*rows*used+6*rows*used*mid+3*rows*used*hidden;
 base[id]=sum;base[hc+id]=gm(2*used+2)*l1+ab((double)shared[id])*0x1p-20+1e-12;
}
