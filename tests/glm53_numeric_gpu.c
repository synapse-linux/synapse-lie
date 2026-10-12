/* SPDX-License-Identifier: MIT */
/* Independent scalar GGUF decoding and double operator fixtures, no model forward. */
#define _GNU_SOURCE
#include "gpu_internal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#define GLM_IQ2_TABLE_STORAGE static const
#include "../src/models/glm53/iq2_grid.inc"
#undef GLM_IQ2_TABLE_STORAGE
static lie_error error;
static lie_glm53_gpu *gpu;
static size_t checks;
static double peak;
static void *registered_host;
static size_t registered_bytes;
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at line %d: %s (%s)\n",__LINE__,#x,error.message); exit(1); } ++checks; } while(0)
static uint32_t seed=531;
static unsigned random_byte(void) { seed^=seed<<13; seed^=seed>>17; seed^=seed<<5; return seed&255; }
static float value(unsigned i) { return (float)((int)((i*37)%203)-101)/37; }
static unsigned word16(const unsigned char *p) { return p[0]+256u*p[1]; }
static uint32_t word32(const unsigned char *p) { return p[0]+256u*p[1]+65536u*p[2]+16777216u*p[3]; }
static double half(unsigned bits) {
    unsigned sign=bits>>15,exponent=(bits>>10)&31,fraction=bits&1023;
    double v=exponent ? ldexp(1+fraction/1024.0,(int)exponent-15) : ldexp(fraction/1024.0,-14);
    return sign ? -v : v;
}
static size_t stride(unsigned type,unsigned n) {
    switch(type) { case 0:return n*4; case 30:return n*2; case 8:return n/32*34; case 10:return n/256*84; case 12:return n/256*144; default:return n/256*66; }
}
static double decode(const unsigned char *row,unsigned type,unsigned i) {
    if (type==0) { float f; memcpy(&f,row+4*i,4); return f; }
    if (type==30) { uint32_t bits=word16(row+2*i)<<16; float f; memcpy(&f,&bits,4); return f; }
    if (type==8) {
        const unsigned char *p=row+(i/32)*34;
        int q=p[2+i%32]; if(q>127) q-=256;
        return half(word16(p))*q;
    }
    unsigned local=i%256;
    if(type==10) {
        const unsigned char *p=row+(i/256)*84;
        unsigned half_block=local/128,within=local%128,group=within/16;
        unsigned packed_index=half_block*32+(group%2)*16+within%16;
        unsigned quant=(p[16+packed_index]>>(2*(group/2)))&3;
        unsigned scale=p[half_block*8+group];
        return half(word16(p+80))*(scale%16)*quant-half(word16(p+82))*(scale/16);
    }
    if(type==12) {
        const unsigned char *p=row+(i/256)*144;
        unsigned scales[8],mins[8];
        for(unsigned g=0;g<4;++g) { scales[g]=p[4+g]%64; mins[g]=p[8+g]%64; scales[g+4]=p[12+g]%16+16*(p[4+g]/64); mins[g+4]=p[12+g]/16+16*(p[8+g]/64); }
        unsigned group=local/32,byte=p[16+(group/2)*32+local%32];
        unsigned quant=group%2 ? byte/16 : byte%16;
        return half(word16(p))*scales[group]*quant-half(word16(p+2))*mins[group];
    }
    const unsigned char *p=row+(i/256)*66,*q=p+2+(local/32)*8;
    unsigned group8=(local%32)/8;
    unsigned grid_id=q[group8];
    uint32_t packed=word32(q+4),sign_bits=(packed>>(7*group8))%128;
    unsigned parity=0; for(unsigned j=0;j<7;++j) parity^=(sign_bits>>j)&1;
    unsigned signs=sign_bits+128*parity;
    double result=(double)((glm_iq2_grid[grid_id]>>(8*(local%8)))&255);
    if ((signs>>(local%8))&1) result=-result;
    return half(word16(p))*((packed>>28)+0.5)/4*result;
}
static lie_glm53_gpu_buffer *alloc(size_t n,const void *source) {
    lie_glm53_gpu_buffer *b=NULL;
    CHECK(lie_glm53_gpu_alloc(gpu,n,&b,&error)==LIE_OK);
    if(source) CHECK(lie_glm53_gpu_write(gpu,b,source,n,&error)==LIE_OK);
    return b;
}
static void close_value(float actual,double expected,const char *name) {
    double delta=fabs(actual-expected);
    if(delta>peak) peak=delta;
    if(!isfinite(actual) || delta>8e-5+5e-5*fabs(expected)) {
        fprintf(stderr,"%s actual %.9g expected %.17g delta %.9g\n",name,actual,expected,delta); exit(1);
    }
    ++checks;
}
static float rounded_bf16(float x) {
    uint32_t u; memcpy(&u,&x,4); u+=32767+((u>>16)&1); u&=0xffff0000u; memcpy(&x,&u,4); return x;
}
static void qwen_projection(lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,
    const lie_glm53_gpu_buffer *x,const unsigned char *host_w,const float *host_x,
    unsigned type,unsigned k,unsigned m,unsigned banks,size_t row) {
    lie_glm53_gpu_buffer *scratch=alloc(k/32*36+4,NULL);
    float *control=malloc(m*4),*candidate=malloc(m*4);
    double *prepared=calloc(k,sizeof(*prepared));CHECK(control && candidate && prepared);
    /* Independent operator reference for the copied activation quantizer.
     * Retain F32 division/roundf, then binary16 round-to-nearest-even scale.
     * This is not a CPU model forward or agreement with scalar F32 logits. */
    for(unsigned block=0;block<k/32;++block) {
        float maximum=0;for(unsigned i=0;i<32;++i)maximum=fmaxf(maximum,fabsf(host_x[block*32+i]));
        float d=maximum/127.0f;int exponent=0;frexpf(d,&exponent);
        double quantum=ldexp(1.0,exponent-1<-14?-24:exponent-11);
        double rounded=d?nearbyint((double)d/quantum)*quantum:0;
        for(unsigned i=0;i<32;++i)
            prepared[block*32+i]=maximum?roundf(host_x[block*32+i]/d)*rounded:0;
    }
    for(unsigned bank=0;bank<banks;++bank) {
        CHECK(lie_glm53_gpu_qwen_matvec(gpu,out,scratch,w,type,k,m,banks,bank,x,1,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out,control,m*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_qwen_matvec(gpu,out,scratch,w,type,k,m,banks,bank,x,4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out,candidate,m*4,&error)==LIE_OK);
        CHECK(memcmp(control,candidate,m*4)==0);
        for(unsigned r=0;r<m;++r) {
            double expected=0;
            for(unsigned i=0;i<k;++i)expected+=decode(host_w+(bank*m+r)*row,type,i)*prepared[i];
            close_value(control[r],expected,"Qwen quantized-activation projection");
        }
    }
    lie_glm53_gpu_buffer *outputs[3];lie_glm53_qwen_projection group[3];
    CHECK(banks==3);
    for(unsigned bank=0;bank<banks;++bank) {
        outputs[bank]=alloc(m*4,NULL);
        group[bank]=(lie_glm53_qwen_projection){outputs[bank],w,type,m,banks,bank,bank%2?4:1};
    }
    CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch,x,k,group,banks,&error)==LIE_OK);
    for(unsigned bank=0;bank<banks;++bank) {
        CHECK(lie_glm53_gpu_qwen_matvec(gpu,out,scratch,w,type,k,m,banks,bank,x,1,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out,control,m*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,outputs[bank],candidate,m*4,&error)==LIE_OK);
        CHECK(memcmp(control,candidate,m*4)==0);
    }
    /* Late invalid descriptors must reject before packing or any output write. */
    CHECK(lie_glm53_gpu_read(gpu,outputs[0],control,m*4,&error)==LIE_OK);
    group[2].bank=banks;
    CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch,x,k,group,banks,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_read(gpu,outputs[0],candidate,m*4,&error)==LIE_OK);
    CHECK(memcmp(control,candidate,m*4)==0);group[2].bank=2;
    group[2].out=outputs[0];
    CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch,x,k,group,banks,&error)==LIE_INVALID);
    group[2].out=outputs[2];group[2].weights=outputs[0];group[2].rows=1;group[2].banks=1;group[2].bank=0;
    /* A mutable weight view into a larger output tests cross-operation aliasing. */
    lie_glm53_gpu_buffer *large=alloc(row*m*banks+4096,NULL),*weight_view=NULL;
    CHECK(lie_glm53_gpu_view(gpu,large,0,row*m*banks,&weight_view,&error)==LIE_OK);
    group[0].out=large;group[2]=(lie_glm53_qwen_projection){outputs[2],weight_view,type,m,banks,2,1};
    CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch,x,k,group,banks,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch,x,k,NULL,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch,x,k,group,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_matvecs(gpu,scratch,x,k,group,17,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,out,scratch,w,type,k,m,banks,banks,x,4,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,out,out,w,type,k,m,banks,0,x,4,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,out,scratch,w,type,k,m,banks,0,x,2,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,out,scratch,w,30,k,m,banks,0,x,1,&error)==LIE_UNSUPPORTED);
    free(control);free(candidate);free(prepared);
}
static void projections(int qwen_only,int q2_down_only,int flash_extra) {
    const unsigned types[]={0,30,8,10,12,16};
    for(unsigned t=0;t<6;++t) for(unsigned geometry=0;geometry<2;++geometry) {
        unsigned type=types[t],k=geometry?4096:256,m=geometry?37:9,banks=3;
        if(q2_down_only || flash_extra) {
            if((type!=10 && !(flash_extra && type==12)) || geometry)continue;
            /* Actual Flash routed-down and KDA-Q/K geometry, new-only cases. */
            k=type==10?2048:4096;m=type==10?4096:8192;
        }
        if(qwen_only && type!=8 && type!=10 && type!=16 && !(flash_extra && type==12))continue;
        size_t row=stride(type,k),bytes=row*m*banks;
        unsigned char *w=calloc(bytes,1); float *x=malloc(k*4),*actual=malloc(m*4);
        CHECK(w && x && actual);
        for(unsigned i=0;i<k;++i) x[i]=value(i)/31;
        if(type==0 || type==30) {
            for(size_t i=0;i<(size_t)k*m*banks;++i) {
                float f=value((unsigned)i)/19; uint32_t bits; memcpy(&bits,&f,4);
                if(type==0) memcpy(w+4*i,&bits,4);
                else { w[2*i]=(unsigned char)(bits>>16); w[2*i+1]=(unsigned char)(bits>>24); }
            }
        } else for(unsigned bank=0;bank<banks;++bank) for(unsigned r=0;r<m;++r) for(unsigned block=0;block<k/(type==8?32:256);++block) {
            size_t block_size=type==8?34:type==10?84:type==12?144:66;
            unsigned char *p=w+(bank*m+r)*row+block*block_size;
            for(size_t j=0;j<block_size;++j) p[j]=(unsigned char)random_byte();
            size_t scale=type==10?80:0;
            p[scale]=0; p[scale+1]=0x20; /* d=2^-7, exact */
            if(type==10 || type==12) { p[scale+2]=0; p[scale+3]=0x18; }
        }
        lie_glm53_gpu_buffer *dw=alloc(bytes,w),*dx=alloc(k*4,x),*out=alloc(m*4,NULL);
        for(unsigned bank=0;!qwen_only && bank<banks;++bank) for(unsigned mode=0;mode<(type==30?2u:1u);++mode) {
            CHECK(lie_glm53_gpu_matvec(gpu,out,dw,type,k,m,banks,bank,dx,(int)mode,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_read(gpu,out,actual,m*4,&error)==LIE_OK);
            for(unsigned r=0;r<m;++r) {
                double expected=0;
                for(unsigned i=0;i<k;++i) expected+=decode(w+(bank*m+r)*row,type,i)*(mode?rounded_bf16(x[i]):x[i]);
                close_value(actual[r],expected,"matrix-vector");
            }
        }
        CHECK(lie_glm53_gpu_matvec(gpu,out,dw,type,k,m,banks,banks,dx,0,&error)==LIE_INVALID);
        CHECK(lie_glm53_gpu_matvec(gpu,dx,dw,type,k,m,banks,0,dx,0,&error)==LIE_INVALID);
        if(type==8 || type==10 || type==12 || type==16)
            qwen_projection(out,dw,dx,w,x,type,k,m,banks,row);
        if(qwen_only) {free(w);free(x);free(actual);continue;}
        lie_glm53_gpu_buffer *view=NULL;
        CHECK(lie_glm53_gpu_view(gpu,dw,row,bytes-row,&view,&error)==LIE_OK);
        lie_glm53_gpu_buffer *emb=alloc(k*4,NULL);
        CHECK(lie_glm53_gpu_embedding(gpu,emb,dw,type,k,m*banks,m+1,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,emb,x,k*4,&error)==LIE_OK);
        for(unsigned i=0;i<k;++i) close_value(x[i],decode(w+(m+1)*row,type,i),"embedding");
        CHECK(lie_glm53_gpu_view(gpu,dw,bytes,1,&view,&error)==LIE_INVALID && !view);
        free(w); free(x); free(actual);
    }
}
static double sigmoid(double x) { return 1/(1+exp(-x)); }
static void composition(void) {
    enum {N=4096};
    float *res=malloc(N*4*4),*block=malloc(N*4),*actual=malloc(N*4*4),*rms_weight=malloc(N*4);
    CHECK(res && block && actual && rms_weight);
    float mix[24],base[24],scale[3]={0.3f,0.2f,0.5f},split[24]; double expected[24];
    for(unsigned i=0;i<24;++i) { mix[i]=value(i*11)/7; base[i]=value(i*29)/13; }
    for(unsigned i=0;i<4*N;++i) res[i]=value(i)/7;
    for(unsigned i=0;i<N;++i) { block[i]=value(i*7)/13; rms_weight[i]=0.5f+value(i)/17; }
    for(unsigned i=0;i<4;++i) { expected[i]=sigmoid(mix[i]*(double)scale[0]+base[i])+1e-6; expected[4+i]=2*sigmoid(mix[4+i]*(double)scale[1]+base[4+i]); }
    double c[16];
    for(unsigned r=0;r<4;++r) {
        double maximum=-INFINITY,sum=0;
        for(unsigned j=0;j<4;++j) { c[4*r+j]=mix[8+4*r+j]*(double)scale[2]+base[8+4*r+j]; if(c[4*r+j]>maximum)maximum=c[4*r+j]; }
        for(unsigned j=0;j<4;++j) { c[4*r+j]=exp(c[4*r+j]-maximum); sum+=c[4*r+j]; }
        for(unsigned j=0;j<4;++j) c[4*r+j]=c[4*r+j]/sum+1e-6;
    }
    for(unsigned pass=0;pass<20;++pass) {
        if(pass) for(unsigned r=0;r<4;++r) { double sum=1e-6; for(unsigned j=0;j<4;++j)sum+=c[4*r+j]; for(unsigned j=0;j<4;++j)c[4*r+j]/=sum; }
        for(unsigned j=0;j<4;++j) { double sum=1e-6; for(unsigned r=0;r<4;++r)sum+=c[4*r+j]; for(unsigned r=0;r<4;++r)c[4*r+j]/=sum; }
    }
    for(unsigned i=0;i<16;++i)expected[8+i]=c[i];
    lie_glm53_gpu_buffer *dm=alloc(sizeof(mix),mix),*db=alloc(sizeof(base),base),*ds=alloc(sizeof(scale),scale),*dsp=alloc(sizeof(split),NULL),*dr=alloc(N*16,res),*do_=alloc(N*16,NULL),*dv=alloc(N*4,block),*dw=alloc(N*4,rms_weight);
    CHECK(lie_glm53_gpu_hc_split(gpu,dsp,dm,ds,db,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,dsp,split,sizeof(split),&error)==LIE_OK);
    for(unsigned i=0;i<24;++i)close_value(split[i],expected[i],"mHC split");
    CHECK(lie_glm53_gpu_hc_collapse(gpu,do_,dr,dsp,N,0,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,do_,actual,N*4,&error)==LIE_OK);
    for(unsigned i=0;i<N;++i) { double sum=0; for(unsigned h=0;h<4;++h)sum+=res[h*N+i]*expected[h]; close_value(actual[i],sum,"mHC collapse"); }
    CHECK(lie_glm53_gpu_hc_expand(gpu,do_,dv,dr,dsp,N,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,do_,actual,N*16,&error)==LIE_OK);
    for(unsigned h=0;h<4;++h)for(unsigned i=0;i<N;++i) { double sum=block[i]*expected[4+h]; for(unsigned src=0;src<4;++src)sum+=res[src*N+i]*expected[8+4*src+h]; close_value(actual[h*N+i],sum,"mHC expansion"); }
    CHECK(lie_glm53_gpu_hc_expand(gpu,dr,dv,dr,dsp,N,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_rms(gpu,do_,dv,dw,N,1e-5f,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,do_,actual,N*4,&error)==LIE_OK);
    double sum=0; for(unsigned i=0;i<N;++i)sum+=block[i]*(double)block[i];
    for(unsigned i=0;i<N;++i)close_value(actual[i],block[i]/sqrt(sum/N+1e-5)*rms_weight[i],"RMS");
    float *a=malloc(N*4),*b=malloc(N*4);CHECK(a&&b);
    for(unsigned i=0;i<N;++i) { a[i]=value(i)*17; b[i]=value(i*13)*13; }
    lie_glm53_gpu_buffer *da=alloc(N*4,a),*dup=alloc(N*4,b);
    CHECK(lie_glm53_gpu_swiglu(gpu,do_,da,dup,N,10,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,do_,actual,N*4,&error)==LIE_OK);
    for(unsigned i=0;i<N;++i) { double gate=fmin(a[i],10),up=fmax(-10,fmin(b[i],10)); close_value(actual[i],gate*sigmoid(gate)*up,"bounded SwiGLU"); }
    free(res);free(block);free(actual);free(rms_weight);free(a);free(b);
}
static void router(void) {
    float log[288],bias[288],weights[8]; int32_t ids[8];
    for(unsigned i=0;i<288;++i) { log[i]=0; bias[i]=0; }
    lie_glm53_gpu_buffer *dl=alloc(sizeof(log),log),*db=alloc(sizeof(bias),bias),*di=alloc(sizeof(ids),NULL),*dw=alloc(sizeof(weights),NULL);
    for(unsigned mode=0;mode<3;++mode) {
        if(mode) for(unsigned i=0;i<288;++i) { log[i]=mode==2?-100:value(i); bias[i]=value(i*13)/31; }
        CHECK(lie_glm53_gpu_write(gpu,dl,log,sizeof(log),&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,db,bias,sizeof(bias),&error)==LIE_OK);
        CHECK(lie_glm53_gpu_route(gpu,di,dw,dl,db,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,di,ids,sizeof(ids),&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,dw,weights,sizeof(weights),&error)==LIE_OK);
        double score[288],prob[288],selected[8],total=0;
        for(unsigned i=0;i<288;++i) { prob[i]=sigmoid(log[i]);score[i]=prob[i]+bias[i]; }
        for(unsigned slot=0;slot<8;++slot) { unsigned best=0;for(unsigned i=1;i<288;++i)if(score[i]>score[best])best=i;CHECK(ids[slot]==(int32_t)best);selected[slot]=prob[best];total+=selected[slot];score[best]=-INFINITY; }
        total=fmax(total,1.0/16384);
        for(unsigned slot=0;slot<8;++slot)close_value(weights[slot],selected[slot]/total*2.5,"router weights");
    }
}
static void read_only_mapping(void) {
    enum { K=256, M=9 };
    long page=sysconf(_SC_PAGESIZE); CHECK(page>0);
    registered_bytes=((K*M*4+(size_t)page-1)/(size_t)page)*(size_t)page;
    registered_host=mmap(NULL,registered_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    CHECK(registered_host!=MAP_FAILED);
    float *weights=registered_host,input[K],actual[M];
    for(unsigned i=0;i<K*M;++i) weights[i]=value(i)/17;
    for(unsigned i=0;i<K;++i) input[i]=value(i)/31;
    CHECK(mprotect(registered_host,registered_bytes,PROT_READ)==0);
    lie_glm53_gpu_buffer *mapped=NULL,*view=NULL,*x=alloc(sizeof(input),input),*out=alloc(sizeof(actual),NULL);
    CHECK(lie_glm53_gpu_register(gpu,registered_host,registered_bytes,&mapped,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,mapped,0,K*M*4,&view,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_write(gpu,view,input,sizeof(input),&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_matvec(gpu,out,view,0,K,M,1,0,x,0,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,out,actual,sizeof(actual),&error)==LIE_OK);
    for(unsigned row=0;row<M;++row) { double expected=0;for(unsigned i=0;i<K;++i)expected+=weights[row*K+i]*(double)input[i];close_value(actual[row],expected,"read-only mapped projection"); }
}
static void submission_scopes(void) {
    enum {N=512};
    size_t row=stride(8,N),bytes=row*N;
    unsigned char *w=calloc(bytes,1);CHECK(w!=NULL);
    float input[N],actual[N],control[N];
    for(unsigned i=0;i<N;++i) {
        input[i]=value(i)/31;
        for(unsigned b=0;b<N/32;++b)w[i*row+b*34+1]=0x3c; /* Q8 scale1 */
        w[i*row+(i/32)*34+2+i%32]=1; /* Identity matrix, original Q8_0 */
    }
    lie_glm53_gpu_buffer *dw=alloc(bytes,w),*dx=alloc(sizeof(input),input);
    lie_glm53_gpu_buffer *a=alloc(sizeof(input),NULL),*b=alloc(sizeof(input),NULL);
    lie_glm53_gpu_buffer *scratch=alloc(N/32*36+4,NULL);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_INVALID);
    /* This new dependent-chain control is not an old operator suite rerun. */
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,a,scratch,dw,8,N,N,1,0,dx,1,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,b,scratch,dw,8,N,N,1,0,a,1,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,a,scratch,dw,8,N,N,1,0,b,1,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,a,control,sizeof(control),&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,a,scratch,dw,8,N,N,1,0,dx,1,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,b,scratch,dw,8,N,N,1,0,a,1,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,a,scratch,dw,8,N,N,1,0,b,1,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,b,scratch,dw,8,N,N,1,1,a,1,&error)==LIE_INVALID);
    /* A host read must be completed even while the submission scope is open. */
    CHECK(lie_glm53_gpu_read(gpu,a,actual,sizeof(actual),&error)==LIE_OK);
    CHECK(memcmp(actual,control,sizeof(actual))==0);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_INVALID);
    float expected[N];memcpy(expected,input,sizeof(expected));
    for(unsigned pass=0;pass<3;++pass)for(unsigned block=0;block<N/32;++block) {
        float maximum=0;for(unsigned i=0;i<32;++i)maximum=fmaxf(maximum,fabsf(expected[block*32+i]));
        float d=maximum/127;int exponent=0;frexpf(d,&exponent);
        double quantum=ldexp(1.0,exponent-1<-14?-24:exponent-11);
        double rounded=d?nearbyint((double)d/quantum)*quantum:0;
        for(unsigned i=0;i<32;++i)expected[block*32+i]=(float)(maximum?roundf(expected[block*32+i]/d)*rounded:0);
    }
    for(unsigned i=0;i<N;++i)close_value(actual[i],expected[i],"Scoped dependent Qwen scratch reuse");
    /* Closing also drains an open scope before freeing any queued consumer. */
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_matvec(gpu,b,scratch,dw,8,N,N,1,0,a,1,&error)==LIE_OK);
    free(w);
}
/* Prepared original-body comparison, not executed by host CTest. This mode
 * requires its own fresh GPU admission. Synthetic component inputs only;
 * exact arrays and red zones compare to the separately launched F32 control.
 * No CPU numerical model forward and no performance measurements. */
static void bf16_batch_projection_lengths(unsigned k,unsigned m,
    const unsigned *ts,size_t trials,unsigned max_t) {
    enum {GUARD=16};
    CHECK(ts && trials && max_t && max_t<=2048);
    for(size_t i=0;i<trials;++i)CHECK(ts[i] && ts[i]<=max_t);
    const size_t count=(size_t)max_t*m+GUARD;
    unsigned char *weights=malloc((size_t)k*m*2);
    float *x=malloc((size_t)max_t*k*4),*actual=malloc(count*4);
    float *control=malloc(count*4),*sentinel=malloc(count*4);
    CHECK(weights && x && actual && control && sentinel);
    for(unsigned i=0;i<k*m;++i) {
        float v=value(i*31+3)/31;uint32_t bits;memcpy(&bits,&v,4);
        weights[i*2]=(unsigned char)(bits>>16);weights[i*2+1]=(unsigned char)(bits>>24);
    }
    for(unsigned i=0;i<max_t*k;++i)x[i]=value(i*17+5)/11;
    for(size_t i=0;i<count;++i)sentinel[i]=-123.25f;
    lie_glm53_gpu_buffer *dw=alloc((size_t)k*m*2,weights),*dx=alloc((size_t)max_t*k*4,x);
    lie_glm53_gpu_buffer *out0=alloc(count*4,NULL),*out1=alloc(count*4,NULL);
    for(size_t trial=0;trial<trials;++trial) {
        unsigned t=ts[trial];
        CHECK(lie_glm53_gpu_write(gpu,out0,sentinel,count*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,out1,sentinel,count*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_matrix_batch(gpu,out0,dw,30,k,m,1,dx,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_bf16_batch(gpu,out1,dw,k,m,dx,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out0,control,count*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out1,actual,count*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,control,count*4));
        for(size_t i=(size_t)t*m;i<count;++i)CHECK(actual[i]==sentinel[i]);
    }
    CHECK(lie_glm53_gpu_bf16_batch(gpu,out1,dw,0,m,dx,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_batch(gpu,out1,dw,31,m,dx,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_batch(gpu,out1,dw,k,4097,dx,1,&error)==LIE_INVALID);
    free(weights);free(x);free(actual);free(control);free(sentinel);
}
static void bf16_batch_projection(unsigned k,unsigned m) {
    const unsigned ts[]={1,3,5,9};
    bf16_batch_projection_lengths(k,m,ts,4,9);
}
static void hc_batch_composition_lengths(const unsigned *ts,size_t trials,
    unsigned max_t) {
    enum {K=16384,M=24,N=4096,GUARD=16};
    CHECK(ts && trials && max_t && max_t<=2048);
    for(size_t i=0;i<trials;++i)CHECK(ts[i] && ts[i]<=max_t);
    float *x=malloc(max_t*K*4),*res=malloc(max_t*K*4);
    unsigned char *weights=malloc(K*M*2);
    const size_t small=max_t*M+GUARD,large=max_t*K+GUARD;
    float *actual=malloc(large*4),*control=malloc(large*4),*sentinel=malloc(large*4);
    CHECK(x && res && weights && actual && control && sentinel);
    for(unsigned i=0;i<max_t*K;++i) {x[i]=value(i*17+5)/11;res[i]=value(i*23+13)/7;}
    for(unsigned i=0;i<K*M;++i) {
        float v=value(i*31+3)/31;uint32_t bits;memcpy(&bits,&v,4);
        weights[i*2]=(unsigned char)(bits>>16);weights[i*2+1]=(unsigned char)(bits>>24);
    }
    float scale[3]={0.3f,0.2f,0.5f},base[M];
    for(unsigned i=0;i<M;++i)base[i]=value(i*29)/13;
    for(size_t i=0;i<large;++i)sentinel[i]=-123.25f;
    lie_glm53_gpu_buffer *dw=alloc(K*M*2,weights),*dx=alloc(max_t*K*4,x);
    lie_glm53_gpu_buffer *dr=alloc(max_t*K*4,res),*ds=alloc(sizeof(scale),scale),*db=alloc(sizeof(base),base);
    lie_glm53_gpu_buffer *mix0=alloc(small*4,NULL),*mix1=alloc(small*4,NULL);
    lie_glm53_gpu_buffer *split0=alloc(small*4,NULL),*split1=alloc(small*4,NULL);
    lie_glm53_gpu_buffer *out0=alloc(large*4,NULL),*out1=alloc(large*4,NULL);
    for(size_t trial=0;trial<trials;++trial) {
        unsigned t=ts[trial];
        CHECK(lie_glm53_gpu_write(gpu,mix0,sentinel,small*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,mix1,sentinel,small*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_matrix_batch(gpu,mix0,dw,30,K,M,1,dx,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_bf16_batch(gpu,mix1,dw,K,M,dx,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,mix0,control,small*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,mix1,actual,small*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,control,small*4));
        for(size_t i=t*M;i<small;++i)CHECK(actual[i]==sentinel[i]);
        CHECK(lie_glm53_gpu_write(gpu,split0,sentinel,small*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,split1,sentinel,small*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,out0,sentinel,large*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,out1,sentinel,large*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_hc_batch(gpu,GLM_HC_SPLIT_BATCH,split0,mix0,ds,db,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_hc_batch(gpu,GLM_HC_COLLAPSE_BATCH,out0,dr,split0,NULL,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_hc_pre_batch(gpu,out1,split1,mix1,dr,ds,db,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,split0,control,small*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,split1,actual,small*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,control,small*4));
        for(size_t i=t*M;i<small;++i)CHECK(actual[i]==sentinel[i]);
        CHECK(lie_glm53_gpu_read(gpu,out0,control,large*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out1,actual,large*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,control,large*4));
        for(size_t i=t*N;i<large;++i)CHECK(actual[i]==sentinel[i]);
        /* Expand's original single-token control, at the exact token offsets. */
        for(unsigned token=0;token<t;++token) {
            lie_glm53_gpu_buffer *ov=NULL,*rv=NULL,*sv=NULL,*bv=NULL;
            CHECK(lie_glm53_gpu_view(gpu,out0,(size_t)token*K*4,K*4,&ov,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_view(gpu,dr,(size_t)token*K*4,K*4,&rv,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_view(gpu,split0,(size_t)token*M*4,M*4,&sv,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_view(gpu,dx,(size_t)token*K*4,N*4,&bv,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_hc_expand(gpu,ov,bv,rv,sv,N,&error)==LIE_OK);
        }
        /* Pack block input[token,N] independently of residual[token,4*N]. */
        for(unsigned token=0;token<t;++token)memcpy(actual+(size_t)token*N,x+(size_t)token*K,N*4);
        lie_glm53_gpu_buffer *block=alloc((size_t)t*N*4,actual);
        CHECK(lie_glm53_gpu_hc_batch(gpu,GLM_HC_EXPAND_BATCH,out1,block,dr,split1,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out0,control,large*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out1,actual,large*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,control,large*4));
        for(size_t i=t*K;i<large;++i)CHECK(actual[i]==sentinel[i]);
    }
    CHECK(lie_glm53_gpu_bf16_batch(gpu,mix1,dw,K,M,dx,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_batch(gpu,mix1,dw,K,M,dx,2049,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_batch(gpu,dx,dw,K,M,dx,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_hc_pre_batch(gpu,dr,split1,mix1,dr,ds,db,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_hc_pre_batch(gpu,out1,mix1,mix1,dr,ds,db,1,&error)==LIE_INVALID);
    lie_glm53_gpu_buffer *misaligned=NULL;
    CHECK(lie_glm53_gpu_view(gpu,out1,4,(large-1)*4,&misaligned,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_hc_pre_batch(gpu,misaligned,split1,mix1,dr,ds,db,1,&error)==LIE_INVALID);
    free(x);free(res);free(weights);free(actual);free(control);free(sentinel);
}
static void hc_batch_composition(void) {
    const unsigned ts[]={1,3,4,5,7,8,9,17};
    hc_batch_composition_lengths(ts,8,17);
    bf16_batch_projection(4096,128);bf16_batch_projection(4096,32);
    bf16_batch_projection(1536,4096);bf16_batch_projection(256,13);
}
static void hc_full_comparison(void) {
    const unsigned ts[]={2048};
    hc_batch_composition_lengths(ts,1,2048);
    bf16_batch_projection_lengths(4096,128,ts,1,2048);
    bf16_batch_projection_lengths(4096,32,ts,1,2048);
    bf16_batch_projection_lengths(1536,4096,ts,1,2048);
}
static void greedy_argmax_cases(void) {
    enum { WIDTH=154880,ROWS=4 };
    const uint32_t width=WIDTH,rows=ROWS;
    float *host=malloc((size_t)width*rows*sizeof(*host));
    CHECK(host!=NULL);
    for(uint32_t i=0;i<width;++i) {
        host[i]=-1.0f;
        host[width+i]=(float)i;
        host[2*width+i]=-3.0f;
        host[3*width+i]=2.0f;
    }
    host[17]=9.0f;host[256]=9.0f; /* tie must keep the lowest token ID */
    host[3*width+5]=NAN;          /* any non-finite logit must be reported */
    host[2*width+90]=-2.0f;host[2*width+3]=-2.0f;
    lie_glm53_gpu_buffer *logits=alloc((size_t)width*rows*sizeof(*host),host);
    lie_glm53_gpu_buffer *result=alloc(rows*2*sizeof(int32_t),NULL);
    lie_glm53_gpu_buffer *small=alloc(sizeof(int32_t),NULL);
    int32_t actual[ROWS*2]={0};
    CHECK(lie_glm53_gpu_argmax(gpu,result,logits,width,rows,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,result,actual,sizeof(actual),&error)==LIE_OK);
    CHECK(actual[0]==17&&actual[1]==0);
    CHECK(actual[2]==(int32_t)(width-1)&&actual[3]==0);
    CHECK(actual[4]==3&&actual[5]==0);
    CHECK(actual[6]==0&&actual[7]==1);
    CHECK(lie_glm53_gpu_argmax(gpu,small,logits,width,rows,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_argmax(gpu,result,logits,0,rows,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_argmax(gpu,result,logits,width,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_argmax(gpu,logits,logits,width,rows,&error)==LIE_INVALID);
    free(host);
}
/* Prepared synthetic direct-projection comparison only. No benchmark, model
 * forward or CTest GPU admission. All arrays/red zones compare to the original
 * separately launched matrix body; sampled FP64 dots are an additional check. */
static void direct_batch_projection(unsigned type,unsigned k,unsigned m) {
    enum {MAX_T=2048,GUARD=16};
    const unsigned ts[]={1,3,4,5,7,8,9,17,2048};
    const size_t row=stride(type,k),count=(size_t)MAX_T*m+GUARD;
    unsigned char *weights=malloc(row*m);
    float *x=malloc((size_t)MAX_T*k*4),*actual=malloc(count*4);
    float *control=malloc(count*4),*sentinel=malloc(count*4);
    CHECK(weights && x && actual && control && sentinel);
    for(unsigned r=0;r<m;++r) {
        if(type==0)for(unsigned i=0;i<k;++i) {
            float v=value(r*k+i*31+3)/31;memcpy(weights+row*r+i*4,&v,4);
        }
        else for(unsigned b=0;b<k/32;++b) {
            unsigned char *p=weights+row*r+b*34;p[0]=0;p[1]=0x24;
            for(unsigned j=0;j<32;++j)p[2+j]=(unsigned char)((int)((r*13+b*19+j*23)%255)-127);
        }
    }
    for(unsigned i=0;i<MAX_T*k;++i)x[i]=value(i*17+5)/11;
    for(size_t i=0;i<count;++i)sentinel[i]=-123.25f;
    lie_glm53_gpu_buffer *dw=alloc(row*m,weights),*dx=alloc((size_t)MAX_T*k*4,x);
    lie_glm53_gpu_buffer *out0=alloc(count*4,NULL),*out1=alloc(count*4,NULL);
    for(unsigned trial=0;trial<sizeof(ts)/sizeof(ts[0]);++trial) {
        unsigned t=ts[trial];
        CHECK(lie_glm53_gpu_write(gpu,out0,sentinel,count*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,out1,sentinel,count*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_matrix_batch(gpu,out0,dw,type,k,m,1,dx,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_direct_batch(gpu,out1,dw,type,k,m,dx,t,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out0,control,count*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,out1,actual,count*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,control,count*4));
        for(size_t i=(size_t)t*m;i<count;++i)CHECK(actual[i]==sentinel[i]);
        const unsigned rows[]={0,m/2,m-1},tokens[]={0,t-1};
        for(unsigned a=0;a<3;++a)for(unsigned b=0;b<2;++b) {
            double expected=0;
            for(unsigned i=0;i<k;++i)expected+=decode(weights+rows[a]*row,type,i)*x[tokens[b]*k+i];
            double error_abs=fabs(actual[(size_t)tokens[b]*m+rows[a]]-expected);
            CHECK(isfinite(error_abs) && error_abs<=2e-4);
            if(error_abs>peak)peak=error_abs;
        }
    }
    CHECK(lie_glm53_gpu_direct_batch(gpu,out1,dw,12,k,m,dx,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_direct_batch(gpu,out1,dw,type,k,m,dx,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_direct_batch(gpu,out1,dw,type,k,m,dx,2049,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_direct_batch(gpu,out1,dw,type,127,m,dx,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_direct_batch(gpu,out1,dw,type,k,8193,dx,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_direct_batch(gpu,dx,dw,type,k,m,dx,1,&error)==LIE_INVALID);
    lie_glm53_gpu_buffer *short_out=NULL,*unaligned_x=NULL;
    CHECK(lie_glm53_gpu_view(gpu,out1,0,m*4-4,&short_out,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_direct_batch(gpu,short_out,dw,type,k,m,dx,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_view(gpu,dx,1,k*4,&unaligned_x,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_direct_batch(gpu,out1,dw,type,k,m,unaligned_x,1,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_read(gpu,out1,control,count*4,&error)==LIE_OK);
    CHECK(!memcmp(control,actual,count*4));
    free(weights);free(x);free(actual);free(control);free(sentinel);
}
#include "glm53_mmq_gpu.inc"
#include "glm53_routed_gpu.inc"
#include "glm53_dense_gpu.inc"
#include "glm53_mha_gpu.inc"
#include "glm53_latent_prefill_gpu.inc"
#include "glm53_decode_experts_gpu.inc"
#include "glm53_decode_heads_gpu.inc"
#include "glm53_decode_lowrank_gpu.inc"
#include "glm53_hc_decode_gpu.inc"
#include "glm53_bf16_mapped_group_gpu.inc"
#include "glm53_bf16_matrix_gpu.inc"
#include "glm53_router_matrix_gpu.inc"
#include "glm53_hc_fused_gpu.inc"
int main(int argc,char **argv) {
#if LIE_GLM53_HC_FUSED_PREFILL
    if(argc==2 && !strcmp(argv[1],"--hc-fused-prefill-only"))return hc_fused_prefill_diagnostic();
#endif
    if(argc==2 && !strcmp(argv[1],"--bf16-mapped-group-only"))return bf16_mapped_group_rate();
    if(argc==2 && !strcmp(argv[1],"--router-matrix-only"))return router_matrix_comparisons();
    if(argc==2 && !strcmp(argv[1],"--bf16-matrix-only"))return bf_matrix_comparisons();
    int hc_decode_only=argc==2 && !strcmp(argv[1],"--hc-decode-only");
    int latent_only=argc==2 && !strcmp(argv[1],"--latent-prefill-only");
    int mha_only=argc==2 && !strcmp(argv[1],"--mha-only");
    int dense_only=argc==2 && !strcmp(argv[1],"--dense-wmma-only");
    int dense_wide_only=argc==2 && !strcmp(argv[1],"--dense-wide-only");
    int routed_grid_only=argc==2 && !strcmp(argv[1],"--mmq-routed-grid-only");
    int full_index=argc==3 && !strcmp(argv[1],"--mmq-full-only")?
        lie_test_glm53_full_shape_find(argv[2]):-1;
    int hc_full_only=argc==2 && !strcmp(argv[1],"--hc-full-only");
    int lowrank_only=argc==2 && !strcmp(argv[1],"--decode-lowrank-only");
    int decode_heads_only=argc==2 && !strcmp(argv[1],"--decode-heads-only");
    int decode_only=argc==2 && !strcmp(argv[1],"--decode-experts-only");
    int compact_remaining=argc==2 && !strcmp(argv[1],"--compact-experts-wide-only")?4:
        argc==2 && !strcmp(argv[1],"--compact-experts-after-t8")?2:
        argc==2 && !strcmp(argv[1],"--compact-experts-remaining")?1:0;
    routed_fast_exp_diagnostic=argc==2 && !strcmp(argv[1],"--compact-experts-fast-exp");
    int compact_only=compact_remaining || routed_fast_exp_diagnostic ||
        (argc==2 && !strcmp(argv[1],"--compact-experts-only"));
    int mmq_only=argc==2 && !strcmp(argv[1],"--mmq-only");
    int direct_only=argc==2 && !strcmp(argv[1],"--direct-batch-only");
    int hc_only=argc==2 && !strcmp(argv[1],"--hc-batch-only");
    int argmax_only=argc==2 && !strcmp(argv[1],"--argmax-only");
    int scopes_only=argc==2 && !strcmp(argv[1],"--scopes-only");
    int q2_down_only=argc==2 && !strcmp(argv[1],"--qwen-q2-down");
    int flash_extra=argc==2 && !strcmp(argv[1],"--qwen-flash-extra");
    int qwen_only=flash_extra || q2_down_only || (argc==2 && !strcmp(argv[1],"--qwen-only"));
    CHECK(argc==1 || qwen_only || scopes_only || hc_only || argmax_only || direct_only || mmq_only || decode_only || decode_heads_only || lowrank_only || hc_full_only || full_index>=0 || routed_grid_only || compact_only || dense_only || dense_wide_only || mha_only || latent_only || hc_decode_only);
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    if(hc_decode_only)hc_decode_comparison();
    else if(latent_only)latent_comparisons();
    else if(mha_only)mha_comparisons();
    else if(dense_only)dense_comparisons();
    else if(dense_wide_only)dense_wide_comparison();
    else if(compact_only)routed_comparisons(compact_remaining);
    else if(routed_grid_only)mmq_routed_grid_comparisons();
    else if(full_index>=0)mmq_full_shape_case((unsigned)full_index);
    else if(hc_full_only)hc_full_comparison();
    else if(lowrank_only)decode_lowrank_comparisons();
    else if(decode_heads_only)decode_heads_comparisons();
    else if(decode_only)decode_experts_comparisons();
    else if(mmq_only)mmq_comparisons();
    else if(direct_only) {
        direct_batch_projection(8,128,8192);
        direct_batch_projection(0,4096,288);
        direct_batch_projection(8,128,13);
        direct_batch_projection(0,256,13);
    }
    else if(hc_only)hc_batch_composition();
    else if(argmax_only)greedy_argmax_cases();
    else if(scopes_only)submission_scopes();
    else {
        projections(qwen_only,q2_down_only,flash_extra);
        if(!qwen_only) {composition();router();read_only_mapping();}
    }
    CHECK(lie_glm53_gpu_close(&gpu,&error)==LIE_OK);
    if(hc_decode_only) {
        CHECK(munmap(hc_decode_host,hc_decode_host_bytes)==0);
        printf("{\"checks\":%zu,\"hc_decode\":true,\"FP64_checks\":%zu,"
            "\"quality_gate\":false,\"bitwise_output_mismatches\":%zu,"
            "\"fp64_tolerance_flags\":%zu,\"nonfinite_values\":%zu,"
            "\"max_abs_vs_matvec\":%.17g,\"max_abs_vs_fp64\":%.17g,"
            "\"max_rel_vs_fp64\":%.17g,"
            "\"rotating_matrices\":90,\"mapped_readonly_weight_bytes\":%zu,"
            "\"reference_seconds\":%.9f,\"candidate_seconds\":%.9f,"
            "\"original_model\":false,\"canonical_performance\":false,\"pass\":true}\n",
            checks,hc_decode_fp64,hc_decode_bitwise_mismatches,
            hc_decode_fp64_tolerance_flags,hc_decode_nonfinite_values,
            hc_decode_max_abs_vs_matvec,hc_decode_max_abs_vs_fp64,
            hc_decode_max_rel_vs_fp64,hc_decode_host_bytes,
            hc_decode_reference_seconds,hc_decode_candidate_seconds);
        return 0;
    }
    if(!qwen_only && !scopes_only && !hc_only && !argmax_only && !direct_only && !mmq_only && !decode_only && !decode_heads_only && !lowrank_only && !hc_full_only && full_index<0 && !routed_grid_only && !compact_only && !dense_only && !dense_wide_only && !mha_only && !latent_only)
        CHECK(munmap(registered_host,registered_bytes)==0);
    if(latent_only) {
        printf("{\"checks\":%zu,\"sparse_prefill\":true,\"cases\":4,\"FP64_checks\":%zu,"
            "\"max_abs_error\":%.17g,\"FP64_outside\":%zu,\"query_rounding_peak\":%.17g,"
            "\"original_model\":false,\"quality_qualified\":false,\"pass\":%s}\n",
            checks,latent_fp64_checks,peak,latent_outside,latent_query_rounding_peak,latent_outside?"false":"true");
        return latent_outside?1:0;
    }
    if(argmax_only) {
        printf("{\"checks\":%zu,\"greedy_argmax\":true,\"rows\":4,\"width\":154880,"
            "\"lowest_index_tie\":true,\"nonfinite_reported\":true,"
            "\"original_model\":false,\"pass\":true}\n",checks);
        return 0;
    }
    if(mha_only) {
        printf("{\"checks\":%zu,\"dense_mha\":true,\"cases\":4,\"max_abs_error\":%.17g,"
            "\"FP64_projection_checks\":%zu,\"FP64_attention_checks\":%zu,\"FP64_outside\":%zu,"
            "\"original_weights\":false,\"model_forward\":false,\"pass\":%s}\n",
            checks,peak,mha_projection_checks,mha_attention_checks,mha_outside,mha_outside?"false":"true");
        return mha_outside?1:0;
    }
    if(dense_only || dense_wide_only) {
        printf("{\"checks\":%zu,\"dense_q8\":true,\"wide_only\":%s,\"cases\":%u,\"max_abs_error\":%.17g,"
            "\"group_single_full_bytes_equal\":true,\"independent_preparation_differences\":%zu,"
            "\"FP64_outside\":%zu,\"original_weights\":false,\"model_forward\":false,\"pass\":%s}\n",
            checks,dense_wide_only?"true":"false",dense_wide_only?1u:8u,
            peak,dense_pack_differences,dense_outside,
            dense_outside || dense_pack_differences?"false":"true");
        return dense_outside || dense_pack_differences?1:0;
    }
    if(compact_only) {
        printf("{\"checks\":%zu,\"compact_experts\":true,\"cases\":%u,\"max_abs_error\":%.17g,"
            "\"fusion_exact\":%s,\"fast_exp_diagnostic\":%s,"
            "\"fusion_differences\":%zu,\"fusion_outside\":%zu,"
            "\"fusion_max_abs\":%.17g,\"legacy_FP64_outside\":%zu,"
            "\"original_weights\":false,\"model_forward\":false,\"pass\":%s}\n",
            checks,6u-(unsigned)compact_remaining,peak,
            routed_fusion_differences?"false":"true",routed_fast_exp_diagnostic?"true":"false",
            routed_fusion_differences,routed_fusion_outside,routed_fusion_max_abs,
            routed_fp64_outside,
            routed_fp64_outside || routed_fusion_outside?"false":"true");
        return routed_fp64_outside || routed_fusion_outside?1:0;
    }
    if(routed_grid_only) {
        printf("{\"checks\":%zu,\"mmq_routed_grid_cap\":4,\"cases\":6,"
            "\"full_grid_reference\":true,\"max_sampled_abs_error\":%.17g,"
            "\"original_weights\":false,\"model_forward\":false,\"pass\":true}\n",checks,peak);
        return 0;
    }
    if(full_index>=0) {
        const lie_test_glm53_full_shape *f=&lie_test_glm53_full_shapes[full_index];
        printf("{\"checks\":%zu,\"mmq_full\":true,\"role\":\"%s\","
            "\"type\":%u,\"columns\":%u,\"rows\":%u,\"banks\":%u,\"tokens\":2048,"
            "\"paired\":%s,\"coupled_q2_down\":%s,\"original_gpu_full_bytes\":true,"
            "\"sampled_fp64_conditional_packed_input\":true,\"max_abs_error\":%.17g,"
            "\"independent_quantizer_qualified\":false,\"original_weights\":false,"
            "\"model_forward\":false,\"bench\":false,\"pass\":true}\n",
            checks,f->role,f->type,f->columns,f->rows,f->banks,
            f->paired?"true":"false",f->banks==288?"true":"false",peak);
        return 0;
    }
    if(hc_full_only) {
        printf("{\"checks\":%zu,\"hc_full\":true,\"tokens\":2048,"
            "\"compositions\":1,\"bf16_indexer_geometries\":3,"
            "\"exact_original_gpu_arrays\":true,\"original_weights\":false,"
            "\"model_forward\":false,\"bench\":false,\"pass\":true}\n",checks);
        return 0;
    }
    if(lowrank_only) {
        printf("{\"checks\":%zu,\"decode_lowrank_q8_k128\":true,\"cases\":4,"
            "\"independent_low_half_scales_and_codes\":true,\"full_fp64_operator_dots\":true,"
            "\"original_one_and_four_row_output_bytes\":true,\"max_abs_error\":%.17g,"
            "\"complete_activation_quantizer_qualified\":false,\"original_weights\":false,"
            "\"model_forward\":false,\"bench\":false,\"pass\":true}\n",checks,peak);
        return 0;
    }
    if(decode_heads_only) {
        printf("{\"checks\":%zu,\"decode_heads\":true,\"cases\":8,"
            "\"full_original_gpu_output_and_packed_bytes\":true,"
            "\"sampled_fp64_conditional_packed_input\":true,\"max_abs_error\":%.17g,"
            "\"independent_quantizer_qualified\":false,\"original_weights\":false,"
            "\"model_forward\":false,\"bench\":false,\"pass\":true}\n",checks,peak);
        return 0;
    }
    if(mmq_only) {
        printf("{\"checks\":%zu,\"mmq\":true,\"heads\":true,"
            "\"full_original_gpu_output_bytes\":true,"
            "\"sampled_fp64_conditional_packed_input\":true,"
            "\"independent_quantizer_qualified\":false,\"max_abs_error\":%.17g,"
            "\"model_forward\":false,\"bench\":false,\"pass\":true}\n",checks,peak);
        return 0;
    }
    if(decode_only) {
        printf("{\"checks\":%zu,\"decode_experts\":true,\"cases\":7,"
            "\"sampled_fp64_conditional_packed_input\":true,\"max_abs_error\":%.17g,"
            "\"independent_quantizer_qualified\":false,\"original_weights\":false,"
            "\"model_forward\":false,\"bench\":false,\"pass\":true}\n",checks,peak);
        return 0;
    }
    if(direct_only) {
        printf("{\"checks\":%zu,\"direct_batch\":true,\"q8_k128\":true,\"f32_router\":true,"
            "\"tokens\":[1,3,4,5,7,8,9,17,2048],\"max_abs_error\":%.17g,"
            "\"exact_original_gpu_arrays\":true,\"model_forward\":false,\"bench\":false,\"pass\":true}\n",checks,peak);
        return 0;
    }
    if(hc_only) {
        printf("{\"checks\":%zu,\"hc_batch\":true,\"bf16_indexer\":true,\"tokens\":[1,3,4,5,7,8,9,17],"
            "\"exact_original_gpu_arrays\":true,\"model_forward\":false,\"pass\":true}\n",checks);
        return 0;
    }
    printf("{\"checks\":%zu,\"max_abs_error\":%.17g,\"original_formats\":%u,\"qwen_only\":%s,\"glm_q2_down_geometry\":%s,\"glm_q4_kda_geometry\":%s,\"submission_scopes\":%s,\"model_forward\":false,\"pass\":true}\n",checks,peak,scopes_only?1:flash_extra?2:q2_down_only?1:qwen_only?3:6,qwen_only?"true":"false",q2_down_only || flash_extra?"true":"false",flash_extra?"true":"false",scopes_only?"true":"false");
    return 0;
}
