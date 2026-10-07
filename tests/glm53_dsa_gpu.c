/* SPDX-License-Identifier: MIT */
/* Independent double DSA fixtures; synthetic data only, no CPU model forward. */
#include "gpu_internal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_error error;
static lie_glm53_gpu *gpu;
static size_t checks;
static double peak;
#define CHECK(x) do {if(!(x)){fprintf(stderr,"Check failed at %d: %s (%s)\n",__LINE__,#x,error.message);exit(1);}++checks;}while(0)
static float value(unsigned i) {return (float)((int)(i*37%211)-105)/211;}
static uint16_t half_encode(float f) {
    uint32_t u;memcpy(&u,&f,4);unsigned sign=u>>31,e=(u>>23)&255,m=u&8388607;
    if(e>=143)return (uint16_t)((sign<<15)|31744);
    if(e<103)return (uint16_t)(sign<<15);
    if(e<113) {
        m|=8388608;unsigned shift=126-e,low=m&((1u<<shift)-1),out=m>>shift;
        unsigned halfway=1u<<(shift-1);if(low>halfway || (low==halfway && (out&1)))++out;
        return (uint16_t)((sign<<15)|out);
    }
    unsigned out=((e-112)<<10)|(m>>13),low=m&8191;
    if(low>4096 || (low==4096 && (out&1)))++out;
    return (uint16_t)((sign<<15)|out);
}
static double half_decode(uint16_t u) {
    unsigned e=(u>>10)&31,m=u&1023;double v=e?ldexp(1+m/1024.0,(int)e-15):ldexp(m/1024.0,-14);
    return u>>15?-v:v;
}
static double bf16(uint16_t u) {uint32_t v=(uint32_t)u<<16;float f;memcpy(&f,&v,4);return f;}
static lie_glm53_gpu_buffer *alloc(size_t n,const void *p) {
    lie_glm53_gpu_buffer *b=NULL;CHECK(lie_glm53_gpu_alloc(gpu,n,&b,&error)==LIE_OK);
    if(p)CHECK(lie_glm53_gpu_write(gpu,b,p,n,&error)==LIE_OK);
    return b;
}
static void near(double actual,double expected,double tolerance) {
    double delta=fabs(actual-expected);if(delta>peak)peak=delta;
    if(!isfinite(actual) || delta>tolerance) {fprintf(stderr,"actual %.17g expected %.17g delta %.9g tolerance %.9g\n",actual,expected,delta,tolerance);exit(1);}++checks;
}
static void projections(void) {
    enum {H=64,K=256,M=17};
    size_t stride=K/32*34;unsigned char *w=malloc(H*M*stride);float *x=malloc(H*K*4),*out=malloc(H*M*4);
    CHECK(w && x && out);
    for(unsigned h=0;h<H;++h)for(unsigned i=0;i<K;++i)x[h*K+i]=value(h*K+i);
    for(size_t r=0;r<H*M;++r)for(unsigned b=0;b<K/32;++b) {
        unsigned char *p=w+r*stride+b*34;p[0]=0;p[1]=0x24;
        for(unsigned j=0;j<32;++j)p[2+j]=(unsigned char)((int)((r*13+b*19+j*23)%127)-63);
    }
    lie_glm53_gpu_buffer *wb=alloc(H*M*stride,w),*xb=alloc(H*K*4,x),*ob=alloc(H*M*4,NULL);
    CHECK(lie_glm53_gpu_project_heads(gpu,ob,wb,8,K,M,H,xb,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,ob,out,H*M*4,&error)==LIE_OK);
    for(unsigned h=0;h<H;++h)for(unsigned r=0;r<M;++r) {
        double sum=0;for(unsigned j=0;j<K;++j){int q=w[(h*M+r)*stride+(j/32)*34+2+j%32];if(q>127)q-=256;sum+=q/64.0*x[h*K+j];}
        near(out[h*M+r],sum,2e-5);
    }
    float repeated[4*K];lie_glm53_gpu_buffer *repeat=alloc(sizeof(repeated),NULL);
    CHECK(lie_glm53_gpu_hc_repeat(gpu,repeat,xb,K,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,repeat,repeated,sizeof(repeated),&error)==LIE_OK);
    for(unsigned j=0;j<4*K;++j)near(repeated[j],x[j%K],0);
    free(w);free(x);free(out);
}
static void pooling(void) {
    enum {CAP=20};float keys[20][128],gates[20][128],norm[128],bias[128],tail[1024]={0};uint16_t ape[512],pooled[5*128];
    for(unsigned d=0;d<128;++d) {norm[d]=1+value(d)/5;bias[d]=value(d+77)/5;}
    for(unsigned r=0;r<20;++r)for(unsigned d=0;d<128;++d){keys[r][d]=value(r*128+d)*3;gates[r][d]=value(r*97+d)*2;}
    for(unsigned i=0;i<512;++i) {float f=value(i+21);uint32_t u;memcpy(&u,&f,4);ape[i]=(uint16_t)(u>>16);}
    lie_glm53_gpu_buffer *pb=alloc(sizeof(pooled),NULL),*tb=alloc(sizeof(tail),NULL),*kb=alloc(128*4,NULL),*gb=alloc(128*4,NULL),*nb=alloc(sizeof(norm),norm),*bb=alloc(sizeof(bias),bias),*ab=alloc(sizeof(ape),ape);
    for(unsigned pos=0;pos<17;++pos) {
        CHECK(lie_glm53_gpu_write(gpu,kb,keys[pos],128*4,&error)==LIE_OK);CHECK(lie_glm53_gpu_write(gpu,gb,gates[pos],128*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_pool(gpu,pb,tb,kb,gb,nb,bb,ab,pos,CAP,&error)==LIE_OK);
        if(pos%4==3) {
            CHECK(lie_glm53_gpu_read(gpu,pb,pooled,sizeof(pooled),&error)==LIE_OK);
            double means[4]={0},inverse[4];
            for(unsigned r=0;r<4;++r){for(unsigned d=0;d<128;++d)means[r]+=keys[pos-3+r][d];means[r]/=128;double sum=0;for(unsigned d=0;d<128;++d)sum+=pow(keys[pos-3+r][d]-means[r],2);inverse[r]=1/sqrt(sum/128+1e-6);}
            for(unsigned d=0;d<128;++d) {
                double weights[4],sum=0,result=0,maximum=-INFINITY;
                for(unsigned r=0;r<4;++r){weights[r]=gates[pos-3+r][d]+bf16(ape[r*128+d]);if(weights[r]>maximum)maximum=weights[r];}
                for(unsigned r=0;r<4;++r){weights[r]=exp(weights[r]-maximum);sum+=weights[r];}
                for(unsigned r=0;r<4;++r)result+=weights[r]/sum*((keys[pos-3+r][d]-means[r])*inverse[r]*norm[d]+bias[d]);
                near(half_decode(pooled[(pos/4)*128+d]),result,0.0011);
            }
        }
    }
    CHECK(lie_glm53_gpu_read(gpu,tb,tail,sizeof(tail),&error)==LIE_OK);
    for(unsigned r=0;r<3;++r)for(unsigned d=0;d<128;++d){near(tail[r*128+d],keys[r?12+r:16][d],0);near(tail[512+r*128+d],gates[r?12+r:16][d],0);}
    CHECK(lie_glm53_gpu_pool(gpu,pb,tb,kb,gb,nb,bb,ab,CAP,CAP,&error)==LIE_INVALID);
}
static void selection_attention(void) {
    enum {CAP=2060,ROWS=CAP/4};uint16_t *pool=calloc(ROWS*128,2),*latent=malloc(CAP*512*2),stored[CAP*512];
    float iq[32*128]={0},iw[32]={0},*low=malloc(64*512*4),*out=malloc(64*512*4);int32_t selected[2051];
    CHECK(pool && latent && low && out);iq[0]=64;iw[0]=1;
    for(unsigned row=0;row<ROWS;++row)pool[row*128]=half_encode((float)(row%17+1));
    for(unsigned row=0;row<CAP;++row)for(unsigned d=0;d<512;++d)latent[row*512+d]=half_encode(value(row*512+d));
    for(unsigned i=0;i<64*512;++i)low[i]=value(i)/8;
    lie_glm53_gpu_buffer *pb=alloc(ROWS*256,pool),*qb=alloc(sizeof(iq),iq),*wb=alloc(sizeof(iw),iw),*sb=alloc(ROWS*4,NULL),*ids=alloc(sizeof(selected),NULL),*cb=alloc(CAP*1024,latent),*lb=alloc(64*512*4,low),*ob=alloc(64*512*4,NULL);
    float row512[512];for(unsigned i=0;i<512;++i)row512[i]=value(i+909);
    lie_glm53_gpu_buffer *rowb=alloc(sizeof(row512),row512);
    CHECK(lie_glm53_gpu_store_latent(gpu,cb,rowb,CAP-1,CAP,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,cb,stored,sizeof(stored),&error)==LIE_OK);
    for(unsigned i=0;i<512;++i)CHECK(stored[(CAP-1)*512+i]==half_encode(row512[i]));
    CHECK(lie_glm53_gpu_store_latent(gpu,cb,rowb,CAP,CAP,&error)==LIE_INVALID);
    const unsigned frontiers[]={1,3,4,2048,2049,2051,2052};
    for(unsigned test=0;test<sizeof(frontiers)/sizeof(frontiers[0]);++test) {
        unsigned visible=frontiers[test];CHECK(lie_glm53_gpu_index(gpu,ids,sb,pb,qb,wb,visible,CAP,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,ids,selected,sizeof(selected),&error)==LIE_OK);
        unsigned count=visible<=2048?visible:2051;
        if(visible<=2048){for(unsigned i=0;i<visible;++i)CHECK(selected[i]==(int32_t)i);}
        else {
            unsigned order[ROWS];for(unsigned r=0;r<visible/4;++r)order[r]=r;
            /* Independent stable insertion ordering: descending score, lower row on ties. */
            for(unsigned r=1;r<visible/4;++r){unsigned key=order[r],j=r;while(j && half_decode(pool[order[j-1]*128])<half_decode(pool[key*128])){order[j]=order[j-1];--j;}order[j]=key;}
            for(unsigned i=0;i<2048;++i)CHECK(selected[i]==(int32_t)(order[i/4]*4+i%4));
            for(unsigned i=0;i<3;++i)CHECK(selected[2048+i]==(i<visible%4?(int32_t)(visible-visible%4+i):-1));
        }
        CHECK(lie_glm53_gpu_latent_attention(gpu,ob,lb,cb,ids,visible,CAP,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,ob,out,64*512*4,&error)==LIE_OK);
        for(unsigned h=0;h<64;++h) {
            double scores[2051],maximum=-INFINITY,total=0;
            for(unsigned i=0;i<count;++i){double dot=-INFINITY;if(selected[i]>=0){dot=0;for(unsigned d=0;d<512;++d)dot+=low[h*512+d]*half_decode(latent[selected[i]*512+d]);dot/=16;}scores[i]=dot;if(dot>maximum)maximum=dot;}
            for(unsigned i=0;i<count;++i){scores[i]=exp(scores[i]-maximum);total+=scores[i];}
            for(unsigned d=0;d<512;++d){double expected=0;for(unsigned i=0;i<count;++i)if(selected[i]>=0)expected+=scores[i]/total*half_decode(latent[selected[i]*512+d]);near(out[h*512+d],expected,4e-5);}
        }
    }
    for(unsigned i=0;i<2051;++i)selected[i]=-1;
    CHECK(lie_glm53_gpu_write(gpu,ids,selected,sizeof(selected),&error)==LIE_OK);
    CHECK(lie_glm53_gpu_latent_attention(gpu,ob,lb,cb,ids,2052,CAP,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,ob,out,64*512*4,&error)==LIE_OK);
    for(unsigned i=0;i<64*512;++i)near(out[i],0,0);
    free(pool);free(latent);free(low);free(out);
}
int main(void) {
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);projections();pooling();selection_attention();
    CHECK(lie_glm53_gpu_close(&gpu,&error)==LIE_OK);
    printf("{\"passed\":%zu,\"max_abs_error\":%.17g,\"original_weight_access\":false,\"model_forward\":false,\"bench\":false}\n",checks,peak);return 0;
}
