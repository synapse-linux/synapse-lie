/* SPDX-License-Identifier: MIT */
/* Private synthetic qualification: fixed-shape SGEMM, not model inference or
 * throughput measurement. HIPBLAS LP64 ABI follows the pinned SDK used by
 * hc_blas_note.c. Independent FP64 code is ssm-fp64-reference.hip. */
#define _POSIX_C_SOURCE 200809L
#include "qual_gpu_module.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

extern const unsigned char lie_qual_ssm_fp64_code[];
extern int hipblasCreate(void **);
extern int hipblasDestroy(void *);
extern int hipblasSetStream(void *,void *);
extern int hipblasGetStream(void *,void **);
extern int hipblasSetMathMode(void *,int);
extern int hipblasGetMathMode(void *,int *);
extern int hipblasGetAtomicsMode(void *,int *);
extern int hipblasGetPointerMode(void *,int *);
extern int hipblasSgemm(void *,int,int,int,int,int,const float *,const float *,
    int,const float *,int,const float *,float *,int);

static bool write_array(const char *name,const void *p,size_t bytes) {
    FILE *f=fopen(name,"wbx");
    if(!f)return false;
    bool ok=fwrite(p,1,bytes,f)==bytes;
    return fclose(f)==0&&ok;
}

/* Exact finite F32 inputs, no neural calculation on the host. */
static float value(uint32_t *seed,unsigned pattern) {
    *seed=*seed*1664525u+1013904223u;
    if(pattern==0)return (float)((int)(*seed%65u)-32)/32.0f;
    uint32_t bits=(*seed&0x807fffffu)|((119u+((*seed>>24)&7u))<<23);
    float v;memcpy(&v,&bits,sizeof(v));return v;
}

static bool dot(qual_gpu *g,void *w,void *x,void *out,unsigned m,unsigned k) {
    void *args[]={&w,&x,&out,&m,&k};
    return qg_launch(g,"lie_qual_ssm_dot_fp64",4*m,args);
}

static bool one_case(unsigned index,unsigned m,unsigned n,unsigned k,unsigned pattern) {
    size_t ak=(size_t)m*k,bk=(size_t)n*k,cn=(size_t)m*n;
    float *a=malloc(ak*sizeof(float)),*b=malloc(bk*sizeof(float));
    float *c=malloc(cn*sizeof(float));
    double *w=malloc(ak*sizeof(double)),*x=malloc(4u*k*sizeof(double));
    double *ref=malloc(4u*m*sizeof(double)),*abs_sum=malloc(4u*m*sizeof(double));
    qual_gpu g={0};void *handle=NULL,*da=NULL,*db=NULL,*dc=NULL,*dw=NULL,*dx=NULL,*dr=NULL;
    bool ok=false;char name[100];
    int atomics=-1,math=-1,pointer=-1;void *stream=NULL;
    unsigned columns[4]={0,n/3,2*n/3,n-1};
    if(!a||!b||!c||!w||!x||!ref||!abs_sum)goto done;
    uint32_t seed=0x173b258du;
    for(size_t i=0;i<ak;++i)a[i]=value(&seed,pattern);
    for(size_t i=0;i<bk;++i)b[i]=value(&seed,pattern);
    for(size_t i=0;i<ak;++i)w[i]=a[i];
    for(unsigned t=0;t<4;++t)for(unsigned j=0;j<k;++j)x[(size_t)t*k+j]=b[(size_t)columns[t]*k+j];
    if(!qg_open(&g,lie_qual_ssm_fp64_code)||hipblasCreate(&handle)||
       hipblasSetMathMode(handle,0)||hipblasSetStream(handle,g.stream)||
       hipblasGetAtomicsMode(handle,&atomics)||hipblasGetMathMode(handle,&math)||
       hipblasGetPointerMode(handle,&pointer)||hipblasGetStream(handle,&stream)||
       stream!=g.stream||math!=0||pointer!=0)goto done;
    if(!qg_buffer(&g,ak*4,&da)||!qg_buffer(&g,bk*4,&db)||!qg_buffer(&g,cn*4,&dc)||
       !qg_buffer(&g,ak*8,&dw)||!qg_buffer(&g,4u*k*8,&dx)||!qg_buffer(&g,4u*m*8,&dr)||
       !qg_upload(&g,da,a,ak*4)||!qg_upload(&g,db,b,bk*4)||
       !qg_upload(&g,dw,w,ak*8)||!qg_upload(&g,dx,x,4u*k*8))goto done;
    /* Force a measurable mapped-runtime observation before the short fixture;
     * this bounded delay is not included in a throughput claim. */
    if(index==0)sleep(1);
    const float alpha=1.0f,beta=0.0f;
    for(unsigned repeat=0;repeat<8;++repeat) {
        /* Different poisoned initial C proves beta=0 ignores old output. */
        for(size_t i=0;i<cn;++i)c[i]=(repeat&1)?-123.0f:789.0f;
        if(!qg_upload(&g,dc,c,cn*4)||hipblasSgemm(handle,112,111,(int)m,(int)n,(int)k,
           &alpha,da,(int)k,db,(int)k,&beta,dc,(int)m)||!qg_read(&g,c,dc,cn*4))goto done;
        snprintf(name,sizeof(name),"case-%u-repeat-%u.f32",index,repeat);
        if(!write_array(name,c,cn*4))goto done;
    }
    if(!dot(&g,dw,dx,dr,m,k)||!qg_read(&g,ref,dr,4u*m*8))goto done;
    for(size_t i=0;i<ak;++i)w[i]=fabs(w[i]);
    for(size_t i=0;i<4u*k;++i)x[i]=fabs(x[i]);
    if(!qg_upload(&g,dw,w,ak*8)||!qg_upload(&g,dx,x,4u*k*8)||
       !dot(&g,dw,dx,dr,m,k)||!qg_read(&g,abs_sum,dr,4u*m*8))goto done;
    snprintf(name,sizeof(name),"case-%u-reference.f64",index);
    if(!write_array(name,ref,4u*m*8))goto done;
    snprintf(name,sizeof(name),"case-%u-absolute-sum.f64",index);
    if(!write_array(name,abs_sum,4u*m*8))goto done;
    /* Host-origin inputs may be freed only after their last transfer drains. */
    if(hipStreamSynchronize(g.stream)||hipblasDestroy(handle))goto done;
    handle=NULL;
    if(!qg_close(&g))goto done;
    g=(qual_gpu){0};
    snprintf(name,sizeof(name),"case-%u.json",index);
    FILE *f=fopen(name,"wx");
    if(!f)goto done;
    int written=fprintf(f,"{\"m\":%u,\"n\":%u,\"k\":%u,\"pattern\":%u,\"repeats\":8,"
        "\"atomics_mode\":%d,\"math_mode\":%d,\"pointer_mode\":%d,\"stream_verified\":true,"
        "\"retired\":true,\"columns\":[%u,%u,%u,%u]}\n",m,n,k,pattern,atomics,math,pointer,
        columns[0],columns[1],columns[2],columns[3]);
    ok=fclose(f)==0&&written>0;
done:
    /* On drain failure retain all borrowers until process exit, not early free. */
    if(g.stream&&hipStreamSynchronize(g.stream))return false;
    if(handle&&hipblasDestroy(handle))return false;
    if(!qg_close(&g))return false;
    free(a);free(b);free(c);free(w);free(x);free(ref);free(abs_sum);
    return ok;
}

int main(int argc,char **argv) {
    umask(0077);
    if(argc==2&&!strcmp(argv[1],"--build-info")) {
        puts("{\"kind\":\"synthetic-sgemm-repeatability\",\"model_inference\":false,\"GPU_used\":false,\"cases\":7,\"repeats\":8}");
        return 0;
    }
    if(argc!=3||strcmp(argv[1],"--run"))return 2;
    if(mkdir(argv[2],0700)||chdir(argv[2]))return 2;
    if(!one_case(0,3,4,5,0))return 1;
    unsigned index=1,ns[]={2048,464,1};
    for(unsigned p=0;p<2;++p)for(unsigned i=0;i<3;++i)
        if(!one_case(index++,320,ns[i],10240,p))return 1;
    puts("{\"completed_cases\":7,\"model_inference\":false,\"performance_claim\":false}");
    return 0;
}
