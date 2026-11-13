/* SPDX-License-Identifier: MIT */
/* The SDK declarations,enum values and host syntax check are pinned in R1030.
 * This file is linked/exported only by the private reference client. Enum/status
 * arguments are four bytes in the qualified ABI. No GPU memory is read here. */
#define _GNU_SOURCE
#include "hc_blas_note.h"
#include <dlfcn.h>
#include <stdatomic.h>
#include <string.h>
_Static_assert(sizeof(void *)==8&&sizeof(int)==4,"Qualified HIPBLAS LP64 ABI");
static atomic_uint state; /* 0idle,1armed,2in-call,3returned,4retired,5arming */
static lie_qual_hc_blas_note note;
bool lie_qual_hc_blas_begin(void){
    unsigned old=atomic_load_explicit(&state,memory_order_acquire);
    if(old!=0&&old!=4)return false;
    if(!atomic_compare_exchange_strong(&state,&old,5))return false;
    memset(&note,0,sizeof(note));atomic_store_explicit(&state,1,memory_order_release);return true;
}
bool lie_qual_hc_blas_finish(lie_qual_hc_blas_note *out){
    if(!out||atomic_load_explicit(&state,memory_order_acquire)!=3)return false;
    *out=note;atomic_store_explicit(&state,4,memory_order_release);
    return out->status==0&&(out->source==1||out->source==2)&&out->m==320&&out->n==2048&&out->k==10240;
}
void lie_qual_hc_blas_cancel(void){
    unsigned old=atomic_load_explicit(&state,memory_order_acquire);
    if(old==1||old==3)(void)atomic_compare_exchange_strong(&state,&old,4);
}
static bool claim(int32_t m,int32_t n,int32_t k){
    if(m!=320||n!=2048||k!=10240)return false;
    unsigned expected=1;
    return atomic_compare_exchange_strong_explicit(&state,&expected,2,memory_order_acq_rel,memory_order_acquire);
}
typedef int32_t (*ex_fn)(void *,int32_t,int32_t,int32_t,int32_t,int32_t,
    const void *,const void *,int32_t,int32_t,const void *,int32_t,int32_t,
    const void *,void *,int32_t,int32_t,int32_t,int32_t);
typedef int32_t (*sg_fn)(void *,int32_t,int32_t,int32_t,int32_t,int32_t,
    const float *,const float *,int32_t,const float *,int32_t,const float *,float *,int32_t);
_Static_assert(sizeof(ex_fn)==sizeof(void *)&&sizeof(sg_fn)==sizeof(void *),"POSIX function pointers");
int32_t hipblasGemmEx(void *handle,int32_t ta,int32_t tb,int32_t m,int32_t n,int32_t k,
    const void *alpha,const void *a,int32_t at,int32_t lda,const void *b,int32_t bt,int32_t ldb,
    const void *beta,void *c,int32_t ct,int32_t ldc,int32_t compute,int32_t algo){
    void *symbol=dlsym(RTLD_NEXT,"hipblasGemmEx");ex_fn real=NULL;memcpy(&real,&symbol,sizeof(real));
    bool selected=claim(m,n,k);
    if(selected)note=(lie_qual_hc_blas_note){.source=1,.trans_a=ta,.trans_b=tb,.m=m,.n=n,.k=k,
        .a_type=at,.b_type=bt,.c_type=ct,.lda=lda,.ldb=ldb,.ldc=ldc,.compute_type=compute,.algorithm=algo};
    int32_t rc=real?real(handle,ta,tb,m,n,k,alpha,a,at,lda,b,bt,ldb,beta,c,ct,ldc,compute,algo):1;
    if(selected){note.status=rc;atomic_store_explicit(&state,3,memory_order_release);}return rc;
}
int32_t hipblasSgemm(void *handle,int32_t ta,int32_t tb,int32_t m,int32_t n,int32_t k,
    const float *alpha,const float *a,int32_t lda,const float *b,int32_t ldb,const float *beta,float *c,int32_t ldc){
    void *symbol=dlsym(RTLD_NEXT,"hipblasSgemm");sg_fn real=NULL;memcpy(&real,&symbol,sizeof(real));
    bool selected=claim(m,n,k);
    /* SDK HIP_R_32F=0,HIPBLAS_COMPUTE_32F=2. Sgemm has no algorithm argument. */
    if(selected)note=(lie_qual_hc_blas_note){.source=2,.trans_a=ta,.trans_b=tb,.m=m,.n=n,.k=k,
        .a_type=0,.b_type=0,.c_type=0,.lda=lda,.ldb=ldb,.ldc=ldc,.compute_type=2,.algorithm=-1};
    int32_t rc=real?real(handle,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc):1;
    if(selected){note.status=rc;atomic_store_explicit(&state,3,memory_order_release);}return rc;
}
