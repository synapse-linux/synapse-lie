/* SPDX-License-Identifier: MIT */
/* Synthetic transport/orchestration only: fake numerical callbacks return
 * literal sentinels,never evaluate model data on CPU. Real GPU positive path
 * needs the separately admitted asymmetric GPU fixture. */
#include "hc_precision_probe.h"
#include "lie/hip_qwen_matrix.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
static unsigned allocations,frees,syncs,copies,gemms,writes,fail_copy,fail_sync,fail_free;
static bool bad_fixture,bad_write;
uint32_t hipMalloc(void **p,size_t n){*p=calloc(1,n);if(*p)++allocations;return *p?0:1;}
uint32_t hipFree(void *p){if(fail_free){--fail_free;return 1;}free(p);++frees;return 0;}
uint32_t hipStreamSynchronize(void *s){(void)s;++syncs;if(fail_sync){--fail_sync;return 1;}return 0;}
static uint32_t copy(void *a,const void *b,size_t n){++copies;if(fail_copy==copies)return 1;memcpy(a,b,n);return 0;}
uint32_t hipMemcpyDtoDAsync(void *a,void *b,size_t n,void *s){(void)s;return copy(a,b,n);}
uint32_t hipMemcpyHtoDAsync(void *a,const void *b,size_t n,void *s){(void)s;return copy(a,b,n);}
uint32_t hipMemcpyDtoHAsync(void *a,void *b,size_t n,void *s){(void)s;return copy(a,b,n);}
bool lie_hip_qwen_widen_half(const void *a,float *b,size_t n,void *s){
    (void)a;(void)s;for(size_t i=0;i<n;++i)b[i]=2;return true;
}
bool lie_hip_qwen_silu_scale(float *a,float scale,size_t n,void *s){
    (void)scale;(void)s;for(size_t i=0;i<n;++i)a[i]=9;return true;
}
lie_status lie_hip_qwen_matrix_open(void *s,const lie_matrix_runtime_options *o,lie_matrix_runtime **p,lie_error *e){
    (void)s;(void)o;(void)e;*p=malloc(1);return *p?LIE_OK:LIE_RESOURCE_LIMIT;
}
lie_status lie_matrix_runtime_execute(lie_matrix_runtime *r,const lie_matrix_plan *p,const void *w,const void *x,float *y,lie_error *e){
    (void)r;(void)w;(void)x;(void)e;assert(p->storage==0&&p->n==1);++gemms;
    if(p->m==3){assert(p->k==5);y[0]=57;y[1]=34;y[2]=bad_fixture?65:64.5f;}
    else {assert(p->m==320&&p->k==10240);for(size_t i=0;i<320;++i)y[i]=3;}
    return LIE_OK;
}
lie_status lie_matrix_runtime_close(lie_matrix_runtime **p,lie_error *e){(void)e;free(*p);*p=NULL;return LIE_OK;}
static bool writer(void *c,enum lie_qual_hcp_row r,const float *x,size_t n){
    (void)c;assert((unsigned)r==writes&&x);assert(n==(r==LIE_QUAL_HCP_INPUT?10240:320));
    ++writes;return !bad_write;
}
static void reset(void){allocations=frees=syncs=copies=gemms=writes=fail_copy=fail_sync=fail_free=0;bad_fixture=bad_write=false;}
static void input(lie_qual_hcp *p){
    static float x[10240];assert(lie_qual_hcp_init(p,writer,NULL));assert(lie_qual_hcp_normalized(p,x,NULL));
}
static bool run_matrix(lie_qual_hcp *p){
    /* Large zeroed synthetic buffers merely satisfy the real diagnostic spans. */
    void *x=calloc(2048u*10240,2);float *y=calloc(2048u*320,4);uint16_t w=0;
    assert(x&&y);bool ok=lie_qual_hcp_matrix(p,&w,x,y,2048,320,10240,NULL,30);
    free(x);free(y);return ok;
}
int main(void){
    lie_qual_hcp p={0};float row[320];for(size_t i=0;i<320;++i)row[i]=9;
    assert(!lie_qual_hcp_init(NULL,writer,NULL));assert(!lie_qual_hcp_init(&p,NULL,NULL));
    float expected[]={57,34,64.5f},wrong[]={57,34,65};
    assert(lie_qual_hcp_equal(expected,expected,3));assert(!lie_qual_hcp_equal(expected,wrong,3));
    wrong[2]=NAN;assert(!lie_qual_hcp_equal(wrong,wrong,3));
    assert(!lie_qual_hcp_equal(expected,expected,10241));
    reset();input(&p);assert(p.fixture&&p.negative);assert(run_matrix(&p));
    assert(gemms==3&&writes==7&&p.complete);
    assert(lie_qual_hcp_matrix(&p,NULL,NULL,NULL,2048,320,10240,NULL,31));assert(gemms==3);
    assert(lie_qual_hcp_verify(&p,row,320));unsigned before=syncs;
    fail_sync=1;assert(!lie_qual_hcp_retire(&p));assert(p.resources&&p.transfers&&p.matrix&&frees==0);
    assert(lie_qual_hcp_retire(&p));assert(syncs>=before+2&&allocations==frees);
    assert(lie_qual_hcp_retire(&p));
    reset();input(&p);assert(run_matrix(&p));row[7]=8;
    assert(!lie_qual_hcp_verify(&p,row,320)&&p.failed);assert(lie_qual_hcp_retire(&p));assert(allocations==frees);
    reset();bad_fixture=true;assert(lie_qual_hcp_init(&p,writer,NULL));
    assert(!lie_qual_hcp_normalized(&p,row,NULL)&&p.failed);assert(lie_qual_hcp_retire(&p));assert(allocations==frees);
    reset();input(&p);bad_write=true;assert(!run_matrix(&p)&&p.failed);
    assert(lie_qual_hcp_retire(&p));assert(allocations==frees);
    for(unsigned bad=1;bad<=3;++bad){reset();fail_copy=bad;assert(lie_qual_hcp_init(&p,writer,NULL));
        assert(!lie_qual_hcp_normalized(&p,row,NULL));assert(lie_qual_hcp_retire(&p));assert(allocations==frees);}
    reset();input(&p);fail_free=1;assert(!lie_qual_hcp_retire(&p));assert(p.resources);
    assert(lie_qual_hcp_retire(&p));assert(allocations==frees);
    reset();assert(lie_qual_hcp_init(&p,writer,NULL));assert(!run_matrix(&p)&&p.failed);
    assert(lie_qual_hcp_retire(&p));return 0;
}
