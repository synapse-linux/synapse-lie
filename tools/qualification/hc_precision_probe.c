/* SPDX-License-Identifier: MIT */
#include "hc_precision_probe.h"
#include "lie/hip_qwen_matrix.h"
#include "lie/hip_qwen_activations.h"
#include <math.h>
#include <string.h>

/* Linux LP64 ABI checked against the pinned SDK declarations in R1027.
 * HIP status is four bytes; only zero (success) is interpreted. */
_Static_assert(sizeof(void *)==8&&sizeof(size_t)==8&&sizeof(uint32_t)==4,"HIP ABI");
extern uint32_t hipMalloc(void **,size_t);
extern uint32_t hipFree(void *);
extern uint32_t hipMemcpyDtoDAsync(void *,void *,size_t,void *);
extern uint32_t hipMemcpyHtoDAsync(void *,const void *,size_t,void *);
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
extern uint32_t hipStreamSynchronize(void *);

static lie_status status(uint32_t rc){return rc?LIE_BACKEND_FAILED:LIE_OK;}
static lie_status allocate(void *ctx,const lie_gpu_resource_request *q,void **p,lie_error *e){
    (void)ctx;(void)e;
    return q->kind==LIE_GPU_DEVICE?status(hipMalloc(p,q->bytes)):LIE_INVALID;
}
static lie_status zero(void *c,lie_gpu_resource_kind k,void *p,size_t n,void *s,bool a,lie_error *e){
    (void)c;(void)k;(void)p;(void)n;(void)s;(void)a;(void)e;return LIE_UNSUPPORTED;
}
static lie_status release(void *c,lie_gpu_resource_kind k,void *p,lie_error *e){
    (void)c;(void)e;return k==LIE_GPU_DEVICE?status(hipFree(p)):LIE_INVALID;
}
static lie_status drain(void *c,void *s,lie_error *e){
    (void)c;(void)e;return status(hipStreamSynchronize(s));
}
static lie_status transfer(void *c,void *dst,const void *src,size_t n,
    lie_gpu_transfer_direction d,void *s,lie_error *e){
    (void)c;(void)e;
    return status(d==LIE_GPU_UPLOAD?hipMemcpyHtoDAsync(dst,src,n,s):
        hipMemcpyDtoHAsync(dst,(void *)src,n,s));
}
static bool take(lie_qual_hcp *p,size_t bytes,void **out){
    lie_gpu_resource_request q={.kind=LIE_GPU_DEVICE,.bytes=bytes};
    return lie_gpu_resources_take(p->resources,&q,out,NULL)==LIE_OK;
}
static bool read_row(lie_qual_hcp *p,const void *src,size_t count,float **out){
    void *host=NULL;size_t bytes=count*sizeof(float);
    if(lie_gpu_transfers_stage(p->transfers,bytes,&host,NULL)!=LIE_OK||
       lie_gpu_transfers_copy(p->transfers,host,src,bytes,LIE_GPU_READBACK,NULL)!=LIE_OK||
       lie_gpu_transfers_drain(p->transfers,NULL)!=LIE_OK)return false;
    *out=host;return true;
}
bool lie_qual_hcp_equal(const float *a,const float *b,size_t n){
    if(!a||!b||!n||n>10240)return false;
    for(size_t i=0;i<n;++i)if(!isfinite(a[i])||!isfinite(b[i]))return false;
    return memcmp(a,b,n*sizeof(float))==0;
}
const char *lie_qual_hcp_filename(enum lie_qual_hcp_row r){
    static const char *const names[]={"hc-rounded-input.f32","hc-native-raw.f32",
        "hc-full-raw.f32","hc-rounded-raw.f32","hc-native-act.f32",
        "hc-full-act.f32","hc-rounded-act.f32"};
    return (unsigned)r<LIE_QUAL_HCP_ROWS?names[r]:NULL;
}
bool lie_qual_hcp_init(lie_qual_hcp *p,lie_qual_hcp_writer writer,void *ctx){
    if(!p||!writer)return false;
    *p=(lie_qual_hcp){.write=writer,.context=ctx};return true;
}
static bool gemm(lie_qual_hcp *p,uint32_t m,uint32_t k,const void *w,const void *x,float *y){
    lie_matrix_plan plan={0};
    return lie_qwen_blas_plan_make(0,m,1,k,&plan,NULL)==LIE_OK&&
        plan.variant==LIE_QWEN_BLAS_F32&&
        lie_matrix_runtime_execute(p->matrix,&plan,w,x,y,NULL)==LIE_OK;
}
static bool fixture(lie_qual_hcp *p){
    /* Explicitly synthetic asymmetric F16 weights; no CPU model arithmetic.
     * Rows [1,2,4,8,16],[-2,3,5,7,11],[.5,-1,2,-4,8]. */
    static const uint16_t weights[]={0x3c00,0x4000,0x4400,0x4800,0x4c00,
        0xc000,0x4200,0x4500,0x4700,0x4980,0x3800,0xbc00,0x4000,0xc400,0x4800};
    static const float input[]={1,-2,3,-4,5},expected[]={57,34,64.5f};
    void *wh=NULL,*w=NULL,*x=NULL,*y=NULL;float *row=NULL;
    if(!take(p,sizeof(weights),&wh)||!take(p,15*sizeof(float),&w)||
       !take(p,sizeof(input),&x)||!take(p,sizeof(expected),&y)||
       lie_gpu_transfers_copy(p->transfers,wh,weights,sizeof(weights),LIE_GPU_UPLOAD,NULL)!=LIE_OK||
       lie_gpu_transfers_copy(p->transfers,x,input,sizeof(input),LIE_GPU_UPLOAD,NULL)!=LIE_OK||
       !lie_hip_qwen_widen_half(wh,w,15,p->stream)||!gemm(p,3,5,w,x,y)||
       !read_row(p,y,3,&row)||!lie_qual_hcp_equal(row,expected,3))return false;
    p->fixture=true;
    /* Same checker must reject deliberate full-output corruption. */
    float corrupt[3];memcpy(corrupt,row,sizeof(corrupt));corrupt[1]+=1;
    p->negative=!lie_qual_hcp_equal(corrupt,expected,3);return p->negative;
}
bool lie_qual_hcp_normalized(lie_qual_hcp *p,const float *row,void *stream){
    if(!p||p->failed||p->busy||p->normalized||!row){if(p)p->failed=true;return false;}
    p->stream=stream;p->busy=true;
    lie_gpu_resource_operations ro={.allocate=allocate,.zero=zero,.release=release,.drain=drain};
    lie_gpu_resource_options opt={.abi_version=LIE_GPU_RESOURCES_ABI,.struct_bytes=sizeof(opt),
        .metadata_budget=65536,.device_budget=20u*1024*1024};
    lie_gpu_transfer_operations to={.copy=transfer,.drain=drain};
    lie_gpu_transfer_options tp={.abi_version=LIE_GPU_TRANSFERS_ABI,.struct_bytes=sizeof(tp),.staging_budget=131072};
    lie_matrix_runtime_options mo={.abi_version=LIE_MATRIX_RUNTIME_ABI,.struct_bytes=sizeof(mo),.metadata_budget=65536};
    bool ok=lie_gpu_resources_open(0,stream,&ro,&opt,&p->resources,NULL)==LIE_OK&&
        lie_gpu_transfers_open(stream,&to,&tp,&p->transfers,NULL)==LIE_OK&&
        lie_hip_qwen_matrix_open(stream,&mo,&p->matrix,NULL)==LIE_OK&&fixture(p)&&
        take(p,320u*10240*sizeof(float),&p->weights)&&take(p,10240*sizeof(float),&p->input)&&
        take(p,10240*sizeof(float),&p->rounded);
    for(unsigned i=0;ok&&i<3;++i)ok=take(p,320*sizeof(float),&p->output[i]);
    if(ok)ok=hipMemcpyDtoDAsync(p->input,(void *)row,10240*sizeof(float),stream)==0;
    p->busy=false;p->normalized=ok;if(!ok)p->failed=true;return ok;
}
static bool save(lie_qual_hcp *p,enum lie_qual_hcp_row role,const void *src,size_t n){
    float *row=NULL;
    if(!read_row(p,src,n,&row))return false;
    for(size_t i=0;i<n;++i)if(!isfinite(row[i]))return false;
    if(!p->write(p->context,role,row,n))return false;
    if(role==LIE_QUAL_HCP_NATIVE_ACT)p->native_activated=row;
    return true;
}
bool lie_qual_hcp_matrix(lie_qual_hcp *p,const void *w,const void *x,const float *y,
    size_t rows,size_t m,size_t k,void *stream,uint32_t source){
    if(!p)return true;
    if(p->failed)return false;
    if(p->submitted||rows!=2048||m!=320||k!=10240)return true;
    if(!p->normalized||p->busy||stream!=p->stream||!w||!x||!y){p->failed=true;return false;}
    p->busy=true;p->submitted=true;p->source=source;
    bool ok=lie_hip_qwen_widen_half(w,p->weights,m*k,stream)&&
        lie_hip_qwen_widen_half((const uint16_t *)x+2047*k,p->rounded,k,stream)&&
        hipMemcpyDtoDAsync(p->output[0],(void *)(y+2047*m),m*sizeof(float),stream)==0&&
        gemm(p,320,10240,p->weights,p->input,p->output[1])&&
        gemm(p,320,10240,p->weights,p->rounded,p->output[2])&&
        save(p,LIE_QUAL_HCP_INPUT,p->rounded,k);
    for(unsigned i=0;ok&&i<3;++i)
        ok=save(p,(enum lie_qual_hcp_row)(LIE_QUAL_HCP_NATIVE_RAW+i),p->output[i],m);
    for(unsigned i=0;ok&&i<3;++i)
        ok=lie_hip_qwen_silu_scale(p->output[i],.25f,m,stream)&&
            save(p,(enum lie_qual_hcp_row)(LIE_QUAL_HCP_NATIVE_ACT+i),p->output[i],m);
    p->busy=false;p->complete=ok;if(!ok)p->failed=true;return ok;
}
bool lie_qual_hcp_verify(lie_qual_hcp *p,const float *row,size_t n){
    if(!p)return true;
    bool ok=!p->failed&&!p->busy&&p->complete&&!p->verified&&n==320&&
        lie_qual_hcp_equal(row,p->native_activated,n);
    if(ok)p->verified=true;else p->failed=true;return ok;
}
bool lie_qual_hcp_retire(lie_qual_hcp *p){
    if(!p||p->busy)return false;
    /* Direct numerical enqueues occur outside the resource owner. Force a new
     * synchronization,never reuse an earlier drained flag as completion proof. */
    if(p->resources&&(drain(NULL,p->stream,NULL)!=LIE_OK||
       lie_gpu_resources_prepare_close(p->resources,NULL)!=LIE_OK)){p->failed=true;return false;}
    if(p->transfers&&lie_gpu_transfers_close(&p->transfers,NULL)!=LIE_OK){p->failed=true;return false;}
    if(p->matrix&&lie_matrix_runtime_close(&p->matrix,NULL)!=LIE_OK){p->failed=true;return false;}
    if(p->resources&&lie_gpu_resources_close(&p->resources,NULL)!=LIE_OK){p->failed=true;return false;}
    p->weights=p->input=p->rounded=NULL;memset(p->output,0,sizeof(p->output));
    p->native_activated=NULL;return true;
}
