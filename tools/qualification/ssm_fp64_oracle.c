/* SPDX-License-Identifier: MIT */
#include "ssm_fp64_oracle.h"
#include "lie/gpu_resources.h"
#include "lie/gpu_transfers.h"
#include "lie/hip_qwen_activations.h"
#include <math.h>
#include <string.h>

/* Qualification-only Linux LP64 HIP module C ABI. The tiny code object is
 * compiled independently for gfx1151; no production projection is reused. */
_Static_assert(sizeof(void *) == 8 && sizeof(size_t) == 8 && sizeof(int32_t) == 4,
    "LP64 HIP/rocBLAS ABI");
extern uint32_t hipMalloc(void **, size_t);
extern uint32_t hipFree(void *);
extern uint32_t hipStreamCreateWithFlags(void **, unsigned);
extern uint32_t hipStreamDestroy(void *);
extern uint32_t hipStreamSynchronize(void *);
extern uint32_t hipMemcpyHtoDAsync(void *, const void *, size_t, void *);
extern uint32_t hipMemcpyDtoHAsync(void *, void *, size_t, void *);
extern uint32_t hipModuleLoadData(void **, const void *);
extern uint32_t hipModuleUnload(void *);
extern uint32_t hipModuleGetFunction(void **, void *, const char *);
extern uint32_t hipModuleLaunchKernel(void *, unsigned, unsigned, unsigned,
    unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
extern const unsigned char lie_qual_ssm_fp64_code[];

typedef struct {
    lie_gpu_resources *resources;
    lie_gpu_transfers *transfers;
    void *stream, *module, *dot, *convolution;
} owner;
static lie_status status(uint32_t rc) { return rc ? LIE_BACKEND_FAILED : LIE_OK; }
static lie_status allocate(void *ctx, const lie_gpu_resource_request *q,
    void **p, lie_error *e) {
    (void)ctx; (void)e;
    if (q->kind == LIE_GPU_DEVICE) return status(hipMalloc(p, q->bytes));
    if (q->kind == LIE_GPU_STREAM) return status(hipStreamCreateWithFlags(p, 1));
    return LIE_INVALID;
}
static lie_status release(void *c, lie_gpu_resource_kind k, void *p, lie_error *e) {
    (void)c; (void)e;
    if (k == LIE_GPU_DEVICE) return status(hipFree(p));
    if (k == LIE_GPU_STREAM) return status(hipStreamDestroy(p));
    return LIE_INVALID;
}
static lie_status zero(void *c, lie_gpu_resource_kind k, void *p, size_t n,
    void *s, bool asynchronous, lie_error *e) {
    (void)c; (void)k; (void)p; (void)n; (void)s; (void)asynchronous; (void)e;
    return LIE_UNSUPPORTED; /* Every output is fully overwritten by BLAS. */
}
static lie_status drain(void *c, void *s, lie_error *e) {
    (void)c; (void)e; return status(hipStreamSynchronize(s));
}
static lie_status copy(void *c, void *dst, const void *src, size_t n,
    lie_gpu_transfer_direction d, void *s, lie_error *e) {
    (void)c; (void)e;
    return status(d == LIE_GPU_UPLOAD ? hipMemcpyHtoDAsync(dst, src, n, s) :
        hipMemcpyDtoHAsync(dst, (void *)src, n, s));
}
static bool take(owner *o, lie_gpu_resource_kind k, size_t n, unsigned order, void **p) {
    lie_gpu_resource_request q = {.kind=k, .bytes=n, .release_order=order};
    return lie_gpu_resources_take(o->resources, &q, p, NULL) == LIE_OK;
}
static bool open_owner(owner *o) {
    lie_gpu_resource_operations ro = {.allocate=allocate, .zero=zero, .release=release, .drain=drain};
    lie_gpu_resource_options opt = {.abi_version=LIE_GPU_RESOURCES_ABI,
        .struct_bytes=sizeof(opt), .metadata_budget=65536, .device_budget=512u*1024*1024};
    lie_gpu_transfer_operations to = {.copy=copy, .drain=drain};
    lie_gpu_transfer_options tp = {.abi_version=LIE_GPU_TRANSFERS_ABI,
        .struct_bytes=sizeof(tp), .staging_budget=4u*1024*1024};
    return lie_gpu_resources_open(0, NULL, &ro, &opt, &o->resources, NULL)==LIE_OK &&
        take(o, LIE_GPU_STREAM, 0, 3, &o->stream) &&
        lie_gpu_resources_bind_stream(o->resources, o->stream, NULL)==LIE_OK &&
        hipModuleLoadData(&o->module,lie_qual_ssm_fp64_code)==0 &&
        hipModuleGetFunction(&o->dot,o->module,"lie_qual_ssm_dot_fp64")==0 &&
        hipModuleGetFunction(&o->convolution,o->module,"lie_qual_ssm_conv_fp64")==0 &&
        lie_gpu_transfers_open(o->stream, &to, &tp, &o->transfers, NULL)==LIE_OK;
}
static bool close_owner(owner *o) {
    /* Direct module/activation calls are outside transfer pending tracking.
     * Always concretely synchronize before releasing any buffer or stream.
     * Failure retains owned storage/handles; caller must retire the process,
     * without freeing borrowed host operands or attempting more arithmetic. */
    if (o->stream && hipStreamSynchronize(o->stream)) return false;
    if (o->resources && lie_gpu_resources_prepare_close(o->resources, NULL)!=LIE_OK) return false;
    if (o->transfers && lie_gpu_transfers_close(&o->transfers, NULL)!=LIE_OK) return false;
    if (o->module && hipModuleUnload(o->module)) return false;
    o->module=NULL;
    return !o->resources || lie_gpu_resources_close(&o->resources, NULL)==LIE_OK;
}
static bool upload(owner *o, void *dst, const void *src, size_t n) {
    return lie_gpu_transfers_copy(o->transfers, dst, src, n, LIE_GPU_UPLOAD, NULL)==LIE_OK;
}
static bool readback(owner *o, void *dst, const void *src, size_t n) {
    void *staged=NULL;
    if (lie_gpu_transfers_stage(o->transfers, n, &staged, NULL)!=LIE_OK ||
        lie_gpu_transfers_copy(o->transfers, staged, src, n, LIE_GPU_READBACK, NULL)!=LIE_OK ||
        lie_gpu_transfers_drain(o->transfers, NULL)!=LIE_OK) return false;
    memcpy(dst, staged, n);
    return lie_gpu_transfers_release(o->transfers, staged, NULL)==LIE_OK;
}
static bool finite_d(const double *a, size_t n) {
    for (size_t i=0; i<n; ++i) if (!isfinite(a[i])) return false;
    return true;
}
bool lie_qual_ssm_fp64(const double *w, const double *x, const double *coeff,
    uint32_t m, uint32_t k, uint32_t c, double *raw, double *pre, float *act) {
    if (!w || !x || !coeff || !raw || !pre || !act || !m || !k || !c ||
        m>16384 || k>2560 || c>m || c>10240 ||
        !finite_d(w,(size_t)m*k) || !finite_d(x,4u*k) || !finite_d(coeff,4u*c)) return false;
#ifdef LIE_QUAL_SSM_ORACLE_HOST_FIXTURE
    /* This build can never process original operands or model dimensions. */
    if (m!=3 || k!=5 || c!=3) return false;
#endif
    owner o={0};
    void *dw=NULL, *dx=NULL, *dy=NULL, *dc=NULL, *sum=NULL, *da=NULL;
    size_t wb=(size_t)m*k*sizeof(double), xb=4u*k*sizeof(double);
    size_t yb=4u*m*sizeof(double), cb=(size_t)c*sizeof(double);
    bool ok=open_owner(&o) && take(&o,LIE_GPU_DEVICE,wb,0,&dw) &&
        take(&o,LIE_GPU_DEVICE,xb,0,&dx) && take(&o,LIE_GPU_DEVICE,yb,0,&dy) &&
        take(&o,LIE_GPU_DEVICE,4*cb,0,&dc) && take(&o,LIE_GPU_DEVICE,cb,0,&sum) &&
        take(&o,LIE_GPU_DEVICE,c*sizeof(float),0,&da) &&
        upload(&o,dw,w,wb) && upload(&o,dx,x,xb) && upload(&o,dc,coeff,4*cb);
    void *dot_args[]={&dw,&dx,&dy,&m,&k};
    void *conv_args[]={&dy,&dc,&sum,&m,&c};
    if (ok) ok=hipModuleLaunchKernel(o.dot,(4*m+255)/256,1,1,256,1,1,0,o.stream,dot_args,NULL)==0;
    if (ok) ok=hipModuleLaunchKernel(o.convolution,(c+255)/256,1,1,256,1,1,0,o.stream,conv_args,NULL)==0;
    if (ok) ok=readback(&o,raw,dy,yb) && readback(&o,pre,sum,cb) &&
        finite_d(raw,4u*m) && finite_d(pre,c);
    /* A representation cast, not a host convolution/activation. act remains
     * borrowed by the queue until the final concrete synchronization. */
    if (ok) for (uint32_t i=0; i<c; ++i) { act[i]=(float)pre[i]; if (!isfinite(act[i])) ok=false; }
    if (ok) ok=upload(&o,da,act,c*sizeof(float)) &&
        lie_hip_qwen_silu_scale(da,1,c,o.stream) && readback(&o,act,da,c*sizeof(float));
    if (ok) for (uint32_t i=0; i<c; ++i) if (!isfinite(act[i])) ok=false;
    bool closed=close_owner(&o);
    return ok && closed;
}
bool lie_qual_ssm_fp64_fixture(void) {
    const double w[]={1,2,4,8,16,-2,3,5,7,11,.5,-1,2,-4,8};
    const double x[]={1,-2,3,-4,5,2,1,-3,.5,-1,0,0,0,0,0,-1,4,-2,3,.5};
    const double coeff[]={.25/128,1./128,-1./128,-.5/128,.25/128,2./128,
        1./128,-.5/128,.5/128,2./128,.5/128,.25/128};
    const double want[]={57,34,64.5,-20,-23.5,-16,0,0,0,31,30.5,-16.5};
    const double prewant[]={86.25/128,43.375/128,-100.625/128};
    double raw[12],pre[3]; float act[3];
    if (!lie_qual_ssm_fp64(w,x,coeff,3,5,3,raw,pre,act) ||
        memcmp(raw,want,sizeof(want)) || memcmp(pre,prewant,sizeof(prewant))) return false;
    for (unsigned i=0; i<3; ++i) {
        /* CPU nonlinear expected answer is strictly synthetic. */
        double expected=prewant[i]/(1+exp(-prewant[i]));
        if (fabs((double)act[i]-expected)>2e-6) return false;
    }
    return true;
}
