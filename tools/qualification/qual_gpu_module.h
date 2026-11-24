/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_GPU_MODULE_H
#define LIE_QUAL_GPU_MODULE_H
/* Private numerical-qualification adapter. The existing C17 core retains
 * resource/transfer accounting and retirement. No backend fallback or retry. */
#include "lie/gpu_resources.h"
#include "lie/gpu_transfers.h"
#include <string.h>
_Static_assert(sizeof(void *)==8&&sizeof(size_t)==8&&sizeof(unsigned)==4,"Linux LP64 HIP module ABI");
extern uint32_t hipMalloc(void **,size_t);
extern uint32_t hipFree(void *);
extern uint32_t hipStreamCreateWithFlags(void **,unsigned);
extern uint32_t hipStreamDestroy(void *);
extern uint32_t hipStreamSynchronize(void *);
extern uint32_t hipMemcpyHtoDAsync(void *,const void *,size_t,void *);
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
extern uint32_t hipModuleLoadData(void **,const void *);
extern uint32_t hipModuleUnload(void *);
extern uint32_t hipModuleGetFunction(void **,void *,const char *);
extern uint32_t hipModuleLaunchKernel(void *,unsigned,unsigned,unsigned,unsigned,
 unsigned,unsigned,unsigned,void *,void **,void **);
typedef struct {lie_gpu_resources *resources;lie_gpu_transfers *transfers;void *stream,*module;} qual_gpu;
static inline lie_status qg_status(uint32_t r){return r?LIE_BACKEND_FAILED:LIE_OK;}
static inline lie_status qg_allocate(void *c,const lie_gpu_resource_request *q,void **p,lie_error *e){
 (void)c;(void)e;
 if(q->kind==LIE_GPU_DEVICE)return qg_status(hipMalloc(p,q->bytes));
 if(q->kind==LIE_GPU_STREAM)return qg_status(hipStreamCreateWithFlags(p,1));
 return LIE_INVALID;
}
static inline lie_status qg_release(void *c,lie_gpu_resource_kind k,void *p,lie_error *e){
 (void)c;(void)e;
 if(k==LIE_GPU_DEVICE)return qg_status(hipFree(p));
 if(k==LIE_GPU_STREAM)return qg_status(hipStreamDestroy(p));
 return LIE_INVALID;
}
static inline lie_status qg_zero(void *c,lie_gpu_resource_kind k,void *p,size_t n,void *s,bool a,lie_error *e){
 (void)c;(void)k;(void)p;(void)n;(void)s;(void)a;(void)e;return LIE_UNSUPPORTED;
}
static inline lie_status qg_drain(void *c,void *s,lie_error *e){(void)c;(void)e;return qg_status(hipStreamSynchronize(s));}
static inline lie_status qg_copy(void *c,void *dst,const void *src,size_t n,lie_gpu_transfer_direction d,void *s,lie_error *e){
 (void)c;(void)e;return qg_status(d==LIE_GPU_UPLOAD?hipMemcpyHtoDAsync(dst,src,n,s):hipMemcpyDtoHAsync(dst,(void *)src,n,s));
}
static inline bool qg_take(qual_gpu *o,lie_gpu_resource_kind k,size_t n,unsigned order,void **p){
 lie_gpu_resource_request q={.kind=k,.bytes=n,.release_order=order};
 return lie_gpu_resources_take(o->resources,&q,p,NULL)==LIE_OK;
}
static inline bool qg_open(qual_gpu *o,const unsigned char *code){
 lie_gpu_resource_operations ro={.allocate=qg_allocate,.zero=qg_zero,.release=qg_release,.drain=qg_drain};
 lie_gpu_resource_options opt={.abi_version=LIE_GPU_RESOURCES_ABI,.struct_bytes=sizeof(opt),.metadata_budget=65536,.device_budget=256u*1024*1024};
 lie_gpu_transfer_operations to={.copy=qg_copy,.drain=qg_drain};
 lie_gpu_transfer_options tp={.abi_version=LIE_GPU_TRANSFERS_ABI,.struct_bytes=sizeof(tp),.staging_budget=128u*1024*1024};
 return lie_gpu_resources_open(0,NULL,&ro,&opt,&o->resources,NULL)==LIE_OK&&
 qg_take(o,LIE_GPU_STREAM,0,3,&o->stream)&&lie_gpu_resources_bind_stream(o->resources,o->stream,NULL)==LIE_OK&&
 hipModuleLoadData(&o->module,code)==0&&lie_gpu_transfers_open(o->stream,&to,&tp,&o->transfers,NULL)==LIE_OK;
}
static inline bool qg_buffer(qual_gpu *o,size_t n,void **p){return qg_take(o,LIE_GPU_DEVICE,n,0,p);}
static inline bool qg_upload(qual_gpu *o,void *dst,const void *src,size_t n){
 return lie_gpu_transfers_copy(o->transfers,dst,src,n,LIE_GPU_UPLOAD,NULL)==LIE_OK;
}
static inline bool qg_read(qual_gpu *o,void *dst,const void *src,size_t n){
 void *stage=NULL;
 if(lie_gpu_transfers_stage(o->transfers,n,&stage,NULL)!=LIE_OK||
 lie_gpu_transfers_copy(o->transfers,stage,src,n,LIE_GPU_READBACK,NULL)!=LIE_OK||
 lie_gpu_transfers_drain(o->transfers,NULL)!=LIE_OK)return false;
 memcpy(dst,stage,n);return lie_gpu_transfers_release(o->transfers,stage,NULL)==LIE_OK;
}
static inline bool qg_launch(qual_gpu *o,const char *name,unsigned work,void **args){
 void *fn=NULL;
 return work&&work<=UINT32_MAX-255u&&hipModuleGetFunction(&fn,o->module,name)==0&&
 hipModuleLaunchKernel(fn,(work+255)/256,1,1,256,1,1,0,o->stream,args,NULL)==0;
}
static inline bool qg_close(qual_gpu *o){
 /* Direct launches are not transfer pending flags. Force a fresh concrete
  * drain before releasing any borrower, module, allocation or stream. */
 if(o->stream&&hipStreamSynchronize(o->stream))return false;
 if(o->resources&&lie_gpu_resources_prepare_close(o->resources,NULL)!=LIE_OK)return false;
 if(o->transfers&&lie_gpu_transfers_close(&o->transfers,NULL)!=LIE_OK)return false;
 if(o->module&&hipModuleUnload(o->module))return false;
 o->module=NULL;return !o->resources||lie_gpu_resources_close(&o->resources,NULL)==LIE_OK;
}
#endif
