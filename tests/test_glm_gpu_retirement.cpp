// SPDX-License-Identifier: MIT
// Actual GPU context host/lifetime source, recording SDK only. No GPU kernels.
#include "glm_gpu_retirement_prefix.inc"
#include "glm_gpu_buffer_admission.inc"
#include <cassert>
#include <string>
#include <vector>
#include <iostream>
static std::vector<std::string> events;
static std::string fault,open_fault;
static bool metadata_fault;
extern "C" void *__real_calloc(std::size_t,std::size_t);
extern "C" void *__wrap_calloc(std::size_t count,std::size_t bytes) {
    return metadata_fault?nullptr:__real_calloc(count,bytes);
}
static int calls(const std::string& name) {
    int n=0;for(const auto& event:events)if(event==name)++n;return n;
}
static int event(const char *name) {events.push_back(name);return fault==name?1:0;}
const char* hipGetErrorString(int) {return "injected SDK failure";}
int hipGetDeviceProperties(hipDeviceProp_t *p,int) {p->warpSize=32;return 0;}
int hipSetDevice(int) {return open_fault=="set_device"?1:0;}
int hipStreamCreateWithFlags(hipStream_t *p,unsigned) {*p=reinterpret_cast<void*>(0x1000);return open_fault=="stream_create"?1:0;}
int hipStreamSynchronize(hipStream_t) {return event("drain");}
int hipStreamDestroy(hipStream_t) {return event("stream");}
int hipHostUnregister(void*) {return event("unregister");}
int hipFree(void*) {return event("free");}
int hipMalloc(void **p,std::size_t) {
    if(fault=="malloc")return event("malloc");
    *p=reinterpret_cast<void*>(0x3000);return event("malloc");
}
int hipMemsetAsync(void*,int,std::size_t,hipStream_t) {return event("zero");}
int hipHostRegister(void*,std::size_t,unsigned) {return event("register");}
int hipHostGetDevicePointer(void **p,void*,unsigned) {
    if(fault=="device_pointer")return event("device_pointer");
    *p=reinterpret_cast<void*>(0x4000);return event("device_pointer");
}
int hipblasCreate(hipblasHandle_t *p) {*p=reinterpret_cast<void*>(0x2000);return open_fault=="blas_create"?1:0;}
int hipblasSetStream(hipblasHandle_t,hipStream_t) {return open_fault=="blas_bind"?1:0;}
int hipblasDestroy(hipblasHandle_t) {return event("blas");}
static void populate(lie_glm53_gpu *g) {
    for(unsigned kind:{1u,0u,2u}) {
        auto *b=lie_glm53_gpu_buffer_new(g);
        assert(b);b->kind=kind;b->data=reinterpret_cast<float*>(0x3000+kind*16);
        b->host=reinterpret_cast<void*>(0x4000);lie_glm53_gpu_buffer_link(&g->buffer_registry,b);
    }
}
int main() {
    for(const char* failure:{"drain","free","unregister","blas","stream"}) {
        lie_glm53_gpu *g=nullptr;lie_error e{};
        assert(lie_glm53_gpu_open(&g,&e)==LIE_OK&&g);populate(g);
        auto *original=g;auto *registration=g->buffer_registry.head->next->next;
        events.clear();fault=failure;
        assert(lie_glm53_gpu_close(&g,&e)==LIE_BACKEND_FAILED&&g==original);
        assert(g->retirement.closing&&g->retirement.failed);
        assert(owned(g,&e)==LIE_BACKEND_FAILED);
        if(fault=="drain")assert(g->buffer_registry.head->next->next==registration&&events.size()==1);
        if(fault=="free")assert(g->buffer_registry.head->kind==0&&calls("unregister")==0);
        if(fault=="unregister")assert(g->buffer_registry.head==registration);
        if(fault=="blas")assert(!g->buffer_registry.head&&g->q8_hgemm&&calls("stream")==0);
        if(fault=="stream")assert(!g->buffer_registry.head&&!g->q8_hgemm&&g->stream);
        const auto before=events;fault.clear();
        assert(lie_glm53_gpu_close(&g,&e)==LIE_OK&&!g);
        assert(calls("drain")==(!std::string(failure).compare("drain")?2:1));
        assert(calls("free")==(!std::string(failure).compare("free")?2:1));
        assert(calls("unregister")==(!std::string(failure).compare("unregister")?2:1));
        assert(calls("blas")==(!std::string(failure).compare("blas")?2:1));
        assert(calls("stream")==(!std::string(failure).compare("stream")?2:1));
        assert(lie_glm53_gpu_close(&g,&e)==LIE_OK);
    }
    for(const char *failure:{"set_device","stream_create","blas_create","blas_bind"}) {
        lie_glm53_gpu *g=nullptr;lie_error e{};events.clear();open_fault=failure;
        assert(lie_glm53_gpu_open(&g,&e)==LIE_BACKEND_FAILED&&g&&g->failed&&events.empty());
        open_fault.clear();assert(lie_glm53_gpu_close(&g,&e)==LIE_OK&&!g);
    }
    for(const char *failure:{"", "malloc", "zero", "drain"}) {
        lie_glm53_gpu *g=nullptr;lie_error e{};
        assert(lie_glm53_gpu_open(&g,&e)==LIE_OK);
        events.clear();fault=failure;
        lie_glm53_gpu_buffer *b=nullptr;
        auto status=lie_glm53_gpu_alloc(g,1024,&b,&e);
        assert(status==(*failure?LIE_BACKEND_FAILED:LIE_OK));
        assert((b!=nullptr)==!*failure);
        assert((g->buffer_registry.head!=nullptr)!=(fault=="malloc"));
        if(g->buffer_registry.head) {
            assert(lie_glm53_gpu_buffer_registry_owned_bytes(&g->buffer_registry)==sizeof(*b));
            assert(g->buffer_registry.head->owner==g && g->buffer_registry.head->bytes==1024);
        }
        if(!*failure) {
            lie_glm53_gpu_buffer *view=nullptr;
            assert(lie_glm53_gpu_view(g,b,16,32,&view,&e)==LIE_OK);
            assert(view->kind==2 && view->data==reinterpret_cast<float*>(0x3010));
            assert(view->readonly==b->readonly && view->bytes==32);
            assert(lie_glm53_gpu_view(g,b,1020,8,&view,&e)==LIE_INVALID && !view);
        }
        fault.clear();events.clear();
        assert(lie_glm53_gpu_close(&g,&e)==LIE_OK&&!g);
        assert(calls("free")==(!std::string(failure).compare("malloc")?0:1));
    }
    for(const char *failure:{"", "register", "device_pointer"}) {
        lie_glm53_gpu *g=nullptr;lie_error e{};
        assert(lie_glm53_gpu_open(&g,&e)==LIE_OK);
        events.clear();fault=failure;
        lie_glm53_gpu_buffer *b=nullptr;
        auto status=lie_glm53_gpu_register(g,reinterpret_cast<void*>(0x5000),4096,&b,&e);
        assert(status==(*failure?LIE_BACKEND_FAILED:LIE_OK));
        assert((b!=nullptr)==!*failure);
        assert((g->buffer_registry.head!=nullptr)!=(fault=="register"));
        if(g->buffer_registry.head) {
            assert(g->buffer_registry.head->readonly && g->buffer_registry.head->kind==1);
            assert(g->buffer_registry.head->host==reinterpret_cast<void*>(0x5000));
        }
        if(!*failure) {
            lie_glm53_gpu_buffer *view=nullptr;
            assert(lie_glm53_gpu_view(g,b,16,32,&view,&e)==LIE_OK);
            assert(view->readonly && view->kind==2);
        }
        fault.clear();events.clear();
        assert(lie_glm53_gpu_close(&g,&e)==LIE_OK&&!g);
        assert(calls("unregister")==(!std::string(failure).compare("register")?0:1));
        assert(!calls("free"));
    }
    {
        lie_glm53_gpu *g=nullptr;lie_error e{};
        assert(lie_glm53_gpu_open(&g,&e)==LIE_OK);
        lie_glm53_gpu_buffer *base=nullptr;
        assert(lie_glm53_gpu_alloc(g,1024,&base,&e)==LIE_OK);
        events.clear();metadata_fault=true;
        lie_glm53_gpu_buffer *out=nullptr;
        assert(lie_glm53_gpu_alloc(g,32,&out,&e)==LIE_RESOURCE_LIMIT&&!out);
        assert(std::string(e.message)=="Cannot allocate GPU buffer handle");
        assert(lie_glm53_gpu_register(g,reinterpret_cast<void*>(0x5000),4096,&out,&e)==LIE_RESOURCE_LIMIT&&!out);
        assert(std::string(e.message)=="Cannot allocate registered GPU handle");
        assert(lie_glm53_gpu_view(g,base,0,32,&out,&e)==LIE_RESOURCE_LIMIT&&!out);
        assert(std::string(e.message)=="Cannot allocate GPU view");
        metadata_fault=false;
        assert(events.empty()&&!g->failed&&g->buffer_registry.head==base);
        assert(lie_glm53_gpu_close(&g,&e)==LIE_OK&&!g);
    }
    std::cout<<"CPU actual GLM GPU registry/retirement: five close stages, four partial constructors, seven allocation/registration cases and view guards; no GPU or numerical execution\n";
}
