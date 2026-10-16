// SPDX-License-Identifier: MIT
// Actual GPU context host/lifetime source, recording SDK only. No GPU kernels.
#include "glm_gpu_retirement_prefix.inc"
#include <cassert>
#include <string>
#include <vector>
#include <iostream>
static std::vector<std::string> events;
static std::string fault,open_fault;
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
int hipblasCreate(hipblasHandle_t *p) {*p=reinterpret_cast<void*>(0x2000);return open_fault=="blas_create"?1:0;}
int hipblasSetStream(hipblasHandle_t,hipStream_t) {return open_fault=="blas_bind"?1:0;}
int hipblasDestroy(hipblasHandle_t) {return event("blas");}
static void populate(lie_glm53_gpu *g) {
    for(unsigned kind:{1u,0u,2u}) {
        auto *b=static_cast<lie_glm53_gpu_buffer*>(std::calloc(1,sizeof(lie_glm53_gpu_buffer)));
        assert(b);b->kind=kind;b->data=reinterpret_cast<float*>(0x3000+kind*16);
        b->host=reinterpret_cast<void*>(0x4000);b->owner=g;b->next=g->buffers;g->buffers=b;
    }
}
int main() {
    for(const char* failure:{"drain","free","unregister","blas","stream"}) {
        lie_glm53_gpu *g=nullptr;lie_error e{};
        assert(lie_glm53_gpu_open(&g,&e)==LIE_OK&&g);populate(g);
        auto *original=g;auto *registration=g->buffers->next->next;
        events.clear();fault=failure;
        assert(lie_glm53_gpu_close(&g,&e)==LIE_BACKEND_FAILED&&g==original);
        assert(g->retirement.closing&&g->retirement.failed);
        assert(owned(g,&e)==LIE_BACKEND_FAILED);
        if(fault=="drain")assert(g->buffers->next->next==registration&&events.size()==1);
        if(fault=="free")assert(g->buffers->kind==0&&calls("unregister")==0);
        if(fault=="unregister")assert(g->buffers==registration);
        if(fault=="blas")assert(!g->buffers&&g->q8_hgemm&&calls("stream")==0);
        if(fault=="stream")assert(!g->buffers&&!g->q8_hgemm&&g->stream);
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
    std::cout<<"CPU actual GLM GPU retirement: five SDK fault stages pass; no GPU or numerical execution\n";
}
