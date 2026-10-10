// SPDX-License-Identifier: MIT
// Synthetic direct CUDA boundary: pinned TensorFold up/mix versus native.
#include "hc_tiled.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr unsigned D=2560,SS=4,K=320,N=D*SS,KG=K/32,DB=32;
void runtime(cudaError_t code,const char *where) {
    if(code!=cudaSuccess) {std::fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(code));std::exit(2);}
}
void driver(CUresult code,const char *where) {
    if(code==CUDA_SUCCESS)return;
    const char *name=nullptr;cuGetErrorName(code,&name);
    std::fprintf(stderr,"%s: %s\n",where,name?name:"CUDA driver error");std::exit(2);
}
template<typename T> T *device(const std::vector<T> &data,const char *where) {
    T *out=nullptr;runtime(cudaMalloc(&out,data.size()*sizeof(T)),where);
    runtime(cudaMemcpy(out,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice),where);
    return out;
}
template<typename T> std::vector<T> download(T *p,size_t count) {
    std::vector<T> out(count);
    runtime(cudaMemcpy(out.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost),"download");
    return out;
}
template<typename T> bool equal(const std::vector<T> &a,const std::vector<T> &b,
    const char *name,unsigned rows) {
    for(size_t i=0;i<a.size();++i)if(a[i]!=b[i]) {
        std::fprintf(stderr,"rows=%u %s mismatch at %zu: native/previous=0x%llx original/current=0x%llx\n",
            rows,name,i,(unsigned long long)a[i],(unsigned long long)b[i]);
        return false;
    }
    return true;
}
lie_cuda_span span(void *p,size_t bytes) {return {p,bytes};}
int one(CUfunction original,unsigned rows) {
    std::vector<uint16_t> act((size_t)rows*K),normed((size_t)rows*N),
        scales(KG*N),biases(KG*N);
    std::vector<float> xs((size_t)rows*KG);
    std::vector<uint32_t> words((size_t)(N/64)*KG*64*4);
    const uint16_t values[]={0x3d80,0x3e80,0x3f00,0x3f80,0xbe00,0xbf00};
    for(size_t i=0;i<act.size();++i)act[i]=values[(i*13+i/17)%6];
    for(size_t i=0;i<normed.size();++i)normed[i]=values[(i*19+i/29)%6];
    for(size_t i=0;i<xs.size();++i)xs[i]=0.125f+(float)((i*7)%17)*0.0625f;
    uint32_t seed=0x1ca57123u;
    for(auto &word:words) {seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;word=seed;}
    for(size_t i=0;i<scales.size();++i) {
        scales[i]=(i%7)?0x3a80:0x3b00;
        biases[i]=(i%11)?0xb900:0x3900;
    }
    std::vector<uint16_t> mixed((size_t)rows*D,0x7fc0);
    std::vector<uint32_t> sums((size_t)rows*(D/32),0x7fc00000u);
    auto *da=device(act,"ACT");auto *dx=device(xs,"ACT SUMS");auto *dw=device(words,"WORDS");
    auto *ds=device(scales,"SCALES");auto *db=device(biases,"BIASES");
    auto *dn=device(normed,"NORMED");auto *dm=device(mixed,"MIXED");auto *dy=device(sums,"MIX SUMS");
    runtime(cudaDeviceSynchronize(),"complete setup copies");
    cudaStream_t stream;runtime(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    lie_cuda_hc_args a={};a.abi_version=LIE_CUDA_HC_ABI;a.struct_bytes=sizeof(a);
    a.rows=rows;a.dims=D;a.streams=SS;a.low=320;a.has_inject=0;a.prefill=0;
    a.stream=stream;a.weight_layout=LIE_HC_WEIGHT_TILED;
    a.buffers[LIE_HC_ACT]=span(da,act.size()*sizeof(act[0]));
    a.buffers[LIE_HC_ACT_SUMS]=span(dx,xs.size()*sizeof(xs[0]));
    a.buffers[LIE_HC_UP_WORDS]=span(dw,words.size()*sizeof(words[0]));
    a.buffers[LIE_HC_UP_SCALES]=span(ds,scales.size()*sizeof(scales[0]));
    a.buffers[LIE_HC_UP_BIASES]=span(db,biases.size()*sizeof(biases[0]));
    a.buffers[LIE_HC_NORMED]=span(dn,normed.size()*sizeof(normed[0]));
    a.buffers[LIE_HC_MIXED]=span(dm,mixed.size()*sizeof(mixed[0]));
    a.buffers[LIE_HC_MIX_SUMS]=span(dy,sums.size()*sizeof(sums[0]));
    lie_hc_tiled::upmix<false,false><<<dim3(1,D/DB),128,0,stream>>>(a,nullptr);
    runtime(cudaGetLastError(),"native launch");runtime(cudaStreamSynchronize(stream),"native completion");
    auto native_mixed=download(dm,mixed.size());auto native_sums=download(dy,sums.size());
    void *none=nullptr;unsigned count=rows;
    void *args[]={&da,&dx,&dw,&ds,&db,&dn,&dm,&dy,&count,&none,&none};
    std::vector<uint16_t> previous_mixed;
    std::vector<uint32_t> previous_sums;
    bool stable=true;bool match=true;
    for(unsigned repetition=0;repetition<3;++repetition) {
        runtime(cudaMemcpyAsync(dm,mixed.data(),mixed.size()*sizeof(mixed[0]),
            cudaMemcpyHostToDevice,stream),"reset MIXED on original stream");
        runtime(cudaMemcpyAsync(dy,sums.data(),sums.size()*sizeof(sums[0]),
            cudaMemcpyHostToDevice,stream),"reset MIX SUMS on original stream");
        driver(cuLaunchKernel(original,1,D/DB,1,128,1,1,8192,(CUstream)stream,args,nullptr),"original launch");
        runtime(cudaStreamSynchronize(stream),"original completion");
        auto original_mixed=download(dm,mixed.size());auto original_sums=download(dy,sums.size());
        if(repetition) {
            stable &= equal(previous_mixed,original_mixed,"original repeat MIXED BF16",rows);
            stable &= equal(previous_sums,original_sums,"original repeat MIX SUMS F32",rows);
        }
        match &= equal(native_mixed,original_mixed,"MIXED BF16",rows);
        match &= equal(native_sums,original_sums,"MIX SUMS F32",rows);
        previous_mixed=std::move(original_mixed);previous_sums=std::move(original_sums);
    }
    std::printf("rows=%u mixed=%zu sums=%zu repeats=3 stable=%s exact=%s\n",rows,mixed.size(),sums.size(),stable?"true":"false",match?"true":"false");
    runtime(cudaStreamDestroy(stream),"destroy stream");
    runtime(cudaFree(da),"free ACT");runtime(cudaFree(dx),"free ACT SUMS");runtime(cudaFree(dw),"free WORDS");
    runtime(cudaFree(ds),"free SCALES");runtime(cudaFree(db),"free BIASES");runtime(cudaFree(dn),"free NORMED");
    runtime(cudaFree(dm),"free MIXED");runtime(cudaFree(dy),"free MIX SUMS");
    return stable&&match?0:1;
}
CUfunction load_original(const char *path,CUmodule *module,std::string *image) {
    std::ifstream source(path,std::ios::binary);
    if(!source) {std::perror(path);std::exit(2);}
    *image=std::string(std::istreambuf_iterator<char>{source},{});
    if(image->empty()) {std::fprintf(stderr,"Pinned HC up/mix cubin is empty: %s\n",path);std::exit(2);}
    driver(cuModuleLoadDataEx(module,image->data(),0,nullptr,nullptr),"load pinned cubin");
    CUfunction original;
    driver(cuModuleGetFunction(&original,*module,"_qmm_upmix"),"lookup pinned HC up/mix");
    return original;
}
}
int main(int argc,char **argv) {
    if(argc!=3) {std::fprintf(stderr,"Usage: %s PINNED_ROW1_CUBIN PINNED_ROW5_CUBIN\n",argv[0]);return 2;}
    runtime(cudaFree(nullptr),"CUDA context");driver(cuInit(0),"driver init");
    CUmodule module1,module5;std::string image1,image5;
    CUfunction original1=load_original(argv[1],&module1,&image1);
    CUfunction original5=load_original(argv[2],&module5,&image5);
    const int result=one(original1,1)|one(original5,5);
    driver(cuModuleUnload(module1),"unload pinned row-1 cubin");
    driver(cuModuleUnload(module5),"unload pinned row-5 cubin");
    return result;
}
