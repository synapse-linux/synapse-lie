// SPDX-License-Identifier: MIT
// Direct numerical boundary: pinned TensorFold HC-down cubin versus selected
// native tiled HC-down on the same GPU/input bytes. Synthetic operands only.
#include "hc_tiled.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
// Pinned row-1 and row-5 cubins are distinct Triton M specializations.
// The requested N=320/no-inject or N=324/inject must also match each cubin.
constexpr unsigned D=2560,S=4,K=D*S,KG=K/32,SK=32;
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
template<typename T> bool equal(const std::vector<T> &native,const std::vector<T> &original,
    const char *name,unsigned rows) {
    for(size_t i=0;i<native.size();++i)if(native[i]!=original[i]) {
        std::fprintf(stderr,"rows=%u %s first mismatch at %zu: native=0x%llx original=0x%llx\n",
            rows,name,i,(unsigned long long)native[i],(unsigned long long)original[i]);
        for(size_t j=0;j<16 && j<native.size();++j)
            std::fprintf(stderr,"  %zu: 0x%llx 0x%llx\n",j,
                (unsigned long long)native[j],(unsigned long long)original[j]);
        return false;
    }
    return true;
}
lie_cuda_span span(void *p,size_t bytes) {return {p,bytes};}
template<bool INJECT> int one(CUfunction original,unsigned rows,const char *mode) {
    constexpr unsigned N=320+(INJECT?S:0);
    std::vector<uint16_t> h((size_t)rows*K),scale_bits(KG*N),bias_bits(KG*N);
    std::vector<float> pss((size_t)rows*(D/256)*S),scale(K);
    std::vector<uint32_t> words((size_t)((N+63)/64)*KG*64*4);
    const uint16_t hvalues[]={0x3d80,0x3e80,0x3f00,0x3f80,0xbe00,0xbf00};
    for(size_t i=0;i<h.size();++i)h[i]=hvalues[(i*17+i/31)%6];
    for(size_t i=0;i<pss.size();++i)pss[i]=0.25f+(float)(i%13)*0.125f;
    for(size_t i=0;i<scale.size();++i)scale[i]=0.75f+(float)(i%9)*0.03125f;
    uint32_t seed=0x936ac12du;
    for(auto &word:words) {seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;word=seed;}
    for(size_t i=0;i<scale_bits.size();++i) {
        scale_bits[i]=std::strcmp(mode,"bias-only")?((i%7)?0x3a80:0x3b00):0;
        bias_bits[i]=std::strcmp(mode,"dot-only")?((i%11)?0xb900:0x3900):0;
    }
    std::vector<uint16_t> normed((size_t)rows*K,0x7fc0);
    std::vector<uint32_t> partial((size_t)SK*rows*N,0x7fc00000u);
    auto *dh=device(h,"H");auto *dp=device(pss,"PSS");auto *ds=device(scale,"SCALE");
    auto *dw=device(words,"WORDS");auto *dsc=device(scale_bits,"SCALES");auto *db=device(bias_bits,"BIASES");
    auto *dn=device(normed,"NORMED");auto *do_=device(partial,"PARTIAL");
    runtime(cudaDeviceSynchronize(),"complete setup copies");
    cudaStream_t stream;runtime(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    lie_cuda_hc_args a={};a.abi_version=LIE_CUDA_HC_ABI;a.struct_bytes=sizeof(a);
    a.rows=rows;a.dims=D;a.streams=S;a.low=320;a.has_inject=INJECT;a.prefill=0;
    a.epsilon=1e-6f;a.stream=stream;a.weight_layout=LIE_HC_WEIGHT_TILED;
    a.buffers[LIE_HC_H]=span(dh,h.size()*sizeof(h[0]));
    a.buffers[LIE_HC_PSS]=span(dp,pss.size()*sizeof(pss[0]));
    a.buffers[LIE_HC_SCALE]=span(ds,scale.size()*sizeof(scale[0]));
    a.buffers[LIE_HC_NORMED]=span(dn,normed.size()*sizeof(normed[0]));
    a.buffers[LIE_HC_DOWN_WORDS]=span(dw,words.size()*sizeof(words[0]));
    a.buffers[LIE_HC_DOWN_SCALES]=span(dsc,scale_bits.size()*sizeof(scale_bits[0]));
    a.buffers[LIE_HC_DOWN_BIASES]=span(db,bias_bits.size()*sizeof(bias_bits[0]));
    a.buffers[LIE_HC_DOWN]=span(do_,partial.size()*sizeof(partial[0]));
    lie_hc_tiled::down<false,INJECT><<<dim3(1,(N+63)/64,SK),128,0,stream>>>(a,nullptr);
    runtime(cudaGetLastError(),"native launch");runtime(cudaStreamSynchronize(stream),"native completion");
    auto native_normed=download(dn,normed.size());auto native_partial=download(do_,partial.size());
    void *none=nullptr,*out=nullptr;unsigned count=rows;float eps=a.epsilon;
    void *args[]={&dh,&dp,&ds,&dn,&dw,&dsc,&db,&out,&do_,&count,&eps,&none,&none};
    std::vector<uint16_t> original_normed;
    std::vector<uint32_t> original_partial,previous_partial;
    bool stable=true;
    for(unsigned repetition=0;repetition<3;++repetition) {
        runtime(cudaMemcpyAsync(dn,normed.data(),normed.size()*sizeof(normed[0]),
            cudaMemcpyHostToDevice,stream),"reset NORMED on original stream");
        runtime(cudaMemcpyAsync(do_,partial.data(),partial.size()*sizeof(partial[0]),
            cudaMemcpyHostToDevice,stream),"reset PARTIAL on original stream");
        driver(cuLaunchKernel(original,1,(N+63)/64,SK,128,1,1,12800,(CUstream)stream,args,nullptr),"original launch");
        runtime(cudaStreamSynchronize(stream),"original completion");
        original_normed=download(dn,normed.size());original_partial=download(do_,partial.size());
        unsigned zero=0;for(uint32_t bit:original_partial)zero+=(bit==0);
        std::fprintf(stderr,"mode=%s rows=%u original repetition=%u zero_partials=%u\n",
            mode,rows,repetition,zero);
        if(repetition)stable &= equal(previous_partial,original_partial,"original repeat F32 bits",rows);
        previous_partial=original_partial;
    }
    bool ok=equal(native_normed,original_normed,"NORMED BF16",rows) &&
        equal(native_partial,original_partial,"PARTIAL F32 bits",rows);
    ok &= stable;
    std::printf("n=%u mode=%s rows=%u normed=%zu partial=%zu exact=%s\n",N,mode,rows,normed.size(),partial.size(),ok?"true":"false");
    runtime(cudaStreamDestroy(stream),"destroy stream");
    runtime(cudaFree(dh),"free H");runtime(cudaFree(dp),"free PSS");runtime(cudaFree(ds),"free SCALE");
    runtime(cudaFree(dw),"free WORDS");runtime(cudaFree(dsc),"free SCALES");runtime(cudaFree(db),"free BIASES");
    runtime(cudaFree(dn),"free NORMED");runtime(cudaFree(do_),"free PARTIAL");
    return ok?0:1;
}
}
CUfunction load_original(const char *path,CUmodule *module,std::string *image) {
    std::ifstream source(path,std::ios::binary);
    if(!source) {std::perror(path);std::exit(2);}
    *image=std::string(std::istreambuf_iterator<char>{source},{});
    if(image->empty()) {std::fprintf(stderr,"Pinned HC-down cubin is empty: %s\n",path);std::exit(2);}
    driver(cuModuleLoadDataEx(module,image->data(),0,nullptr,nullptr),"load pinned cubin");
    CUfunction original;
    driver(cuModuleGetFunction(&original,*module,"_qmm_hcdown"),"lookup pinned HC down");
    return original;
}
int main(int argc,char **argv) {
    if(argc!=4 || (std::strcmp(argv[1],"320") && std::strcmp(argv[1],"324"))) {
        std::fprintf(stderr,"Usage: %s 320|324 PINNED_ROW1_CUBIN PINNED_ROW5_CUBIN\n",argv[0]);return 2;
    }
    runtime(cudaFree(nullptr),"CUDA context");driver(cuInit(0),"driver init");
    CUmodule module1,module5;std::string image1,image5;
    CUfunction original1=load_original(argv[2],&module1,&image1);
    CUfunction original5=load_original(argv[3],&module5,&image5);
    int result=0;
    for(const char *mode:{"bias-only","dot-only","combined"}) {
        if(!std::strcmp(argv[1],"324")) {
            result|=one<true>(original1,1,mode);
            result|=one<true>(original5,5,mode);
        } else {
            result|=one<false>(original1,1,mode);
            result|=one<false>(original5,5,mode);
        }
    }
    driver(cuModuleUnload(module1),"unload pinned row-1 cubin");
    driver(cuModuleUnload(module5),"unload pinned row-5 cubin");
    return result;
}
