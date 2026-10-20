// SPDX-License-Identifier: MIT
// Original arithmetic, synthetic operands; no model inference or benchmark.
#include "lie/hip_qwen_attention.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool b,const char* s) { if(!b) throw std::runtime_error(s); }
static void hipcheck(hipError_t e) { require(e==hipSuccess,hipGetErrorString(e)); }
struct Arena {
    std::vector<void*> allocations;
    template<class T> T* take(size_t n) {
        void* p=nullptr;hipcheck(hipMalloc(&p,n*sizeof(T)));allocations.push_back(p);return static_cast<T*>(p);
    }
    void close() {hipcheck(hipDeviceSynchronize());for(void* p:allocations)hipcheck(hipFree(p));allocations.clear();}
    ~Arena(){for(void* p:allocations)(void)hipFree(p);}
};
template<class T> static void upload(T* p,const std::vector<T>& v){hipcheck(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T> static std::vector<T> read(T* p,size_t n){std::vector<T> v(n);hipcheck(hipMemcpy(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
static size_t differences(const std::vector<uint16_t>& a,const std::vector<uint16_t>& b){require(a.size()==b.size(),"comparison span mismatch");size_t n=0;for(size_t i=0;i<a.size();++i)n+=a[i]!=b[i];return n;}

int main(int argc,char** argv) {
    if(argc==2 && std::string(argv[1])=="--build-info") {
        puts("{\"fixture\":\"mtp-cache-prepare\",\"target\":\"gfx1151\",\"model_access\":false,\"timing\":false}");return 0;
    }
    if(argc!=1)return 2;
    try {
        hipDeviceProp_t props{};hipcheck(hipGetDeviceProperties(&props,0));
        require(std::string(props.gcnArchName).starts_with("gfx1151"),"fixture requires gfx1151");
        require(props.warpSize==32,"fixture requires wave32");
        unsigned cases=0,detected=0;size_t compared=0;
        constexpr uint16_t guard=0x7b55;
        for(unsigned d:{64u,128u,256u})for(unsigned n:{1u,2u,8u,31u,32u,33u,65u}) {
            constexpr unsigned heads=24,kv=2,start=13;
            const unsigned rotary=64,stride=2*(heads+kv)*d,kstride=2*kv*d,capacity=start+n+7;
            std::vector<float> packed(size_t(n)*stride),only(size_t(n)*kstride),gamma(d);
            for(size_t i=0;i<packed.size();++i)packed[i]=float(int((i*17+i/11)%251)-125)/37.0f;
            for(unsigned i=0;i<d;++i)gamma[i]=0.7f+float((i*7)%23)/41.0f;
            for(unsigned t=0;t<n;++t)std::copy_n(packed.data()+size_t(t)*stride+2*heads*d,kstride,only.data()+size_t(t)*kstride);
            const size_t size=size_t(capacity)*kv*d;
            std::vector<uint16_t> blank(size,guard);
            Arena a;auto *p=a.take<float>(packed.size()),*v=a.take<float>(only.size()),*g=a.take<float>(d);
            auto *q=a.take<float>(size_t(n)*heads*d),*gate=a.take<float>(size_t(n)*heads*d);
            auto *k0=a.take<uint16_t>(size),*v0=a.take<uint16_t>(size),*k1=a.take<uint16_t>(size),*v1=a.take<uint16_t>(size);
            auto* pos=a.take<uint32_t>(1);upload(p,packed);upload(v,only);upload(g,gamma);
            upload(k0,blank);upload(v0,blank);hipcheck(hipMemcpy(pos,&start,sizeof(start),hipMemcpyHostToDevice));
            require(lie_hip_qwen_attention_prepare(p,stride,g,g,q,gate,k0,v0,n,heads,kv,d,rotary,pos,10000.0f,1e-6f,nullptr,nullptr,false),"full prepare refused");
            const auto rk=read(k0,size),rv=read(v0,size);
            for(unsigned chunk:{1u,8u,9u,32u,65u})for(bool prefill:{false,true}) {
                upload(k1,blank);upload(v1,blank);
                for(unsigned offset=0;offset<n;offset+=chunk) {
                    const unsigned count=std::min(chunk,n-offset),at=start+offset;
                    hipcheck(hipMemcpy(pos,&at,sizeof(at),hipMemcpyHostToDevice));
                    require(lie_hip_qwen_attention_prepare(v+size_t(offset)*kstride,kstride,nullptr,g,nullptr,nullptr,k1,v1,count,0,kv,d,rotary,pos,10000.0f,1e-6f,nullptr,nullptr,prefill),"KV-only prepare refused");
                }
                const auto ak=read(k1,size),av=read(v1,size);
                const auto diff=differences(rk,ak)+differences(rv,av);require(diff==0,"KV-only or chunk split changed output bits");
                for(size_t i=0;i<size;++i)if(i<size_t(start)*kv*d||i>=size_t(start+n)*kv*d)require(ak[i]==guard&&av[i]==guard,"cache guard overwritten");
                // Separate scalar oracle for the no-rotation dimensions, and
                // all V elements. It does not call the device RMS helper.
                double max_error=0;
                for(unsigned t=0;t<n;++t)for(unsigned h=0;h<kv;++h) {
                    const auto* row=only.data()+size_t(t)*kstride+h*d;
                    double ss=0;for(unsigned j=0;j<d;++j)ss+=double(row[j])*row[j];
                    double scale=1.0/std::sqrt(ss/d+1e-6);
                    for(unsigned j=rotary;j<d;++j) {
                        const double expected=double(row[j])*scale*gamma[j];
                        const double actual=__half2float(std::bit_cast<__half>(ak[(size_t(start+t)*kv+h)*d+j]));
                        max_error=std::max(max_error,std::abs(actual-expected));
                        require(std::abs(actual-expected)<=0.002*std::max(1.0,std::abs(expected)),"KV norm scalar oracle mismatch");
                    }
                    for(unsigned j=0;j<d;++j) {
                        const auto expected=std::bit_cast<uint16_t>(__float2half(row[kv*d+j]));
                        require(av[(size_t(start+t)*kv+h)*d+j]==expected,"V scalar conversion mismatch");
                    }
                }
                auto corrupted=ak;corrupted[size_t(start)*kv*d]^=1;
                require(differences(rk,corrupted)==1,"checker missed deliberate corruption");++detected;
                require(read(p,packed.size())==packed&&read(v,only.size())==only&&read(g,d)==gamma,"input modified");
                ++cases;compared+=2*size;
                std::printf("{\"rows\":%u,\"dim\":%u,\"chunk\":%u,\"prefill\":%s,\"different_bits\":%zu,\"max_scalar_error\":%.9g,\"guards\":true}\n",n,d,chunk,prefill?"true":"false",diff,max_error);
            }
            // Invalid query pointers remain a refusal when query heads exist.
            require(!lie_hip_qwen_attention_prepare(p,stride,g,g,nullptr,nullptr,k0,v0,n,heads,kv,d,rotary,pos,10000.0f,1e-6f,nullptr,nullptr,false),"query null pointers accepted");
            a.close();
        }
        std::printf("{\"complete\":true,\"cases\":%u,\"compared_elements\":%zu,\"corruption_detections\":%u,\"model_access\":false,\"timing\":false}\n",cases,compared,detected);
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"MTP cache qualification failed: %s\n",e.what());return 1;}
}
