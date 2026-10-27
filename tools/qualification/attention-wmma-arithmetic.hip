// SPDX-License-Identifier: MIT
// Isolate the arithmetic behind R473. Synthetic data only; never a model kernel.
#include "attention-fixed-shape-data.h"
#include "hc-fixture-resources.hpp"
#include "capture-loaded-hip-code.hpp"
#include "../../kernels/hip/qwen_flash/f16_math.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
using namespace lie::qwen_hip::f16_math;
constexpr unsigned Rows=16, Tokens=16, K=2560, Steps=K/16, FirstRow=256;
static_assert(std::endian::native==std::endian::little);

// Invoke precisely the production Q8 reconstruction, then export every half.
// The following kernels consume these exported operands, separating decoding
// from matrix accumulation. All lanes participate; the upper half replicates A.
__global__ __launch_bounds__(32) void OriginalDecode(const uint8_t* weights,
                                                     __half* decoded) {
    const unsigned lane=threadIdx.x, row=lane%16;
    const __half2 magic=__float2half2_rn(-1152.0f), zero=__float2half2_rn(0.0f);
    for(unsigned block=0;block<K/32;++block) {
        const auto* src=weights+(row*(K/32)+block)*34;
        uint16_t scale;__builtin_memcpy(&scale,src,2);
        const __half2 scale2=__half2half2(__builtin_bit_cast(__half,scale));
        for(unsigned c=0;c<8;++c) {
            uint32_t codes;__builtin_memcpy(&codes,src+2+c*4,4);
            __half2 lo,hi;
            CodesToHalves(codes^0x80808080U,magic,scale2,zero,lo,hi);
            if(lane<16) {
                __builtin_memcpy(decoded+row*K+block*32+c*4,&lo,4);
                __builtin_memcpy(decoded+row*K+block*32+c*4+2,&hi,4);
            }
        }
    }
}

// One identical K16 WMMA chain; retain every intermediate accumulator rather
// than attributing the full operator discrepancy to the instruction by guess.
__global__ __launch_bounds__(32) void WmmaChain(const __half* weights,
                const __half* input,float* partials) {
    const unsigned lane=threadIdx.x, sub=lane%16, half=lane/16;
    v8f acc{};
    for(unsigned step=0;step<Steps;++step) {
        v16h a,b;
        __builtin_memcpy(&a,weights+sub*K+step*16,sizeof(a));
        __builtin_memcpy(&b,input+sub*K+step*16,sizeof(b));
        acc=Wmma(a,b,acc);
        for(unsigned c=0;c<8;++c)
            partials[(step*Tokens+sub)*Rows+2*c+half]=acc[c];
    }
}

// The scalar GPU path is a diagnostic control, not a model forward or a
// replacement numerical algorithm. Keep its F32 FMA order explicit.
__global__ __launch_bounds__(256) void ScalarChain(const __half* weights,
                    const __half* input,float* result) {
    const unsigned row=threadIdx.x%Rows, token=threadIdx.x/Rows;
    float sum=0;
    for(unsigned k=0;k<K;++k)
        sum=__fmaf_rn(__half2float(weights[row*K+k]),
                     __half2float(input[token*K+k]),sum);
    result[token*Rows+row]=sum;
}

template<class T>void write(std::ofstream& f,const std::vector<T>& values) {
    f.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size()*sizeof(T)));
    require(bool(f),"Arithmetic archive write");
}

int run(const char* path) {
    require(!std::filesystem::exists(path),"Arithmetic output already exists");
    std::vector<uint8_t> weights(Rows*(K/32)*34);
    std::vector<uint16_t> input(Tokens*K);
    for(unsigned row=0;row<Rows;++row)for(unsigned block=0;block<K/32;++block) {
        auto* dst=weights.data()+(row*(K/32)+block)*34;
        const uint16_t scale=lie_aq_scale_word(0,FirstRow+row,block);
        dst[0]=uint8_t(scale);dst[1]=uint8_t(scale>>8);
        for(unsigned c=0;c<32;++c)dst[c+2]=uint8_t(lie_aq_code(0,FirstRow+row,block*32+c));
    }
    for(unsigned token=0;token<Tokens;++token)for(unsigned k=0;k<K;++k)
        input[token*K+k]=lie_aq_input_word(0,token%3,k);
    Owned own;
    try {
        hipDeviceProp_t properties{};check(hipGetDeviceProperties(&properties,0));
        require(!std::strncmp(properties.gcnArchName,"gfx1151",7)&&properties.warpSize==32,
                "Arithmetic target");
        check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
        auto* dw=own.take<uint8_t>(weights.size());
        auto* dx=own.take<uint16_t>(input.size());
        auto* decoded=own.take<__half>(Rows*K);
        auto* partials=own.take<float>(Steps*Tokens*Rows);
        auto* scalar=own.take<float>(Tokens*Rows);
        put(dw,weights);put(dx,input);
        OriginalDecode<<<1,32,0,own.stream>>>(dw,decoded);check(hipGetLastError());
        WmmaChain<<<1,32,0,own.stream>>>(decoded,reinterpret_cast<const __half*>(dx),partials);check(hipGetLastError());
        ScalarChain<<<1,256,0,own.stream>>>(decoded,reinterpret_cast<const __half*>(dx),scalar);check(hipGetLastError());
        check(hipStreamSynchronize(own.stream));
        auto host_decoded=get(reinterpret_cast<const uint16_t*>(decoded),Rows*K);
        auto host_partials=get(partials,Steps*Tokens*Rows);
        auto host_scalar=get(scalar,Tokens*Rows);
        require(unchanged(dw,weights)&&unchanged(dx,input),"Arithmetic original inputs changed");
        lie::qualify::capture_loaded_images(std::filesystem::current_path(),
            lie::qualify::LoadedImageScope::native_only);
        const bool closed=own.close();
        own.buffers.clear();own.stream=nullptr;
        require(closed,"Arithmetic resources close");
        // Include original bytes and all intermediates. The independent CPU
        // reviewer decides the controls; this exporter claims no equivalence.
        std::ofstream f(path,std::ios::binary|std::ios::out);
        require(bool(f),"Arithmetic archive open");f.write("LIEAQW01",8);
        const std::array<uint64_t,8> header={0,0,FirstRow,Rows,Tokens,K,Steps,1};
        f.write(reinterpret_cast<const char*>(header.data()),sizeof(header));
        write(f,weights);write(f,input);write(f,host_decoded);
        write(f,host_partials);write(f,host_scalar);f.close();
        require(bool(f),"Arithmetic archive close");
        std::puts("{\"diagnostic_completed\":true,\"synthetic\":true,\"model_inference\":false,\"performance_assessed\":false,\"numerical_qualification_claimed\":false,\"kernels\":3,\"WMMA_checkpoints\":160}");
        return 0;
    } catch(...) {
        if(own.stream||!own.buffers.empty())own.close();
        throw;
    }
}
}

int main(int argc,char** argv) {
    if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
        std::puts("{\"operator\":\"attention-wmma-arithmetic\",\"target\":\"gfx1151\",\"synthetic\":true,\"GPU_used\":false,\"model_inference\":false,\"kernels\":3,\"WMMA_checkpoints\":160}");
        return 0;
    }
    if(argc!=2)return 2;
    try{return run(argv[1]);}
    catch(const std::exception& e){std::fprintf(stderr,"Arithmetic diagnostic: %s\n",e.what());return 1;}
}
