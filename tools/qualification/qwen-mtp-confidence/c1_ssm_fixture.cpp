// SPDX-License-Identifier: MIT
// Synthetic gfx1151 test. Both arms call the actual HC and SSM GPU entries.
#include <hip/hip_runtime_api.h>
#include "lie/hip_qwen_f16_projection.h"
#include "lie/qwen_ssm_grid.h"
#include "hc-up-panel-probe.h"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
constexpr unsigned n=2048, width=2560, channels=10240, rank=320, features=16384;
constexpr size_t guard=128, input=n*width, raw=n*features, conv=n*channels, alpha=n*96;
constexpr float sentinel=std::bit_cast<float>(0x4f125abcU);
constexpr uint16_t poison=0x7e03;

void need(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}
void check(hipError_t err) {
    if (err!=hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}
template<typename T> struct Buffer {
    T* data=nullptr;
    size_t count;
    explicit Buffer(const std::vector<T>& src):count(src.size()) {
        check(hipMalloc(reinterpret_cast<void**>(&data),bytes()));
        check(hipMemcpy(data,src.data(),bytes(),hipMemcpyHostToDevice));
    }
    Buffer(size_t size,T value):Buffer(std::vector<T>(size,value)) {}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { (void)hipFree(data); }
    size_t bytes() const { return count*sizeof(T); }
    lie_hcp_span span() const { return {data,bytes()}; }
    std::vector<T> read() const {
        std::vector<T> out(count);
        check(hipMemcpy(out.data(),data,bytes(),hipMemcpyDeviceToHost));
        return out;
    }
};

struct Output {
    Buffer<uint16_t> half{input+guard,poison};
    Buffer<float> mixed{input+guard,sentinel}, qkv{raw+guard,sentinel};
    Buffer<float> convolved{conv+guard,sentinel}, ab{alpha+guard,sentinel};
};

unsigned differences(const std::vector<uint16_t>& reference,const std::vector<uint16_t>& panel) {
    unsigned errors=0;
    for (unsigned i=0;i<n;++i)
        for (unsigned j=0;j<width;++j) {
            uint16_t v=reference[i*width+j];
            errors+=(v&0x7c00)==0x7c00 || v!=panel[lie_ssm_packed_input_offset(i,j,width)];
        }
    for (size_t i=input;i<input+guard;++i)
        errors+=reference[i]!=poison || panel[i]!=poison;
    return errors;
}

void compare(const Buffer<float>& reference,const Buffer<float>& result,size_t written) {
    const auto a=reference.read(), b=result.read();
    size_t actual=0;
    for (size_t i=0;i<a.size();++i) {
        need(std::isfinite(a[i]) &&
             std::bit_cast<uint32_t>(a[i])==std::bit_cast<uint32_t>(b[i]),"SSM output drift");
        if (i>=a.size()-guard) need(a[i]==sentinel,"SSM guard overwritten");
        actual+=a[i]!=sentinel;
    }
    need(actual==written,"SSM written extent");
}

void run() {
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop,0));
    const std::string_view arch(prop.gcnArchName);
    need(arch.substr(0,arch.find(':'))=="gfx1151" && prop.warpSize==32,"Unqualified device");
    uint32_t rng=56943192;
    auto random=[&] {
        rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
        return rng;
    };
    auto f16=[&](size_t size) {
        std::vector<uint16_t> out(size);
        for (auto& v:out) v=(random()&0x83ffU)|(8U<<10);
        return out;
    };
    auto f32=[&](size_t size,float scale,float bias) {
        std::vector<float> out(size);
        for (auto& v:out) v=(static_cast<int>(random()%401)-200)*scale+bias;
        return out;
    };
    std::vector<uint8_t> weights(features*width/32*34);
    for (size_t i=0;i<weights.size();i+=34) {
        const auto scale=(random()&0x3ffU)|(11U<<10);
        weights[i]=scale&255; weights[i+1]=scale>>8;
        for (unsigned j=2;j<34;++j) weights[i+j]=random()&255;
    }
    Buffer<uint8_t> q8(weights);
    Buffer<uint16_t> up(f16(channels*rank)), mirror(channels*rank,poison);
    Buffer<uint16_t> low(f16(n*rank)), alpha_w(f16(96*width));
    Buffer<float> residual(f32(n*channels,0.00061f,0.01f));
    Buffer<float> gamma(f32(channels,0.00014f,0.98f)), scales(f32(n*4,0.00011f,1.01f));
    Buffer<float> taps(f32(channels*4,1.f/2048,0)), history(f32(channels*3,1.f/512,0));
    Output control,candidate;
    const lie_hcp_pack pack{up.span(),mirror.span()};
    need(lie_qualify_hcp_pack(&pack,nullptr),"Weight panel");
    const auto produce=[&](Output& dst,bool packed) {
        lie_hcp_binding binding{n,LIE_HCP_DEFERRED,false,
            {up.span(),mirror.span(),low.span(),residual.span(),scales.span(),gamma.span(),
             dst.mixed.span(),dst.half.span()}};
        need(lie_qualify_hcp_submit(&binding,packed?LIE_HCP_SSM_PANEL:LIE_HCP_RESIDENT,nullptr),"HC");
    };
    const auto project=[&](Output& dst,bool packed) {
        if (packed) {
            const lie_qwen_ssm_packed_binding b{q8.data,alpha_w.data,dst.half.data,taps.data,
                history.data,dst.qkv.data,dst.convolved.data,dst.ab.data};
            need(lie_hip_qwen_f16_ssm_packed(&b,nullptr),"Packed readers");
        } else {
            need(lie_hip_qwen_f16_ssm(q8.data,dst.half.data,taps.data,history.data,
                dst.qkv.data,dst.convolved.data,n,features,width,channels,4,nullptr),"Grid4");
            need(lie_hip_qwen_unquantized_f16(alpha_w.data,dst.half.data,dst.ab.data,
                n,96,width,nullptr),"Alpha/beta");
        }
    };
    produce(control,false); project(control,false);
    produce(candidate,true); project(candidate,true);
    check(hipDeviceSynchronize());
    const auto reference=control.half.read();
    auto actual=candidate.half.read();
    need(!differences(reference,actual),"Panel layout, guard or F16 bits");
    actual[lie_ssm_packed_input_offset(131,127,width)]^=1;
    need(differences(reference,actual)==1,"Missed single-bit defect");
    const auto mixed=control.mixed.read();
    for (size_t i=0;i<input+guard;++i)
        need(std::isfinite(mixed[i]) && (mixed[i]==sentinel)==(i>=input),"Incomplete control F32");
    for (float v:candidate.mixed.read()) need(v==sentinel,"Unexpected F32 publication");
    compare(control.qkv,candidate.qkv,16515072);
    compare(control.convolved,candidate.convolved,conv);
    compare(control.ab,candidate.ab,alpha);
    std::printf(R"({"panel":%zu,"untouched_f32":%zu,"qkv":%zu,"qkv_written":16515072,"convolved":%zu,"alpha":%zu,"guard":%zu,"one_bit_detected":true})" "\n",
                input,input,raw,conv,alpha,guard);
    hipEvent_t start,mid,stop;
    check(hipEventCreate(&start)); check(hipEventCreate(&mid)); check(hipEventCreate(&stop));
    for (unsigned i=0;i<56;++i) {
        const bool packed=i%4==1 || i%4==2;
        Output& dst=packed?candidate:control;
        check(hipEventRecord(start,nullptr));
        produce(dst,packed);
        check(hipEventRecord(mid,nullptr));
        project(dst,packed);
        check(hipEventRecord(stop,nullptr));
        check(hipEventSynchronize(stop));
        float mix_ms=0,total_ms=0;
        check(hipEventElapsedTime(&mix_ms,start,mid));
        check(hipEventElapsedTime(&total_ms,start,stop));
        std::printf(R"({"index":%u,"packed":%d,"mixer_ms":%.8f,"chain_ms":%.8f})" "\n",
                    i,packed,mix_ms,total_ms);
    }
    check(hipEventDestroy(stop)); check(hipEventDestroy(mid)); check(hipEventDestroy(start));
}
}
int main(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--build-info") {
        std::puts(R"({"build_id":"g01-ssm-q2-deferred-panel-r1","synthetic":true})");
        return 0;
    }
    if (argc!=1) return 2;
    try { run(); }
    catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
    return 0;
}
