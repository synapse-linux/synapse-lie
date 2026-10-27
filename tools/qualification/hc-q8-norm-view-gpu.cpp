// SPDX-License-Identifier: MIT
// Synthetic complete HC producer/down/mix; original storage and F32 order.
#include "hc-q8-norm-view-probe.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <zlib.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#if (defined(LIE_HC_Q8_REGISTER_EVEN_QUALIFICATION) && LIE_HC_Q8_REGISTER_EVEN_QUALIFICATION) || \
    (defined(LIE_HC_VIEW_PARALLEL_QUALIFICATION) && LIE_HC_VIEW_PARALLEL_QUALIFICATION)
#define LIE_HC_NATIVE_VIEW_BOTH_ARMS 1
#else
#define LIE_HC_NATIVE_VIEW_BOTH_ARMS 0
#endif
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
#include "hc-q8-register-even-graph.h"
#include "capture-loaded-hip-code.hpp"
#include <cstdlib>
#if defined(LIE_HC_VIEW_PARALLEL_QUALIFICATION) && LIE_HC_VIEW_PARALLEL_QUALIFICATION
#include "hc-view-parallel-chain.h"
#include "hc-view-parallel-symbols.h"
#define lie_qualify_hc_q8_norm_view lie_qualify_hc_view_parallel_chain
#else
#include "hc-q8-register-even-chain.h"
#include "hc-q8-register-even-symbols.h"
#define lie_qualify_hc_q8_norm_view lie_qualify_hc_q8_register_even_chain
#endif
#endif
namespace {
constexpr size_t G=16,H=2560,D=10240,K=320;
using Bytes=std::vector<unsigned char>;
// The model reuses the normalized half arena for mixed half after down. Check
// that entire GPU allocation once, including both the rewritten prefix and the
// untouched normalized tail; do not fabricate a second slice's guard bytes.
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
constexpr bool kNativeViewBothArms=true;
constexpr std::array<unsigned,8> published={LIE_HQV_RES,LIE_HQV_NORM_HALF,
    LIE_HQV_NEXT,LIE_HQV_LOW,LIE_HQV_LOW_HALF,LIE_HQV_MIX,LIE_HQV_Q8,LIE_HQV_SCALES};
#else
constexpr bool kNativeViewBothArms=false;
constexpr std::array<unsigned,7> published={LIE_HQV_RES,LIE_HQV_NORM_HALF,
    LIE_HQV_NEXT,LIE_HQV_LOW,LIE_HQV_LOW_HALF,LIE_HQV_MIX,LIE_HQV_Q8};
#endif
constexpr size_t kArrayPairs=published.size()+1;
void record(unsigned serial,unsigned n,const char* kind,unsigned pattern=0,unsigned replay=0) {
    std::printf("{\"record\":%u,\"rows\":%u,\"kind\":\"%s\",\"full_array_pairs\":%zu,\"exact\":true,\"elided_unchanged\":true,\"inject_inplace\":true,\"shared_half_arena\":true",
        serial,n,kind,kArrayPairs);
    if(pattern)std::printf(",\"pattern\":%u,\"replay\":%u,\"nodes\":6,\"bound_functions\":%u",pattern,replay,kNativeViewBothArms?4u:5u);
    if constexpr(kNativeViewBothArms) {
        std::fputs(",\"GPU_full_array_pairs\":8,\"CPU_normalized_reconstruction_pairs\":1",stdout);
        if(pattern)std::fputs(",\"argument_bindings\":true,\"dependency_edges\":5",stdout);
    }
    std::puts("}");std::fflush(stdout);
}
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
void node_record(unsigned pattern,unsigned node,unsigned stage,const char*name,
                 const hipKernelNodeParams& p) {
    static_assert(sizeof(void*)==8&&sizeof(size_t)==8);
    constexpr unsigned count[]={12,10,9};
    constexpr unsigned widths[3][12]={{8,8,8,4,8,8,8,4,4,8,8,8},
        {8,8,8,4,4,4,4,4,8,4},{8,8,8,8,8,8,8,8,8}};
    std::printf("{\"graph_node\":%u,\"node\":%u,\"name\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%u,\"args\":[",
        pattern,node,name,p.gridDim.x,p.gridDim.y,p.gridDim.z,
        p.blockDim.x,p.blockDim.y,p.blockDim.z,p.sharedMemBytes);
    for(unsigned i=0;i<count[stage];++i) {
        std::printf("%s\"",i?",":"");
        const auto*bytes=static_cast<const unsigned char*>(p.kernelParams[i]);
        for(unsigned j=0;j<widths[stage][i];++j)std::printf("%02x",unsigned(bytes[j]));
        std::fputc('"',stdout);
    }
    std::puts("]}");
}
#endif
void require(bool b,const char* text) { if(!b)throw std::runtime_error(text); }
void hip(hipError_t e) { if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e)); }
size_t width(unsigned slot) {
    if(slot==LIE_HQV_Q8)return 1;
    if(slot==LIE_HQV_NORM_HALF||slot==LIE_HQV_LOW_HALF||slot==LIE_HQV_MIX_HALF||
       slot==LIE_HQV_DOWN_W||slot==LIE_HQV_UP_W)return 2;
    return 4;
}
std::array<size_t,LIE_HQV_COUNT> sizes(unsigned n) {
    lie_qwen_q8_stage_plan q{};require(lie_qwen_q8_stage_plan_make(n,H,&q),"Q8 geometry");
    return {n*D*4,n*H*4,n*12*4,D*4,4*D*4,n*D*4,n*D*2,n*4*4,n*12*4,
        K*D*2,D*K*2,n*K*4,n*K*2,n*H*4,n*H*2,q.bytes};
}
uint32_t rng(uint32_t& x) { x^=x<<13;x^=x>>17;x^=x<<5;return x; }
float random(uint32_t& x) {return float(int(rng(x)%65537)-32768)/65536.f;}
struct Device {
    hipStream_t stream{};hipEvent_t begin{},end{};hipGraph_t graph{};hipGraphExec_t replay{};
    std::vector<void*> owned;
    void* take(size_t bytes) { void* p=nullptr;hip(hipMalloc(&p,bytes));owned.push_back(p);return p; }
    void put(void* p,const Bytes& b) {hip(hipMemcpyAsync(p,b.data(),b.size(),hipMemcpyHostToDevice,stream));}
    Bytes get(void* p,size_t bytes) {
        Bytes b(bytes);hip(hipMemcpyAsync(b.data(),p,bytes,hipMemcpyDeviceToHost,stream));
        hip(hipStreamSynchronize(stream));return b;
    }
    void close() {
        hip(hipStreamSynchronize(stream));
        if(replay){hip(hipGraphExecDestroy(replay));replay=nullptr;}
        if(graph){hip(hipGraphDestroy(graph));graph=nullptr;}
        for(auto* p:owned)hip(hipFree(p));owned.clear();
        hip(hipEventDestroy(begin));hip(hipEventDestroy(end));hip(hipStreamDestroy(stream));
        begin=end=nullptr;stream=nullptr;
    }
    ~Device(){if(stream)hipStreamSynchronize(stream);if(replay)hipGraphExecDestroy(replay);
        if(graph)hipGraphDestroy(graph);for(auto* p:owned)hipFree(p);
        if(begin)hipEventDestroy(begin);if(end)hipEventDestroy(end);if(stream)hipStreamDestroy(stream);}
};
void write(gzFile f,const void* p,size_t bytes) {
    const auto* in=static_cast<const unsigned char*>(p);
    while(bytes){unsigned n=unsigned(std::min(size_t(16384),bytes));
        require(gzwrite(f,in,n)==int(n),"Archive write");in+=n;bytes-=n;}
}
void pair(gzFile f,unsigned record,unsigned n,unsigned slot,const Bytes& a,const Bytes& b,size_t element) {
    require(a==b,"Full published arrays differ");
    require(a.size()>=2*G*element,"Guard geometry");
    for(size_t i=0;i<G*element;++i)
        require(a[i]==0xa5&&a[a.size()-1-i]==0xa5,"Output guard changed");
    if(element==4)for(size_t i=G*4;i<a.size()-G*4;i+=4){float x;std::memcpy(&x,a.data()+i,4);require(std::isfinite(x),"Nonfinite F32 output");}
    if(element==2)for(size_t i=G*2;i<a.size()-G*2;i+=2){uint16_t x;std::memcpy(&x,a.data()+i,2);require((x&0x7c00)!=0x7c00,"Nonfinite F16 output");}
    const uint64_t header[]={record,n,slot,element,a.size()};write(f,header,sizeof(header));
    for(size_t off=0;off<a.size();off+=16384){size_t n=std::min(size_t(16384),a.size()-off);write(f,a.data()+off,n);write(f,b.data()+off,n);}
}
float f32(const unsigned char* p) {float v;std::memcpy(&v,p,4);return v;}
void store(Bytes& b,size_t at,float v){std::memcpy(b.data()+at,&v,4);}
struct Fixture {
    Device d;unsigned n;std::array<size_t,LIE_HQV_COUNT> length;
    std::array<Bytes,LIE_HQV_COUNT> input;
    std::array<std::array<void*,LIE_HQV_COUNT>,2> allocation{};
    lie_hqv_binding binding[2]{};
    Fixture(unsigned rows,unsigned pattern):n(rows),length(sizes(rows)) {
        d.owned.reserve(2*LIE_HQV_COUNT);hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));
        hip(hipEventCreate(&d.begin));hip(hipEventCreate(&d.end));
        uint32_t seed=107u+pattern*313u+n;
        for(unsigned s=0;s<LIE_HQV_COUNT;++s) {
            size_t w=width(s);input[s]=Bytes(length[s]+2*G*w,0xa5);
            if(s==LIE_HQV_RES||s==LIE_HQV_BLOCK||s==LIE_HQV_INJECT||s==LIE_HQV_GAMMA||s==LIE_HQV_NEXT_W)
                for(size_t i=G*4;i<input[s].size()-G*4;i+=4){
                    float v=random(seed);
                    if(s==LIE_HQV_GAMMA)v=1+v*.25f;
                    else if(s==LIE_HQV_NEXT_W)v*=.03125f;
                    else if(s==LIE_HQV_INJECT||s==LIE_HQV_BLOCK)v*=.125f;
                    if(pattern==1&&(s==LIE_HQV_RES||s==LIE_HQV_BLOCK))v=0;
                    if(pattern==2&&(s==LIE_HQV_RES||s==LIE_HQV_BLOCK))v*=0x1p-40f;
                    if(pattern==3&&s==LIE_HQV_GAMMA)v=random(seed)*8;
                    store(input[s],i,v);
                }
            if(s==LIE_HQV_DOWN_W||s==LIE_HQV_UP_W)
                for(size_t i=G*2;i<input[s].size()-G*2;i+=2){
                    const uint16_t v=std::bit_cast<uint16_t>(__float2half_rn(random(seed)*.015625f));
                    std::memcpy(input[s].data()+i,&v,2);
                }
        }
        for(unsigned arm=0;arm<2;++arm) {
            binding[arm].rows=n;
            for(unsigned s=0;s<LIE_HQV_COUNT;++s) {
                allocation[arm][s]=d.take(input[s].size());d.put(allocation[arm][s],input[s]);
                binding[arm].span[s]={static_cast<unsigned char*>(allocation[arm][s])+G*width(s),length[s]};
            }
            // Match the actual model: injection is consumed then replaced by
            // the next three partials. Keep allocation ownership independent.
            allocation[arm][LIE_HQV_NEXT]=allocation[arm][LIE_HQV_INJECT];
            binding[arm].span[LIE_HQV_NEXT]=binding[arm].span[LIE_HQV_INJECT];
            allocation[arm][LIE_HQV_MIX_HALF]=allocation[arm][LIE_HQV_NORM_HALF];
            binding[arm].span[LIE_HQV_MIX_HALF].data=binding[arm].span[LIE_HQV_NORM_HALF].data;
            require(lie_hqv_valid(&binding[arm]),"Valid in-place binding refused");
        }
        hip(hipStreamSynchronize(d.stream));
    }
    void reset(unsigned arm) {
        d.put(allocation[arm][LIE_HQV_RES],input[LIE_HQV_RES]);
        d.put(allocation[arm][LIE_HQV_INJECT],input[LIE_HQV_INJECT]);
    }
    void launch(unsigned arm) {require(lie_qualify_hc_q8_norm_view(&binding[arm],arm!=0,d.stream),"HC chain enqueue failed");}
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
    Bytes normalized(unsigned arm,const Bytes& residual,const Bytes& scales) {
        require(d.get(allocation[arm][LIE_HQV_NORMAL],input[LIE_HQV_NORMAL].size())==
            input[LIE_HQV_NORMAL],"Omitted F32 output was written");
        Bytes reconstructed(input[LIE_HQV_NORMAL].size(),0xa5);
        for(size_t i=0;i<size_t(n)*D;++i) {
            const size_t row=i/D,col=i%D;
            const float sc=f32(scales.data()+G*4+(row*4+col/H)*4);
            require(std::isfinite(sc)&&sc>0,"Invalid normalized view scale");
            volatile float factor=sc*f32(input[LIE_HQV_GAMMA].data()+G*4+col*4);
            volatile float value=f32(residual.data()+G*4+i*4)*factor;
            store(reconstructed,G*4+i*4,value);
        }
        return reconstructed;
    }
#endif
    std::vector<Bytes> compare(gzFile archive,unsigned record,bool retain) {
        std::vector<Bytes> values;
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
        const Bytes native_res=d.get(allocation[0][LIE_HQV_RES],input[LIE_HQV_RES].size());
        const Bytes native_scales=d.get(allocation[0][LIE_HQV_SCALES],input[LIE_HQV_SCALES].size());
        const Bytes residual=d.get(allocation[1][LIE_HQV_RES],input[LIE_HQV_RES].size());
        const Bytes scales=d.get(allocation[1][LIE_HQV_SCALES],input[LIE_HQV_SCALES].size());
        Bytes material=normalized(0,native_res,native_scales);
        Bytes reconstructed=normalized(1,residual,scales);
#else
        Bytes material=d.get(allocation[0][LIE_HQV_NORMAL],input[LIE_HQV_NORMAL].size());
        Bytes unused=d.get(allocation[1][LIE_HQV_NORMAL],input[LIE_HQV_NORMAL].size());
        require(unused==input[LIE_HQV_NORMAL],"Elided F32 output was written");
        const Bytes residual=d.get(allocation[1][LIE_HQV_RES],input[LIE_HQV_RES].size());
        const Bytes scales=d.get(allocation[1][LIE_HQV_SCALES],input[LIE_HQV_SCALES].size());
        Bytes reconstructed(material.size(),0xa5);
        for(size_t i=0;i<size_t(n)*D;++i) {
            const size_t row=i/D,col=i%D,stream=col/H;
            const float sc=f32(scales.data()+G*4+(row*4+stream)*4);
            require(std::isfinite(sc)&&sc>0,"Invalid normalized view scale");
            // Explicit F32 roundings; fixture is built without reassociation/FMA.
            volatile float factor=sc*f32(input[LIE_HQV_GAMMA].data()+G*4+col*4);
            volatile float value=f32(residual.data()+G*4+i*4)*factor;
            store(reconstructed,G*4+i*4,value);
        }
#endif
        require(material==reconstructed,"Normalized F32 reconstruction differs");
        for(unsigned slot:published) {
            Bytes a=d.get(allocation[0][slot],input[slot].size()),b=d.get(allocation[1][slot],input[slot].size());
            if(a!=b) {
                // Preserve unequal full arrays before failing; the independent
                // checker must still reject them. No tolerance or skipped role.
                const uint64_t header[]={record,n,slot,width(slot),a.size()};
                write(archive,header,sizeof(header));
                for(size_t off=0;off<a.size();off+=16384) {
                    const size_t z=std::min(size_t(16384),a.size()-off);
                    write(archive,a.data()+off,z);write(archive,b.data()+off,z);
                }
                const size_t at=std::mismatch(a.begin(),a.end(),b.begin()).first-a.begin();
                unsigned pa=0,pb=0;const size_t base=at-at%width(slot);
                std::memcpy(&pa,a.data()+base,width(slot));std::memcpy(&pb,b.data()+base,width(slot));
                std::fprintf(stderr,"Full output differs: record=%u rows=%u slot=%u byte=%zu parent=0x%08x candidate=0x%08x\n",
                    record,n,slot,at,pa,pb);
                throw std::runtime_error("Complete producer/down/mix output differs");
            }
            if(retain)pair(archive,record,n,slot,a,b,width(slot));values.push_back(std::move(a));
        }
        if(retain) {
            pair(archive,record,n,LIE_HQV_NORMAL,material,reconstructed,4);
            // Retain the actual factors for independent saved-data F32 checks.
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
            const uint64_t proof[]={record,input[LIE_HQV_GAMMA].size(),scales.size(),
                input[LIE_HQV_NEXT_W].size(),size_t(n)*D};
#else
            const uint64_t proof[]={record,input[LIE_HQV_GAMMA].size(),scales.size(),size_t(n)*D};
#endif
            write(archive,proof,sizeof(proof));write(archive,input[LIE_HQV_GAMMA].data(),input[LIE_HQV_GAMMA].size());
            write(archive,scales.data(),scales.size());
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
            write(archive,input[LIE_HQV_NEXT_W].data(),input[LIE_HQV_NEXT_W].size());
#endif
        }
        values.push_back(std::move(material));
        for(unsigned arm=0;arm<2;++arm)for(unsigned s:{LIE_HQV_BLOCK,LIE_HQV_GAMMA,LIE_HQV_NEXT_W,LIE_HQV_DOWN_W,LIE_HQV_UP_W})
            require(d.get(allocation[arm][s],input[s].size())==input[s],"Read-only operand changed");
        return values;
    }
};
}
int main(int argc,char** argv) {
    if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
#if defined(LIE_HC_VIEW_PARALLEL_QUALIFICATION) && LIE_HC_VIEW_PARALLEL_QUALIFICATION
        std::puts("{\"operator\":\"hc-view-parallel\",\"target\":\"gfx1151\",\"model_inference\":false,\"native_view_both_arms\":true,\"mixer_only_delta\":true,\"selected_register_even_producer\":true,\"inject_inplace\":true,\"shared_half_arena\":true,\"full_chain_timing\":true,\"conditioning_calls\":8,\"timed_calls\":32}");return 0;
#elif LIE_HC_NATIVE_VIEW_BOTH_ARMS
        std::puts("{\"operator\":\"hc-q8-register-even\",\"target\":\"gfx1151\",\"model_inference\":false,\"native_view_both_arms\":true,\"producer_only_delta\":true,\"inject_inplace\":true,\"shared_half_arena\":true,\"full_chain_timing\":true}");return 0;
#else
        std::puts("{\"operator\":\"hc-q8-norm-view\",\"target\":\"gfx1151\",\"model_inference\":false,\"candidate_elides_F32_materialization\":true,\"F16_down_input_retained\":true,\"inject_inplace\":true,\"shared_half_arena\":true}");return 0;
#endif
    }
    if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
    gzFile archive=nullptr;
    try {
        hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));
        require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"GPU target mismatch");
        archive=gzopen(argv[2],"wb1x");require(archive,"Archive exists or unavailable");
#if defined(LIE_HC_VIEW_PARALLEL_QUALIFICATION) && LIE_HC_VIEW_PARALLEL_QUALIFICATION
        const char *magic="LIEHVP01";
#else
        const char *magic=kNativeViewBothArms?"LIEHQE01":"LIEHQV02";
#endif
        write(archive,magic,8);
        unsigned record=0,graphs=0;
        for(unsigned n:{96u,97u,127u,128u,257u,1024u,2047u,2048u,2049u}) {
            Fixture f(n,0);
            auto bad=f.binding[0];bad.span[LIE_HQV_NORMAL].data=nullptr;
            require(!lie_qualify_hc_q8_norm_view(&bad,false,f.d.stream)&&!lie_qualify_hc_q8_norm_view(&bad,true,f.d.stream),"Malformed span enqueued");
            for(unsigned arm=0;arm<2;++arm)f.launch(arm);
            f.compare(archive,record,true);
            ::record(record++,n,"case");
            if(n==2048) {
                std::vector<Bytes> reference;
                for(unsigned trial=0;trial<8;++trial) {
                    float elapsed[2]{};
                    for(unsigned index=0;index<2;++index) {
                        unsigned arm=(trial+index)&1;f.reset(arm);
#if defined(LIE_HC_VIEW_PARALLEL_QUALIFICATION) && LIE_HC_VIEW_PARALLEL_QUALIFICATION
                        constexpr unsigned calls=32;
                        for(unsigned rep=0;rep<8;++rep)f.launch(arm);
                        hip(hipStreamSynchronize(f.d.stream));
#else
                        constexpr unsigned calls=4;
#endif
                        hip(hipEventRecord(f.d.begin,f.d.stream));
                        for(unsigned rep=0;rep<calls;++rep)f.launch(arm);
                        hip(hipEventRecord(f.d.end,f.d.stream));hip(hipEventSynchronize(f.d.end));
                        hip(hipEventElapsedTime(&elapsed[arm],f.d.begin,f.d.end));
                    }
                    const auto values=f.compare(archive,record,trial==0);
                    if(trial==0){reference=values;
                        ::record(record++,2048,"timing-reference");
                    } else require(values==reference,"Timed full arrays differ from retained reference");
                    require(std::isfinite(elapsed[0])&&std::isfinite(elapsed[1])&&elapsed[0]>0&&elapsed[1]>0,"Invalid complete-chain time");
#if defined(LIE_HC_VIEW_PARALLEL_QUALIFICATION) && LIE_HC_VIEW_PARALLEL_QUALIFICATION
                    std::printf("{\"timing_trial\":%u,\"warmup\":%s,\"first\":%u,\"calls\":32,\"conditioning_calls\":8,\"parent_ms\":%.9g,\"candidate_ms\":%.9g,\"full_array_pairs\":%zu,\"matches_retained_reference\":true}\n",trial,trial<2?"true":"false",trial&1,double(elapsed[0]),double(elapsed[1]),kArrayPairs);
#else
                    std::printf("{\"timing_trial\":%u,\"warmup\":%s,\"first\":%u,\"calls\":4,\"parent_ms\":%.9g,\"candidate_ms\":%.9g,\"full_array_pairs\":%zu,\"matches_retained_reference\":true}\n",trial,trial<2?"true":"false",trial&1,double(elapsed[0]),double(elapsed[1]),kArrayPairs);
#endif
                    std::fflush(stdout);
                }
            }
            f.d.close();
        }
        for(unsigned pattern=1;pattern<=3;++pattern) {
            Fixture f(128,pattern);hip(hipStreamBeginCapture(f.d.stream,hipStreamCaptureModeThreadLocal));
            f.launch(0);f.launch(1);hip(hipStreamEndCapture(f.d.stream,&f.d.graph));
            size_t nodes=0;hip(hipGraphGetNodes(f.d.graph,nullptr,&nodes));require(nodes==6,"Complete chain graph bindings");
            std::vector<hipGraphNode_t> graph_nodes(nodes);hip(hipGraphGetNodes(f.d.graph,graph_nodes.data(),&nodes));
            unsigned seen[2][3]{};
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
            unsigned node_ids[6]{};size_t node_index=0;
#if defined(LIE_HC_VIEW_PARALLEL_QUALIFICATION) && LIE_HC_VIEW_PARALLEL_QUALIFICATION
            const char *expected_names[2][3]={{LIE_HVP_PRODUCER_SYMBOL,LIE_HVP_DOWN_SYMBOL,LIE_HVP_NATIVE_SYMBOL},
                {LIE_HVP_PRODUCER_SYMBOL,LIE_HVP_DOWN_SYMBOL,LIE_HVP_CANDIDATE_SYMBOL}};
#else
            const char *expected_names[2][3]={{LIE_HQRE_NATIVE_SYMBOL,LIE_HQRE_DOWN_SYMBOL,LIE_HQRE_MIX_SYMBOL},
                {LIE_HQRE_CANDIDATE_SYMBOL,LIE_HQRE_DOWN_SYMBOL,LIE_HQRE_MIX_SYMBOL}};
#endif
            std::printf("{\"graph_bindings\":%u,\"rows\":128,\"arms\":[",pattern);
            for(unsigned arm=0;arm<2;++arm) {
                std::printf("%s[",arm?",":"");
                for(unsigned slot=0;slot<LIE_HQV_COUNT;++slot)
                    std::printf("%s[%llu,%llu]",slot?",":"",
                        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(f.binding[arm].span[slot].data)),
                        static_cast<unsigned long long>(f.binding[arm].span[slot].bytes));
                std::fputc(']',stdout);
            }
            std::puts("]}");
#endif
            for(auto node:graph_nodes) {
                hipGraphNodeType type;hip(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Unexpected graph node");
                hipKernelNodeParams params{};hip(hipGraphKernelNodeGetParams(node,&params));
                bool matched=false;
                for(unsigned arm=0;arm<2&&!matched;++arm)for(unsigned stage=0;stage<3;++stage) {
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
                    const char *name=hipKernelNameRefByPtr(params.func,f.d.stream);
                    require(name,"Captured HC function name unavailable");
                    const uint32_t grid[]={params.gridDim.x,params.gridDim.y,params.gridDim.z};
                    const uint32_t block[]={params.blockDim.x,params.blockDim.y,params.blockDim.z};
                    if(!seen[arm][stage]&&!std::strcmp(name,expected_names[arm][stage])&&
                       lie_hqre_graph_node(&f.binding[arm],stage,params.kernelParams,grid,block,params.sharedMemBytes)) {
                        ++seen[arm][stage];node_ids[node_index]=arm*3+stage;
                        node_record(pattern,node_ids[node_index],stage,name,params);
                        matched=true;break;
                    }
#else
                    if(!seen[arm][stage]&&params.func==lie_qualify_hc_q8_norm_view_function(arm!=0,stage)) {
                        require(params.blockDim.x==(stage==2?512u:256u)&&params.blockDim.y==1&&params.blockDim.z==1,
                            "Graph kernel block differs");
                        require(params.gridDim.x==(stage==0?128u:stage==1?5u:1u)&&
                            params.gridDim.y==(stage==0?1u:stage==1?4u:40u)&&params.gridDim.z==1,
                            "Graph kernel grid differs");
                        ++seen[arm][stage];matched=true;break;
                    }
#endif
                }
                require(matched,"Graph selected the wrong producer/down/mixer function");
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
                ++node_index;
#endif
            }
            for(const auto& arm:seen)for(auto count:arm)require(count==1,"Missing graph function");
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
            size_t edge_count=0;hip(hipGraphGetEdges(f.d.graph,nullptr,nullptr,&edge_count));
            require(edge_count==5,"Complete chain graph edge count differs");
            std::vector<hipGraphNode_t>from(edge_count),to(edge_count);
            hip(hipGraphGetEdges(f.d.graph,from.data(),to.data(),&edge_count));
            unsigned edges[5][2]{};
            for(size_t i=0;i<edge_count;++i)for(unsigned side=0;side<2;++side) {
                const auto which=side?to[i]:from[i];
                const auto it=std::find(graph_nodes.begin(),graph_nodes.end(),which);
                require(it!=graph_nodes.end(),"Graph edge refers to an unknown node");
                edges[i][side]=node_ids[it-graph_nodes.begin()];
            }
            require(lie_hqre_graph_edges(edges,edge_count),"Complete chain dependency order differs");
            for(const auto&edge:edges)std::printf("{\"graph_edge\":%u,\"from\":%u,\"to\":%u}\n",pattern,edge[0],edge[1]);
#endif
            hip(hipGraphInstantiate(&f.d.replay,f.d.graph,nullptr,nullptr,0));
            Bytes last_mix;
            for(unsigned replay=0;replay<(pattern==3?3u:1u);++replay) {
                if(replay) {
                    const float old=f32(f.input[LIE_HQV_RES].data()+G*4);
                    store(f.input[LIE_HQV_RES],G*4,old+.125f);
                }
                f.reset(0);f.reset(1);
                hip(hipGraphLaunch(f.d.replay,f.d.stream));
                const auto values=f.compare(archive,record,true);
                if(replay)require(values[5]!=last_mix,"Changed-input graph ignored its new input");
                last_mix=values[5];
                ::record(record++,128,"graph",pattern,replay);
                ++graphs;
            }
            f.d.close();
        }
        require(gzclose(archive)==Z_OK,"Archive close");archive=nullptr;
#if LIE_HC_NATIVE_VIEW_BOTH_ARMS
        const char*images=std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
        require(images&&*images,"Expected HC producer/mixer/down images missing");
        // Generic retained role filenames map to producer, mixer and down.
        // Exactly one of producer/mixer varies in the selected private mode;
        // all three complete images bind, including unchanged consumers.
        lie::qualify::capture_loaded_images(std::filesystem::path(images),true);
#endif
        std::printf("{\"complete\":true,\"records\":%u,\"graph_replays\":%u,\"array_pairs\":%zu,\"timed_full_array_pairs\":%zu,\"retired\":true,\"archive_closed\":true,\"model_inference\":false}\n",record,graphs,record*kArrayPairs,8*kArrayPairs);return 0;
    } catch(const std::exception& e) {
        if(archive)gzclose(archive);std::fprintf(stderr,"HC Q8 norm-view qualification failed: %s\n",e.what());return 1;
    }
}
