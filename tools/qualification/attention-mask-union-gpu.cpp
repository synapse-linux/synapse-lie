// SPDX-License-Identifier: MIT
// Synthetic integer-counter qualification only. No model or timing claims.
#include <hip/hip_runtime.h>
#include "attention-mask-union.h"
#include "capture-loaded-hip-code.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

static_assert(std::endian::native == std::endian::little);
static constexpr uint32_t Guard = 0x5ca17eed;
static constexpr const char *Symbol =
    "_Z31LieAttentionMaskUnionDiagnosticPKjP31lie_diag_attention_union_counts29lie_diag_attention_union_plan";
static void require(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
static void check(hipError_t code) { require(code == hipSuccess, hipGetErrorString(code)); }
static void retire(hipError_t code, bool &ok) noexcept {
    if (code != hipSuccess) { ok = false; std::fprintf(stderr,"Diagnostic resource closure: %s\n",hipGetErrorString(code)); }
}
struct Stream {
    hipStream_t value{}; bool &ok;
    explicit Stream(bool &state):ok(state) { check(hipStreamCreateWithFlags(&value,hipStreamNonBlocking)); }
    ~Stream() { if (value) { retire(hipStreamSynchronize(value),ok); retire(hipStreamDestroy(value),ok); } }
};
template<class T> struct Device {
    T *value{}; bool &ok;
    Device(size_t count,bool &state):ok(state) { check(hipMalloc(&value,count*sizeof(T))); }
    ~Device() { if (value) retire(hipFree(value),ok); }
    Device(const Device &) = delete;
};
struct Graph {
    hipGraph_t graph{}; hipGraphExec_t exec{}; bool &ok;
    explicit Graph(bool &state):ok(state) {}
    ~Graph() { if(exec)retire(hipGraphExecDestroy(exec),ok);if(graph)retire(hipGraphDestroy(graph),ok); }
};
struct Spec { uint32_t index, rows, start, pitch, pattern, seed; };
static std::vector<Spec> specs() {
    std::vector<Spec> out;
    const auto add=[&](uint32_t rows,uint32_t context,uint32_t pattern) {
        const uint32_t i=uint32_t(out.size());out.push_back({i,rows,context-rows,2050,pattern,0x9e3779b9u^i});
    };
    for(uint32_t rows:{1u,2u,3u,4u,5u,7u,8u,9u,17u,33u})
        for(uint32_t context:{8192u,32768u,262144u})add(rows,context,uint32_t(out.size())%4);
    for(uint32_t context:{8192u,262144u})add(2048,context,uint32_t(out.size())%4);
    for(unsigned i=0;i<3;++i)add(9,32768,2);
    require(out.size()==35,"Fixture inventory differs");return out;
}
static std::vector<uint32_t> inputs(Spec s) {
    std::vector<uint32_t> data(size_t(s.rows)*s.pitch);
    for(uint32_t r=0;r<s.rows;++r)for(uint32_t w=0;w<s.pitch;++w){
        uint32_t bits=0;
        if(s.pattern==2){s.seed^=s.seed<<13;s.seed^=s.seed>>17;s.seed^=s.seed<<5;bits=s.seed;}
        else if(s.pattern==1||(s.pattern==3&&w<16))bits=0xffffffffu;
        else if(s.pattern==3&&w==16+r%5)bits=1u<<(r%32);
        data[size_t(r)*s.pitch+w]=bits;
    }
    return data;
}
static std::vector<uint32_t> oracle(const std::vector<uint32_t>&mask,Spec s) {
    std::vector<uint32_t> out;
    for(uint32_t first=0;first<s.rows;first+=4)for(uint32_t k=0;k<7;++k){
        const uint32_t width=k<4?1:k<6?2:4;
        const uint32_t begin=first+(k<4?k:k<6?2*(k-4):0);
        if(begin>=s.rows){out.push_back(0);continue;}
        const uint32_t end=std::min(s.rows,begin+width);
        const uint32_t n=(s.start+end+3)/4,tail=(s.start+begin+1)/4;
        uint32_t count=0;
        // Independent bit-at-a-time oracle; no native/GPU word helper.
        for(uint32_t block=0;block<n;++block){
            bool have=block>=tail;
            for(uint32_t r=begin;r<end;++r)have|=((mask[size_t(r)*s.pitch+block/32]>>(block%32))&1u)!=0;
            count+=have;
        }
        out.push_back(count);
    }
    return out;
}
static void bytes(std::ofstream &out,const void *data,size_t count) {
    out.write(static_cast<const char*>(data),std::streamsize(count));require(bool(out),"Counter archive write failed");
}
static void record(std::ofstream &out,Spec s,const std::vector<uint32_t>&before,
        const std::vector<uint32_t>&after,const std::vector<uint32_t>&counts,
        const std::vector<uint32_t>&truth) {
    const std::array<uint32_t,8> header={s.index,s.rows,s.start,s.pitch,(s.rows+3)/4,
        uint32_t(before.size()),uint32_t(truth.size()),0};
    bytes(out,header.data(),sizeof(header));bytes(out,before.data(),before.size()*4);
    bytes(out,after.data(),after.size()*4);bytes(out,counts.data()+1,truth.size()*4);
    bytes(out,truth.data(),truth.size()*4);
    const uint32_t guards[]={counts.front(),counts.back()};bytes(out,guards,sizeof(guards));
    // Preserve a failing complete record before reporting the failure.
    require(before==after,"Input mask changed");require(counts.front()==Guard&&counts.back()==Guard,"Counter guard changed");
    require(std::equal(truth.begin(),truth.end(),counts.begin()+1),"Complete counter output differs");
    std::printf("{\"record\":%u,\"rows\":%u,\"start\":%u,\"mask_words\":%u,\"counts\":%zu,\"immutable\":true,\"guards\":true}\n",
                s.index,s.rows,s.start,s.pitch,truth.size());
}
static lie_diag_attention_union_view view(Spec s,const Device<uint32_t>&mask) {
    return {mask.value,size_t(s.rows)*s.pitch*4,s.rows,s.start,s.pitch};
}
static void put(hipStream_t stream,const Device<uint32_t>&mask,const Device<uint32_t>&out,
                const std::vector<uint32_t>&data,const std::vector<uint32_t>&blank) {
    check(hipMemcpyAsync(mask.value,data.data(),data.size()*4,hipMemcpyHostToDevice,stream));
    check(hipMemcpyAsync(out.value,blank.data(),blank.size()*4,hipMemcpyHostToDevice,stream));
}
static void submit(Spec s,const Device<uint32_t>&mask,const Device<uint32_t>&out,hipStream_t stream) {
    auto v=view(s,mask);const size_t bytes=size_t((s.rows+3)/4)*sizeof(lie_diag_attention_union_counts);
    require(lie_diag_attention_union_submit(&v,reinterpret_cast<lie_diag_attention_union_counts*>(out.value+1),bytes,stream)==0,
            "Counter binding refused");
}
static void collect(std::ofstream&file,Spec s,const Device<uint32_t>&mask,const Device<uint32_t>&out,
                    hipStream_t stream,const std::vector<uint32_t>&before) {
    check(hipStreamSynchronize(stream));std::vector<uint32_t>after(before.size()),counts(size_t((s.rows+3)/4)*7+2);
    check(hipMemcpy(after.data(),mask.value,after.size()*4,hipMemcpyDeviceToHost));
    check(hipMemcpy(counts.data(),out.value,counts.size()*4,hipMemcpyDeviceToHost));
    record(file,s,before,after,counts,oracle(before,s));
}
static void graph_check(Graph &g,Spec s,const Device<uint32_t>&mask,const Device<uint32_t>&out,hipStream_t stream) {
    size_t n=0;check(hipGraphGetNodes(g.graph,nullptr,&n));require(n==1,"Counter graph node count differs");
    hipGraphNode_t node{};check(hipGraphGetNodes(g.graph,&node,&n));hipGraphNodeType type{};
    check(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Counter graph is not a kernel");
    hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));
    const char*name=hipKernelNameRefByPtr(p.func,stream);require(name&&!std::strcmp(name,Symbol),"Wrong graph function");
    require(p.gridDim.x==(s.rows+3)/4&&p.gridDim.y==1&&p.gridDim.z==1&&
            p.blockDim.x==32&&p.blockDim.y==1&&p.blockDim.z==1&&!p.sharedMemBytes&&p.kernelParams,
            "Wrong graph geometry");
    const uint32_t *a=nullptr;lie_diag_attention_union_counts *b=nullptr;lie_diag_attention_union_plan captured{};
    std::memcpy(&a,p.kernelParams[0],sizeof(a));std::memcpy(&b,p.kernelParams[1],sizeof(b));
    std::memcpy(&captured,p.kernelParams[2],sizeof(captured));
    require(a==mask.value&&b==reinterpret_cast<lie_diag_attention_union_counts*>(out.value+1),"Graph buffers differ");
    require(captured.rows==s.rows&&captured.start_pos==s.start&&captured.mask_words==s.pitch&&
            captured.groups==(s.rows+3)/4&&captured.output_bytes==size_t(captured.groups)*7*4,"Graph plan differs");
    size_t edges=0;check(hipGraphGetEdges(g.graph,nullptr,nullptr,&edges));require(!edges,"Unexpected graph dependency");
    std::printf("{\"graph\":\"changed-input\",\"nodes\":1,\"edges\":0,\"symbol\":\"%s\",\"grid\":[%u,1,1],\"block\":[32,1,1],\"dynamic_lds\":0,\"mask\":%llu,\"output\":%llu,\"plan\":[%u,%u,%u,%u,%zu]}\n",
        name,p.gridDim.x,(unsigned long long)(uintptr_t)a,(unsigned long long)(uintptr_t)b,
        captured.rows,captured.start_pos,captured.mask_words,captured.groups,captured.output_bytes);
}
int main(int argc,char**argv) {
    if(argc==2&&!std::strcmp(argv[1],"--build-info")){
        std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"attention-mask-union-diagnostic\",\"threads\":32,\"records\":35,\"graph_replays\":3,\"performance_assessed\":false}");return 0;
    }
    if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
    const std::filesystem::path root=argv[2];const auto path=root/"arrays.bin";
    if(!std::filesystem::is_directory(root)||std::filesystem::exists(path))return 2;
    std::ofstream file(path,std::ios::binary);if(!file)return 2;
    bool cleanup=true,complete=false,capture=false,started=false;unsigned records=0;
    try{
        hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
        require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&
                (device.gcnArchName[7]=='\0'||device.gcnArchName[7]==':')&&device.warpSize==32,"Unexpected device");
        started=true;Stream stream(cleanup);const auto all=specs();
        bytes(file,"LIEAUN1\0",8);const uint32_t count=35;bytes(file,&count,4);
        for(unsigned i=0;i<32;++i){
            const auto s=all[i];const auto before=inputs(s);const std::vector<uint32_t>blank(size_t((s.rows+3)/4)*7+2,Guard);
            Device<uint32_t>mask(before.size(),cleanup),out(blank.size(),cleanup);
            put(stream.value,mask,out,before,blank);submit(s,mask,out,stream.value);
            collect(file,s,mask,out,stream.value,before);++records;
        }
        {
            const auto s=all[32];const std::vector<uint32_t>blank(size_t((s.rows+3)/4)*7+2,Guard);
            Device<uint32_t>mask(size_t(s.rows)*s.pitch,cleanup),out(blank.size(),cleanup);Graph graph(cleanup);
            check(hipStreamBeginCapture(stream.value,hipStreamCaptureModeThreadLocal));submit(s,mask,out,stream.value);
            check(hipStreamEndCapture(stream.value,&graph.graph));graph_check(graph,s,mask,out,stream.value);
            check(hipGraphInstantiate(&graph.exec,graph.graph,nullptr,nullptr,0));
            for(unsigned i=32;i<35;++i){const auto before=inputs(all[i]);put(stream.value,mask,out,before,blank);
                check(hipGraphLaunch(graph.exec,stream.value));collect(file,all[i],mask,out,stream.value,before);++records;
            }
        }
        bytes(file,"END1",4);bytes(file,&count,4);
        lie::qualify::capture_loaded_images(root,lie::qualify::LoadedImageScope::native_only);capture=true;
        complete=true;
    }catch(const std::exception&e){std::fprintf(stderr,"Attention union diagnostic: %s\n",e.what());}
    if(started&&!capture){try{lie::qualify::capture_loaded_images(root,lie::qualify::LoadedImageScope::native_only);capture=true;}
        catch(const std::exception&e){std::fprintf(stderr,"Counter image capture: %s\n",e.what());}}
    file.close();const bool closed=bool(file);
    std::printf("{\"complete\":%s,\"records\":%u,\"graph_replays\":%u,\"cleanup\":%s,\"archive_closed\":%s,\"loaded_image\":%s,\"model_inference\":false,\"performance_assessed\":false}\n",
        complete?"true":"false",records,records==35?3u:0u,cleanup?"true":"false",closed?"true":"false",capture?"true":"false");
    return complete&&records==35&&cleanup&&closed&&capture?0:1;
}
