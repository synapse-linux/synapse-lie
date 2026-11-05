// SPDX-License-Identifier: MIT
// Synthetic original-F16/F32 C1 HC up/mix only. No model inference.
#include "hc-up-subwave-binding.h"
#include "q8-qualification-common.hpp"
#include "capture-loaded-hip-code.hpp"
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <zlib.h>
#ifndef LIE_HCU_NATIVE_NORMAL
#error "All four independently audited function symbols are required"
#endif

static constexpr unsigned Hidden=2560,Rank=320,Streams=4,Banks=16,G=128;
static constexpr std::size_t WCount=std::size_t(Hidden)*Streams*Rank+2*G;
static constexpr std::array<unsigned,4> InputCount{unsigned(WCount),Rank+2*G,4*Hidden+2*G,16*Hidden+2*G};
static constexpr std::array<unsigned,3> Payload{Hidden,40,4*Hidden};
static constexpr std::array<unsigned,3> Count{Hidden+2*G,40+2*G,4*Hidden+2*G};
static constexpr const char* Names[2][2]={{LIE_HCU_NATIVE_NORMAL,LIE_HCU_NATIVE_WITNESS},
    {LIE_HCU_PRIVATE_NORMAL,LIE_HCU_PRIVATE_WITNESS}};
using Outputs=std::array<std::vector<float>,3>;
struct Inputs { std::vector<uint16_t> w; std::vector<float> low,norm,iw; };
struct DeviceInputs {uint16_t* w;float* low;float* norm;float* iw;};
using DeviceOutputs=std::array<float*,3>;
static DeviceInputs take_inputs(Owned& o) {return {o.take<uint16_t>(WCount),
    o.take<float>(InputCount[1]),o.take<float>(InputCount[2]),o.take<float>(InputCount[3])};}
static DeviceOutputs take_outputs(Owned& o) {return {o.take<float>(Count[0]),o.take<float>(Count[1]),o.take<float>(Count[2])};}
static Inputs prepare(unsigned pattern,unsigned salt=0) {
    Inputs h;h.w.resize(WCount);h.low.resize(InputCount[1]);h.norm.resize(InputCount[2]);h.iw.resize(InputCount[3]);
    uint32_t seed=0x64b1c5e3U+pattern+salt*317;
    for(std::size_t i=0;i<h.w.size();++i){const auto q=rng(seed);
        uint16_t value=uint16_t(((9+q%11)<<10)|(q&1023)|((q&1)?0x8000:0));
        if(pattern==1)value=uint16_t(0x7bff|(i%2?0x8000:0));
        if(pattern==2&&i%5)value=0;
        if(pattern==3)value=uint16_t((1+q%1023)|((q&1)?0x8000:0));
        if(pattern==4)value=uint16_t(i%2?0x8000:0);
        if(pattern==7)value=uint16_t(0x3c00|((i/Rank)%2?0x8000:0));
        h.w[i]=value;
    }
    for(auto* v:{&h.low,&h.norm,&h.iw})for(std::size_t i=0;i<v->size();++i){const auto q=rng(seed);
        float value=float(int(q%2047)-1023)/256.0f;
        if(pattern==1)value=i%2?-1024.0f:1024.0f;
        if(pattern==2)value=i%17?0.0f:(i%2?-1.0f:1.0f);
        if(pattern==4)value=std::copysign(0.0f,value);
        if(pattern==6)value=i%11?float(int(i%13)-6)*0.125f:1e-6f;
        (*v)[i]=value;
    }
    return h;
}
static void upload(const DeviceInputs& d,const Inputs& h) {put(d.w,h.w);put(d.low,h.low);put(d.norm,h.norm);put(d.iw,h.iw);}
static bool immutable(const DeviceInputs& d,const Inputs& h) {
    return unchanged(d.w,h.w)&&unchanged(d.low,h.low)&&unchanged(d.norm,h.norm)&&unchanged(d.iw,h.iw);
}
static Outputs blank(unsigned origin,bool injected,bool witness) {
    Outputs out;
    for(unsigned slot=0;slot<3;++slot){out[slot].assign(Count[slot],-83.125f);
        if(slot==0||(slot==1?injected:witness))
            std::fill(out[slot].begin()+origin,out[slot].begin()+origin+Payload[slot],std::bit_cast<float>(0x7fc0a5a5U));}
    return out;
}
static void upload(const DeviceOutputs& d,const Outputs& h) {for(unsigned i=0;i<3;++i)put(d[i],h[i]);}
static Outputs download(const DeviceOutputs& d) {return {get(d[0],Count[0]),get(d[1],Count[1]),get(d[2],Count[2])};}
static uint64_t difference(const Outputs& a,const Outputs& b) {uint64_t n=0;for(unsigned i=0;i<3;++i)n+=diff(a[i],b[i]);return n;}
static lie_hcu_binding binding(const DeviceInputs& d,const DeviceOutputs& out,unsigned origin,bool injected,bool witness) {
    lie_hcu_binding b{};b.injected=injected;b.witness=witness;
    b.spans[LIE_HCU_WEIGHTS]={d.w+origin,lie_hcu_required_bytes(LIE_HCU_WEIGHTS)};
    b.spans[LIE_HCU_LOW]={d.low+origin,lie_hcu_required_bytes(LIE_HCU_LOW)};
    b.spans[LIE_HCU_NORMALIZED]={d.norm+origin,lie_hcu_required_bytes(LIE_HCU_NORMALIZED)};
    b.spans[LIE_HCU_MIXED]={out[0]+origin,lie_hcu_required_bytes(LIE_HCU_MIXED)};
    if(injected){b.spans[LIE_HCU_INJECT_WEIGHTS]={d.iw+origin,lie_hcu_required_bytes(LIE_HCU_INJECT_WEIGHTS)};
        b.spans[LIE_HCU_INJECT]={out[1]+origin,lie_hcu_required_bytes(LIE_HCU_INJECT)};}
    if(witness)b.spans[LIE_HCU_GATES]={out[2]+origin,lie_hcu_required_bytes(LIE_HCU_GATES)};
    require(lie_hcu_binding_valid(&b),"Fixture constructed an invalid binding");return b;
}
static void launch(const lie_hcu_binding& b,unsigned arm,hipStream_t s) {
    require(lie_qualify_hcu_submit(&b,arm,s),"HC-up enqueue refused");check(hipGetLastError());
}
static void bytes(gzFile f,const void* data,std::size_t n) {require(n<UINT_MAX&&gzwrite(f,data,unsigned(n))==int(n),"Numerical archive write failed");}
static void record(gzFile f,unsigned id,unsigned kind,unsigned ref,unsigned pattern,unsigned origin,
    bool injected,bool witness,const Inputs* h,const Outputs& a,const Outputs& b) {
    const uint64_t header[16]={id,kind,ref,pattern,origin,injected,witness,h?h->w.size():0,
        h?h->low.size():0,h?h->norm.size():0,h?h->iw.size():0,Count[0],Count[1],Count[2],0,0};
    bytes(f,header,sizeof header);
    if(h){bytes(f,h->w.data(),h->w.size()*2);bytes(f,h->low.data(),h->low.size()*4);
        bytes(f,h->norm.data(),h->norm.size()*4);bytes(f,h->iw.data(),h->iw.size()*4);}
    for(unsigned slot=0;slot<3;++slot){bytes(f,a[slot].data(),a[slot].size()*4);bytes(f,b[slot].data(),b[slot].size()*4);}
}
static void exact(const Outputs& a,const Outputs& b,unsigned origin,bool injected,bool witness) {
    if(difference(a,b)!=0) {
        // Preserve the real failing location and modules. Never turn a failed
        // comparison into success, or depend on the post-success main wrapper.
        for(unsigned slot=0;slot<3;++slot) {
            const auto count=diff(a[slot],b[slot]);
            if(!count)continue;
            std::size_t first=0;
            while(std::bit_cast<uint32_t>(a[slot][first])==std::bit_cast<uint32_t>(b[slot][first]))++first;
            std::fprintf(stderr,"{\"output_slot\":%u,\"different_elements\":%llu,\"first_index\":%zu,\"native_bits\":%u,\"candidate_bits\":%u}\n",
                slot,static_cast<unsigned long long>(count),first,
                std::bit_cast<uint32_t>(a[slot][first]),std::bit_cast<uint32_t>(b[slot][first]));
        }
        const char* directory=std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
        if(directory&&*directory) {
            try {lie::qualify::capture_loaded_images(std::filesystem::path(directory));}
            catch(const std::exception& error) {
                std::fprintf(stderr,"Failed-output module capture: %s\n",error.what());
            }
        }
        require(false,"Complete output bits differ");
    }
    for(unsigned slot=0;slot<3;++slot)for(unsigned i=0;i<Count[slot];++i){
        const bool active=(slot==0||(slot==1?injected:witness))&&i>=origin&&i<origin+Payload[slot];
        require(active?std::isfinite(a[slot][i]):std::bit_cast<uint32_t>(a[slot][i])==std::bit_cast<uint32_t>(-83.125f),"Output finite/guard failure");
    }
}
static void oracle(const Inputs& h,const Outputs& output,unsigned origin,bool injected,bool witness,double& maximum) {
    for(unsigned stream=0;stream<4;++stream)for(unsigned row:{0U,1U,Hidden/2,Hidden-1}){
        double total=0,magnitude=0;
        for(unsigned j=0;j<Rank;++j){const double p=half(h.w[origin+(stream*Hidden+row)*Rank+j])*double(h.low[origin+j]);total+=p;magnitude+=std::abs(p);}
        if(witness){const double error=std::abs(double(output[2][origin+stream*Hidden+row])-total);maximum=std::max(maximum,error);
            require(std::isfinite(error)&&error<=magnitude*1e-5+1e-9,"Gate FP64 witness failed");}
    }
    if(injected)for(unsigned o=0;o<4;++o)for(unsigned part=0;part<10;++part){double total=0,magnitude=0;
        for(unsigned stream=0;stream<4;++stream)for(unsigned lane=0;lane<256;++lane){const unsigned i=part*256+lane;
            const double p=double(h.iw[origin+(o*4+stream)*Hidden+i])*double(h.norm[origin+stream*Hidden+i]);total+=p;magnitude+=std::abs(p);}
        const double error=std::abs(double(output[1][origin+o*10+part])-total);maximum=std::max(maximum,error);
        require(std::isfinite(error)&&error<=magnitude*1e-5+1e-9,"Injection FP64 witness failed");}
}
static void graph_check(hipGraph_t graph,hipStream_t stream,const char* label,
    const std::vector<lie_hcu_binding>& banks,int fixed_arm=-1) {
    const unsigned count=banks.size();require(fixed_arm<0?count==2:(count==Banks&&fixed_arm<2),"Unexpected graph scope");
    std::size_t n=0;check(hipGraphGetNodes(graph,nullptr,&n));require(n==count,"Graph node count differs");
    std::vector<hipGraphNode_t> nodes(n);check(hipGraphGetNodes(graph,nodes.data(),&n));
    std::vector<unsigned> ids(n);unsigned seen=0;
    for(unsigned bank=0;bank<count;++bank){const auto& b=banks[bank];
        std::printf("{\"graph_bank\":\"%s\",\"bank\":%u,\"injected\":%s,\"witness\":%s,\"pointers\":[",label,bank,b.injected?"true":"false",b.witness?"true":"false");
        for(unsigned j=0;j<7;++j)std::printf("%s%llu",j?",":"",(unsigned long long)(uintptr_t)b.spans[j].data);
        std::fputs("],\"bytes\":[",stdout);for(unsigned j=0;j<7;++j)std::printf("%s%zu",j?",":"",b.spans[j].bytes);std::puts("]}");}
    for(std::size_t i=0;i<n;++i){hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"Unexpected graph node type");
        hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));const char* name=hipKernelNameRefByPtr(p.func,stream);
        require(name&&p.kernelParams,"Missing graph kernel parameters");bool matched=false;
        for(unsigned bank=0;bank<count;++bank){const unsigned arm=fixed_arm<0?bank:unsigned(fixed_arm);const auto& b=banks[bank];
            if((seen&(1U<<bank))||std::strcmp(name,Names[arm][b.witness]))continue;
            std::array<uint64_t,7> got{},want{};
            for(unsigned j=0;j<7;++j){require(p.kernelParams[j],"Null argument slot");std::memcpy(&got[j],p.kernelParams[j],8);want[j]=(uintptr_t)b.spans[j].data;}
            if(got!=want)continue;
            require(p.gridDim.x==(arm?160U:320U)&&p.gridDim.y==1&&p.gridDim.z==1&&p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&!p.sharedMemBytes,"Wrong captured grid/block");
            ids[i]=bank;seen|=1U<<bank;matched=true;
            std::printf("{\"graph_node\":\"%s\",\"bank\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[%u,1,1],\"block\":[256,1,1],\"dynamic_lds\":0,\"arguments\":[",label,bank,arm,name,p.gridDim.x);
            for(unsigned j=0;j<7;++j)std::printf("%s%llu",j?",":"",(unsigned long long)got[j]);std::puts("]}");break;}
        require(matched,"Graph function/arguments/bank differ");}
    require(seen==(1U<<count)-1,"Missing graph bank");std::size_t edges=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&edges));require(edges==count-1,"Graph edge count differs");
    std::vector<hipGraphNode_t> from(edges),to(edges);check(hipGraphGetEdges(graph,from.data(),to.data(),&edges));unsigned visited=0;
    for(std::size_t i=0;i<edges;++i){auto a=std::find(nodes.begin(),nodes.end(),from[i]),b=std::find(nodes.begin(),nodes.end(),to[i]);require(a!=nodes.end()&&b!=nodes.end(),"Unknown graph edge");
        const unsigned x=ids[a-nodes.begin()],y=ids[b-nodes.begin()];require(y==x+1&&!(visited&(1U<<x)),"Graph dependency differs");visited|=1U<<x;
        std::printf("{\"graph_edge\":\"%s\",\"from\":%u,\"to\":%u}\n",label,x,y);}
    require(visited==(1U<<(count-1))-1,"Missing ordered graph dependency");
}

int main(int argc,char** argv) {
    if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-up-subwave\",\"hidden\":2560,\"rank\":320,\"streams\":4,\"rows\":1,\"banks\":16,\"timing_rounds\":14}");return 0;}
    if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
    const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
    gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
    Owned own;unsigned records=0,cases=0,graphs=0,timed=0,refusals=0;bool complete=false,detector=false;
    try {
        hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected GPU target");
        bytes(archive,"LIEHCUSW",8);check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
        const auto input=take_inputs(own);const auto a=take_outputs(own),b=take_outputs(own);Inputs h;
        auto verify=[&](unsigned pattern,unsigned origin,bool injection,bool witness,bool changed){const auto av=download(a),bv=download(b);
            record(archive,records++,0,0,pattern,origin,injection,witness,&h,av,bv);
            exact(av,bv,origin,injection,witness);double maximum=0;oracle(h,av,origin,injection,witness,maximum);require(immutable(input,h),"Original fixture input changed");
            if(!detector){auto wrong=bv;wrong[0][origin]=std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[0][origin])^1U);detector=difference(av,wrong)>0;require(detector,"One-bit detector failed");}
            std::printf("{\"case\":%u,\"pattern\":%u,\"origin\":%u,\"injected\":%s,\"witness\":%s,\"changed_graph\":%s,\"fp64_max_abs\":%.9g}\n",cases++,pattern,origin,injection?"true":"false",witness?"true":"false",changed?"true":"false",maximum);};
        auto eager=[&](unsigned pattern,unsigned origin,bool injection,bool witness){h=prepare(pattern);upload(input,h);const auto empty=blank(origin,injection,witness);upload(a,empty);upload(b,empty);
            launch(binding(input,a,origin,injection,witness),0,own.stream);launch(binding(input,b,origin,injection,witness),1,own.stream);check(hipStreamSynchronize(own.stream));verify(pattern,origin,injection,witness,false);};
        for(unsigned origin:{4U,16U,G})for(unsigned pattern=0;pattern<5;++pattern)eager(pattern,origin,true,true);
        for(bool injection:{false,true})for(bool witness:{false,true})eager(6,G,injection,witness);
        eager(7,G,true,true);
        h=prepare(0);upload(input,h);const auto empty=blank(G,true,true);upload(a,empty);upload(b,empty);
        const auto ca=binding(input,a,G,true,true),cb=binding(input,b,G,true,true);
        hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch(ca,0,own.stream);launch(cb,1,own.stream);
        check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);graph_check(graph,own.stream,"changed",{ca,cb});
        hipGraphExec_t changed=nullptr;check(hipGraphInstantiate(&changed,graph,nullptr,nullptr,0));own.execs.push_back(changed);
        for(unsigned replay=0;replay<3;++replay){for(auto* values:{&h.low,&h.norm,&h.iw})for(auto& value:*values)value=value*0.5f+float(replay+1)*0.125f;
            upload(input,h);upload(a,empty);upload(b,empty);check(hipGraphLaunch(changed,own.stream));check(hipStreamSynchronize(own.stream));verify(8+replay,G,true,true,true);++graphs;}
        std::array<DeviceInputs,Banks> banks;std::array<DeviceOutputs,Banks> outa,outb;
        std::array<Inputs,Banks> host;std::array<Outputs,Banks> references;std::array<unsigned,Banks> reference_ids;
        const auto time_empty=blank(G,true,false);
        for(unsigned bank=0;bank<Banks;++bank){banks[bank]=take_inputs(own);outa[bank]=take_outputs(own);outb[bank]=take_outputs(own);host[bank]=prepare(0,bank+23);upload(banks[bank],host[bank]);upload(outa[bank],time_empty);upload(outb[bank],time_empty);
            launch(binding(banks[bank],outa[bank],G,true,false),0,own.stream);launch(binding(banks[bank],outb[bank],G,true,false),1,own.stream);check(hipStreamSynchronize(own.stream));
            references[bank]=download(outa[bank]);auto value=download(outb[bank]);
            reference_ids[bank]=records;record(archive,records++,1,bank,0,G,true,false,&host[bank],references[bank],value);
            exact(references[bank],value,G,true,false);double maximum=0;oracle(host[bank],references[bank],G,true,false,maximum);}
        std::array<hipGraphExec_t,2> chains;
        for(unsigned arm=0;arm<2;++arm){std::vector<lie_hcu_binding> bindings;for(unsigned bank=0;bank<Banks;++bank)bindings.push_back(binding(banks[bank],arm?outb[bank]:outa[bank],G,true,false));
            hipGraph_t g=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));for(const auto& io:bindings)launch(io,arm,own.stream);check(hipStreamEndCapture(own.stream,&g));own.graphs.push_back(g);
            graph_check(g,own.stream,("timing-"+std::to_string(arm)).c_str(),bindings,int(arm));check(hipGraphInstantiate(&chains[arm],g,nullptr,nullptr,0));own.execs.push_back(chains[arm]);}
        hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
        for(unsigned round=0;round<14;++round){float ms[2]{};
            for(unsigned order=0;order<2;++order){const unsigned arm=(round+order)%2;for(unsigned repeat=0;repeat<128;++repeat)check(hipGraphLaunch(chains[arm],own.stream));check(hipStreamSynchronize(own.stream));
                check(hipEventRecord(begin,own.stream));for(unsigned repeat=0;repeat<12;++repeat)check(hipGraphLaunch(chains[arm],own.stream));check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[arm],begin,end));require(ms[arm]>0,"Invalid GPU event timing");}
            for(unsigned bank=0;bank<Banks;++bank){const auto av=download(outa[bank]),bv=download(outb[bank]);
                record(archive,records++,2,reference_ids[bank],0,G,true,false,nullptr,av,bv);
                exact(references[bank],av,G,true,false);exact(references[bank],bv,G,true,false);timed+=6;}
            std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":192,\"conditioning_replays\":128,\"native_ms\":%.9g,\"candidate_ms\":%.9g}\n",round,round<2?"true":"false",round%2,ms[0],ms[1]);}
        for(unsigned bank=0;bank<Banks;++bank)require(immutable(banks[bank],host[bank]),"Timed input mutated");
        auto valid=binding(input,b,G,true,true);const auto canary=blank(G,false,false);Outputs no_write=canary;std::fill(no_write[0].begin(),no_write[0].end(),-83.125f);upload(b,no_write);
        auto refuse=[&](const lie_hcu_binding* io,unsigned arm=0){require(!lie_qualify_hcu_submit(io,arm,own.stream),"Bad binding admitted");++refusals;};
        refuse(nullptr);refuse(&valid,2);
        for(unsigned role=0;role<7;++role){auto io=valid;io.spans[role].data=nullptr;refuse(&io);io=valid;--io.spans[role].bytes;refuse(&io);
            io=valid;io.spans[role].data=reinterpret_cast<void*>((uintptr_t)io.spans[role].data+1);refuse(&io);
            io=valid;io.spans[role].data=reinterpret_cast<void*>(UINTPTR_MAX&~uintptr_t{15});refuse(&io);
            for(unsigned other=0;other<role;++other){io=valid;io.spans[role].data=io.spans[other].data;refuse(&io);}}
        for(unsigned role:{unsigned(LIE_HCU_GATES),unsigned(LIE_HCU_INJECT),unsigned(LIE_HCU_INJECT_WEIGHTS)}){auto io=binding(input,b,G,false,false);io.spans[role]=valid.spans[role];refuse(&io);}
        check(hipStreamSynchronize(own.stream));require(!difference(download(b),no_write),"Refused call wrote an output");complete=true;
    }catch(const std::exception& e){std::fprintf(stderr,"HC-up subwave qualification: %s\n",e.what());}
    const bool retired=own.close(),closed=gzclose(archive)==Z_OK;
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"complete\":%s,\"cases\":%u,\"records\":%u,\"graph_replays\":%u,\"timed_complete_arrays\":%u,\"refusals\":%u,\"one_bit_detector\":%s,\"closed\":%s,\"archive_closed\":%s}\n",complete?"true":"false",cases,records,graphs,timed,refusals,detector?"true":"false",retired?"true":"false",closed?"true":"false");
    return complete&&cases==23&&records==263&&graphs==3&&timed==1344&&refusals==54&&detector&&retired&&closed?0:1;
}
