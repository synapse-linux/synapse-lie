// SPDX-License-Identifier: MIT
// Synthetic original-code Q2/Q8 scalar qualification; no model inference.
#include "q2-panel-native-decode-probe.h"
#include "q2-panel-native-graph.h"
#include "q2-weight-panel-probe.h"
#include "q8-qualification-common.hpp"
#include <array>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <zlib.h>

constexpr unsigned Slots=10,Rows=2560,Stride=32,Guard=16,WeightGuard=64,Banks=48;
constexpr size_t Payload=330301440,WeightCount=Payload+2*WeightGuard;
constexpr size_t OutputCount=Slots*Rows+2*Guard;
using Entry=decltype(&lie_qualify_q2_panel_native_decode);
static constexpr std::array<Entry,2> Entries={lie_qualify_q2_panel_rowmajor_decode,
                                            lie_qualify_q2_panel_native_decode};
static void bytes(gzFile f,const void* p,size_t n) {
    const auto* at=static_cast<const unsigned char*>(p);
    while(n) {const unsigned take=unsigned(std::min<size_t>(n,1u<<20));
        require(gzwrite(f,at,take)==int(take),"Archive write failed");at+=take;n-=take;}
}
static void save(gzFile f,unsigned serial,unsigned kind,unsigned bank,
        const std::vector<Input>& input,const std::vector<int32_t>& ids,
        const std::vector<float>& a,const std::vector<float>& b) {
    const uint64_t h[6]={serial,kind,bank,a.size(),input.size(),ids.size()};
    bytes(f,h,sizeof h);bytes(f,input.data(),input.size()*sizeof(Input));
    bytes(f,ids.data(),ids.size()*4);bytes(f,a.data(),a.size()*4);bytes(f,b.data(),b.size()*4);
}
static void full(const std::vector<float>& a,const std::vector<float>& b) {
    require(a.size()==OutputCount&&b.size()==OutputCount&&!diff(a,b),"Complete output bits differ");
    for(unsigned i=0;i<OutputCount;++i) {
        if(i<Guard||i>=OutputCount-Guard)require(a[i]==-83.125f,"Output guard changed");
        else require(std::isfinite(a[i]),"Missing or nonfinite output");
    }
}
static std::vector<float> blank() {
    std::vector<float> out(OutputCount,-83.125f);
    std::fill(out.begin()+Guard,out.end()-Guard,std::bit_cast<float>(0x7fc0a5a5u));return out;
}
static void fill_input(std::vector<Input>& x,unsigned seed,unsigned pattern) {
    x.resize(Slots*Stride+2*Guard);uint32_t state=seed;
    for(unsigned i=0;i<x.size();++i) {
        const uint32_t r=rng(state);
        x[i].ds[0]=uint16_t(((8+r%8)<<10)|(r&1023));x[i].ds[1]=uint16_t(0x3c00+(i%17));
        for(unsigned j=0;j<32;++j) {
            x[i].q[j]=int8_t(rng(state));
            if(pattern==1)x[i].q[j]=0;
            if(pattern==2)x[i].q[j]=(i+j)%2?-128:127;
            if(pattern==3&&j%5)x[i].q[j]=0;
        }
    }
}
static void oracle(const std::vector<unsigned char>& source,const std::vector<Input>& x,
        const std::vector<int32_t>& ids,const std::vector<float>& out) {
    double maximum=0;unsigned witnesses=0;
    for(unsigned slot=0;slot<Slots;++slot)for(unsigned row:{0u,1u,15u,16u,127u,128u,2558u,2559u}) {
        const int id=ids[Guard+slot];double sum=0,absolute=0;
        if(id>=0)for(unsigned k=0;k<768;++k) {
            const unsigned local=k%256;
            const auto* b=source.data()+WeightGuard+(size_t(id)*Rows+row)*252+(k/256)*84;
            uint16_t hd,hm;std::memcpy(&hd,b+80,2);std::memcpy(&hm,b+82,2);
            const unsigned sc=b[local/16];
            const unsigned code=(b[16+(local/128)*32+local%32]>>(2*((local%128)/32)))&3;
            const auto& q=x[Guard+slot*Stride+k/32];
            const double v=(half(hd)*double(sc&15)*code-half(hm)*double(sc>>4))*half(q.ds[0])*int(q.q[k%32]);
            sum+=v;absolute+=std::abs(v);
        }
        const double error=std::abs(double(out[Guard+slot*Rows+row])-sum);
        require(std::isfinite(error)&&error<=absolute*1e-5+1e-7,"Encoded FP64 oracle differs");
        maximum=std::max(maximum,error);++witnesses;
    }
    std::printf("{\"fp64_witnesses\":%u,\"maximum_absolute_error\":%.12g}\n",witnesses,maximum);
}
struct Bank {
    Input* x;int32_t* ids;std::array<float*,2> out;
    std::vector<Input> hx;std::vector<int32_t> hi;std::vector<float> reference;
};
static lie_q2_panel_native_graph_binding binding(const Bank& b,const unsigned char* w,unsigned arm) {
    return {w,b.x+Guard,b.ids+Guard,b.out[arm]+Guard,Payload,11520,40,102400};
}
static void run(const Bank& b,const unsigned char* w,unsigned arm,hipStream_t stream) {
    const lie_qwen_moe_vector_shape s{10,768,2560,10,1,32,false,true};
    require(Entries[arm](&s,w,Payload,b.x+Guard,b.ids+Guard,b.out[arm]+Guard,stream),"Scalar entry refused");
}
static void inspect(hipGraph_t graph,hipStream_t stream,const char* scope,
        const std::vector<lie_q2_panel_native_graph_binding>& expected,
        const std::vector<unsigned>& arms,const unsigned char* source=nullptr,
        unsigned char* panel=nullptr) {
    const bool packed=source!=nullptr;size_t count=0;
    check(hipGraphGetNodes(graph,nullptr,&count));require(count==expected.size()+unsigned(packed),"Graph count differs");
    std::vector<hipGraphNode_t> nodes(count);check(hipGraphGetNodes(graph,nodes.data(),&count));
    std::vector<int> order(count,-1);std::vector<bool> found(expected.size());bool pack_seen=false;
    for(size_t i=0;i<count;++i) {
        hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"Unexpected graph node");
        hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));
        const char* name=hipKernelNameRefByPtr(p.func,stream);require(name,"Missing graph symbol");
        const uint32_t grid[3]={p.gridDim.x,p.gridDim.y,p.gridDim.z},block[3]={p.blockDim.x,p.blockDim.y,p.blockDim.z};
        if(packed&&std::strstr(name,"Q2WeightPanelPackKernel")) {
            require(!pack_seen&&grid[0]==10240&&grid[1]==1&&grid[2]==1&&block[0]==256&&block[1]==1&&block[2]==1&&!p.sharedMemBytes,"Pack graph differs");
            uintptr_t a=0,b=0;require(p.kernelParams&&p.kernelParams[0]&&p.kernelParams[1],"Missing pack args");
            std::memcpy(&a,p.kernelParams[0],8);std::memcpy(&b,p.kernelParams[1],8);
            require(a==(uintptr_t)source&&b==(uintptr_t)panel,"Pack pointers differ");pack_seen=true;order[i]=1;
            std::printf("{\"graph_pack\":\"%s\",\"symbol\":\"%s\",\"grid\":[10240,1,1],\"block\":[256,1,1],\"dynamic_lds\":%zu,\"source\":%llu,\"panel\":%llu}\n",scope,name,size_t(p.sharedMemBytes),(unsigned long long)a,(unsigned long long)b);continue;
        }
        bool matched=false;
        for(unsigned bank=0;bank<expected.size();++bank) {
            const unsigned arm=arms[bank];const char* needle=arm?"Q2PanelNativeDownRowsKernel":"Q2PanelRowmajorDownRowsKernel";
            if(found[bank]||!std::strstr(name,needle)||!lie_q2_panel_native_graph_node(&expected[bank],p.kernelParams,14,grid,block,p.sharedMemBytes))continue;
            found[bank]=true;matched=true;order[i]=packed?int(bank*2):int(bank);
            std::printf("{\"graph_node\":\"%s\",\"bank\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[640,1,2],\"block\":[32,8,1],\"dynamic_lds\":%zu,\"arguments\":[",scope,bank,arm,name,size_t(p.sharedMemBytes));
            for(unsigned j=0;j<14;++j) {uint64_t v=0;std::memcpy(&v,p.kernelParams[j],j<4||j==13?8:4);std::printf("%s%llu",j?",":"",(unsigned long long)v);}
            std::puts("]}");break;
        }
        require(matched,"Graph symbol, borrowed arguments or geometry differ");
    }
    require(std::all_of(found.begin(),found.end(),[](bool v){return v;})&&pack_seen==packed,"Missing graph bank");
    size_t edge_count=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&edge_count));require(edge_count+1==count,"Graph edge count differs");
    std::vector<hipGraphNode_t> from(edge_count),to(edge_count);check(hipGraphGetEdges(graph,from.data(),to.data(),&edge_count));
    std::vector<bool> edges(edge_count);
    for(unsigned j=0;j<edge_count;++j) {
        const auto fi=std::find(nodes.begin(),nodes.end(),from[j]),ti=std::find(nodes.begin(),nodes.end(),to[j]);
        require(fi!=nodes.end()&&ti!=nodes.end(),"Unknown graph edge");
        const int a=order[fi-nodes.begin()],b=order[ti-nodes.begin()];
        require(a>=0&&b==a+1&&unsigned(a)<edges.size()&&!edges[a],"Graph dependency differs");edges[a]=true;
        std::printf("{\"graph_edge\":\"%s\",\"from\":%d,\"to\":%d}\n",scope,a,b);
    }
    std::printf("{\"graph_edges\":\"%s\",\"nodes\":%zu,\"edges\":%zu}\n",scope,count,edge_count);
}
int main(int argc,char** argv) {
    if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
        std::puts("{\"operator\":\"q2-native-panel\",\"target\":\"gfx1151\",\"synthetic\":true,\"model_inference\":false,\"banks\":48,\"stored_k\":768,\"logical_k\":640}");return 0;
    }
    if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
    int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
    gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
    Owned own;unsigned serial=0,normal=0,changed=0,timed=0,refusals=0;bool complete=false;
    try {
        require(std::endian::native==std::endian::little,"Unexpected host endian");
        hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
        require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected GPU");
        check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
        std::vector<unsigned char> hw(WeightCount,0xa5);uint32_t seed=0x936512abu;
        for(size_t row=0;row<512u*Rows;++row)for(unsigned sb=0;sb<3;++sb) {
            auto* b=hw.data()+WeightGuard+row*252+sb*84;
            for(unsigned j=0;j<80;++j)b[j]=uint8_t(rng(seed));
            uint16_t d=uint16_t(((8+(row+sb)%8)<<10)|((row*13+sb*127)&1023)|((row&1)?0x8000:0));
            uint16_t m=uint16_t(((8+(row*3+sb)%7)<<10)|((row*29+sb*17)&1023));
            std::memcpy(b+80,&d,2);std::memcpy(b+82,&m,2);
        }
        auto* raw=own.take<unsigned char>(WeightCount);auto* packed=own.take<unsigned char>(WeightCount);
        put(raw,hw);check(hipMemset(packed,0xa5,WeightCount));
        auto pack=[&]{require(lie_qualify_q2_weight_panel_pack(raw+WeightGuard,Payload,packed+WeightGuard,Payload,512,own.stream),"Pack refused");};
        pack();check(hipStreamSynchronize(own.stream));auto hp=get(packed,WeightCount);
        auto check_pack=[&](const std::vector<unsigned char>& p) {
            require(p.size()==WeightCount,"Pack length differs");
            for(unsigned i=0;i<WeightGuard;++i)require(p[i]==0xa5&&p[WeightCount-1-i]==0xa5,"Pack guard changed");
            for(size_t i=0;i<Payload/4;++i)require(!std::memcmp(hw.data()+WeightGuard+4*i,p.data()+WeightGuard+4*lie_q2_weight_panel_word(i),4),"Full pack bits differ");
        };
        check_pack(hp);bytes(archive,"LIEQ2ND1",8);const uint64_t payload=Payload;bytes(archive,&payload,8);bytes(archive,hw.data(),hw.size());bytes(archive,hp.data(),hp.size());
        auto make_bank=[&](unsigned n,unsigned pattern) {
            Bank b{};fill_input(b.hx,0x3648721u+n*733,pattern);b.hi.assign(Slots+2*Guard,INT32_MAX);
            for(unsigned i=0;i<Slots;++i)b.hi[Guard+i]=int((n*10+i)%512);
            b.x=own.take<Input>(b.hx.size());b.ids=own.take<int32_t>(b.hi.size());
            for(unsigned arm=0;arm<2;++arm)b.out[arm]=own.take<float>(OutputCount);
            put(b.x,b.hx);put(b.ids,b.hi);return b;
        };
        Bank probe=make_bank(0,0);
        const std::array<int32_t,10> edge_ids={0,1,127,128,255,256,383,384,510,511};
        auto clear=[&](Bank& b){for(auto* p:b.out)put(p,blank());};
        auto verify=[&](Bank& b,unsigned kind,unsigned bank) {
            auto a=get(b.out[0],OutputCount),c=get(b.out[1],OutputCount);full(a,c);oracle(hw,b.hx,b.hi,c);
            auto wrong=c;wrong[Guard]=std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[Guard])^1u);
            require(diff(a,wrong)==1,"Deliberate output corruption not rejected");
            require(unchanged(b.x,b.hx)&&unchanged(b.ids,b.hi),"Immutable input/ID buffer changed");
            save(archive,serial,kind,bank,b.hx,b.hi,a,c);
            std::printf("{\"array\":%u,\"kind\":%u,\"bank\":%u,\"values\":%zu,\"exact_bits\":true,\"guards\":true}\n",serial,kind,bank,a.size());++serial;
            return c;
        };
        for(unsigned pattern=0;pattern<6;++pattern) {
            fill_input(probe.hx,0x3648721u+pattern*733,pattern%4);
            for(unsigned i=0;i<Slots;++i)probe.hi[Guard+i]=pattern==4?-1:pattern==5?(i%3?-1:edge_ids[i]):edge_ids[i];
            put(probe.x,probe.hx);put(probe.ids,probe.hi);clear(probe);
            run(probe,raw+WeightGuard,0,own.stream);run(probe,packed+WeightGuard,1,own.stream);check(hipStreamSynchronize(own.stream));
            verify(probe,0,pattern);++normal;
        }
        fill_input(probe.hx,0x2836,0);for(unsigned i=0;i<Slots;++i)probe.hi[Guard+i]=edge_ids[i];
        put(probe.x,probe.hx);put(probe.ids,probe.hi);clear(probe);
        hipGraph_t refresh=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));
        run(probe,raw+WeightGuard,0,own.stream);pack();run(probe,packed+WeightGuard,1,own.stream);
        check(hipStreamEndCapture(own.stream,&refresh));own.graphs.push_back(refresh);
        inspect(refresh,own.stream,"refresh",{binding(probe,raw+WeightGuard,0),binding(probe,packed+WeightGuard,1)},{0,1},raw+WeightGuard,packed+WeightGuard);
        hipGraphExec_t replay=nullptr;check(hipGraphInstantiate(&replay,refresh,nullptr,nullptr,0));own.execs.push_back(replay);
        std::vector<float> previous;
        for(unsigned j=0;j<3;++j) {
            fill_input(probe.hx,0x92835u+j*883,0);put(probe.x,probe.hx);
            for(unsigned i=0;i<Slots;++i)probe.hi[Guard+i]=edge_ids[(i+j)%Slots];
            put(probe.ids,probe.hi);
            const size_t offset=j==1?(size_t(511)*Rows+2559)*252+16:16;
            const uint32_t mask=j==1?0x01010101u:1u;uint32_t value=0;
            std::memcpy(&value,hw.data()+WeightGuard+offset,4);value^=mask;std::memcpy(hw.data()+WeightGuard+offset,&value,4);
            check(hipMemcpyAsync(raw+WeightGuard+offset,hw.data()+WeightGuard+offset,4,hipMemcpyHostToDevice,own.stream));
            const uint64_t patch[6]={serial,3,offset,4,0,0};bytes(archive,patch,sizeof patch);bytes(archive,&value,4);
            std::printf("{\"source_patch\":%u,\"offset\":%zu,\"value\":%u}\n",serial,offset,value);
            clear(probe);check(hipGraphLaunch(replay,own.stream));check(hipStreamSynchronize(own.stream));
            auto now=verify(probe,0,6+j);if(!previous.empty())require(diff(previous,now)>0,"Stale refreshed output");previous=now;
            check_pack(get(packed,WeightCount));++changed;
        }
        std::vector<Bank> banks;for(unsigned n=0;n<Banks;++n) {
            banks.push_back(make_bank(n,0));auto& b=banks.back();clear(b);
            run(b,raw+WeightGuard,0,own.stream);run(b,packed+WeightGuard,1,own.stream);check(hipStreamSynchronize(own.stream));
            b.reference=verify(b,1,n);
        }
        std::array<hipGraphExec_t,2> chains{};
        for(unsigned arm=0;arm<2;++arm) {
            hipGraph_t g=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));
            for(auto& b:banks)run(b,arm?packed+WeightGuard:raw+WeightGuard,arm,own.stream);
            check(hipStreamEndCapture(own.stream,&g));own.graphs.push_back(g);
            std::vector<lie_q2_panel_native_graph_binding> bindings;for(const auto& b:banks)bindings.push_back(binding(b,arm?packed+WeightGuard:raw+WeightGuard,arm));
            inspect(g,own.stream,arm?"timing-panel":"timing-native",bindings,std::vector<unsigned>(Banks,arm));
            check(hipGraphInstantiate(&chains[arm],g,nullptr,nullptr,0));own.execs.push_back(chains[arm]);
        }
        hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events={begin,end};
        for(unsigned round=0;round<14;++round) {
            float ms[2]{};
            for(unsigned order=0;order<2;++order) {
                const unsigned arm=(round+order)%2;
                for(unsigned i=0;i<2;++i)check(hipGraphLaunch(chains[arm],own.stream));
                check(hipStreamSynchronize(own.stream));check(hipEventRecord(begin,own.stream));
                for(unsigned i=0;i<4;++i)check(hipGraphLaunch(chains[arm],own.stream));
                check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[arm],begin,end));
            }
            for(unsigned n=0;n<Banks;++n) {
                auto a=get(banks[n].out[0],OutputCount),b=get(banks[n].out[1],OutputCount);full(a,b);
                require(!diff(a,banks[n].reference),"Timed output differs from eager reference");
                save(archive,serial++,2,n,{},{},a,b);timed+=2;
            }
            std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":192,\"conditioning_graphs\":2,\"native_ms\":%.9g,\"panel_ms\":%.9g}\n",round,round<2?"true":"false",round%2,ms[0],ms[1]);
        }
        for(auto& b:banks)require(unchanged(b.x,b.hx)&&unchanged(b.ids,b.hi),"Timing input changed");
        require(unchanged(raw,hw),"Weight source changed");check_pack(get(packed,WeightCount));
        const lie_qwen_moe_vector_shape s{10,768,2560,10,1,32,false,true};
        clear(probe);
        for(auto entry:Entries) {
            require(!entry(nullptr,raw+WeightGuard,Payload,probe.x+Guard,probe.ids+Guard,probe.out[0]+Guard,own.stream),"Null shape admitted");++refusals;
            require(!entry(&s,raw+WeightGuard,Payload-1,probe.x+Guard,probe.ids+Guard,probe.out[0]+Guard,own.stream),"Short weight span admitted");++refusals;
        }
        check(hipStreamSynchronize(own.stream));for(auto* p:probe.out)require(unchanged(p,blank()),"Refused output changed");
        complete=true;
    } catch(const std::exception& e) {std::fprintf(stderr,"Q2 native panel: %s\n",e.what());}
    const bool retired=own.close(),closed=gzclose(archive)==Z_OK;
    std::printf("{\"complete\":%s,\"retired\":%s,\"archive_closed\":%s,\"arrays\":%u,\"normal_cases\":%u,\"changed_graphs\":%u,\"timed_arrays\":%u,\"refusals\":%u}\n",complete?"true":"false",retired?"true":"false",closed?"true":"false",serial,normal,changed,timed,refusals);
    return complete&&retired&&closed&&serial==729&&normal==6&&changed==3&&timed==1344&&refusals==4?0:1;
}
