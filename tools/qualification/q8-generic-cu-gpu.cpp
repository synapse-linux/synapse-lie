// SPDX-License-Identifier: MIT
// Synthetic original-byte generic-Q8 CU/WGP qualification. No model forward.
#include "lie/hip_qwen_vector.h"
#include "q8-generic-cu-probe.h"
#include "q8-generic-cu-graph.h"
#include "q8-encoded-fixture.h"
#include "fixture_resources.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <zlib.h>
#ifndef LIE_GENERIC_Q8_CU_SYMBOL
#error "The independently audited generic CU symbol is required"
#endif
using lie::hip_fixture::Buffer;
using lie::hip_fixture::Graph;
using lie::hip_fixture::Stream;
using lie::hip_fixture::check;
static constexpr unsigned Guard=16;
static_assert(sizeof(unsigned)==4&&sizeof(void*)==8);
static constexpr float GuardValue=-83.125f;
static constexpr const char *Names[]={
    "_ZN3lie8qwen_hip6vectorL14mul_mat_vec_q8ILi1ELb0ELi1ELb0ELb0ELb1ELi1ELb0EEEvPKvS4_PKNS_11hip_formats10block_q8_1EPfjjjj",
    LIE_GENERIC_Q8_CU_SYMBOL};
static constexpr std::array<std::array<unsigned,2>,9> Shapes{{
    {2560,6144},{2560,640},{2560,2560},{10240,2560},{512,2560},{128,2560},
    {13,96},{1,32},{17,544}}};
static void require(bool ok,const char *message) {
    if(!ok)throw std::runtime_error(message);
}
struct Event {
    hipEvent_t value=nullptr;
    Event(){check(hipEventCreate(&value));}
    ~Event(){if(value)lie::hip_fixture::cleanup(hipEventDestroy(value));}
    Event(const Event&)=delete;Event&operator=(const Event&)=delete;
};
static lie_qwen_vector_plan plan_for(unsigned m,unsigned k) {
    lie_qwen_vector_plan p{};
    require(lie_qwen_vector_native_plan_make(1,m,k,false,&p)&&
        p.route==LIE_QWEN_VECTOR_SINGLE&&p.threads==32,"Wrong native shape plan");
    return p;
}
struct Bank {
    lie_qwen_dense_request request;
    lie_qwen_vector_plan plan;
    size_t wbytes,xbytes;
    std::vector<unsigned char>w,x;
    std::vector<float>blank,reference,previous;
    Buffer dw,dx,da,db;
    unsigned pattern=0,bank=0;
    Bank(unsigned m,unsigned k,unsigned id):request{LIE_GGUF_Q8_0,k,m,1,false,0},
        plan(plan_for(m,k)),wbytes(size_t(m)*(k/32)*34),xbytes(size_t(plan.input_stride)*36),
        w(wbytes+2*Guard*34,0x5a),x(xbytes+2*Guard*36,0xa7),blank(m+2*Guard,GuardValue),
        dw(w.size()),dx(x.size()),da(blank.size()*4),db(blank.size()*4),bank(id) {
        std::fill(blank.begin()+Guard,blank.begin()+Guard+m,std::bit_cast<float>(0x7fc0a5a5u));
    }
    lie_q8_reference_view view() {
        return {w.data()+Guard*34,x.data()+Guard*36,wbytes,xbytes,request.k,request.m,plan.input_stride};
    }
    lie_q8_generic_cu_binding binding(unsigned arm)const {
        return {static_cast<const unsigned char*>(dw.data)+Guard*34,
            static_cast<const unsigned char*>(dx.data)+Guard*36,
            static_cast<float*>(arm?db.data:da.data)+Guard,wbytes,xbytes,size_t(request.m)*4};
    }
    void prepare(unsigned p,unsigned change=0) {
        pattern=p;auto v=view();
        require(lie_q8_reference_fixture_variant(&v,p,change,bank),"Fixture variant refused");
    }
    void upload(hipStream_t stream) {
        check(hipMemcpyAsync(dw.data,w.data(),w.size(),hipMemcpyHostToDevice,stream));
        check(hipMemcpyAsync(dx.data,x.data(),x.size(),hipMemcpyHostToDevice,stream));
        check(hipMemcpyAsync(da.data,blank.data(),blank.size()*4,hipMemcpyHostToDevice,stream));
        check(hipMemcpyAsync(db.data,blank.data(),blank.size()*4,hipMemcpyHostToDevice,stream));
    }
};
static void submit(const Bank&b,unsigned arm,hipStream_t stream) {
    auto io=b.binding(arm);lie_qwen_vector_plan p{};
    require(lie_q8_generic_cu_bind(&io,&b.request,true,&p),"Borrowed operand span refused");
    int result=arm?lie_qualify_q8_generic_cu(io.weights,io.input,io.output,&b.request,true,stream):
        lie_hip_qwen_q8_vector_native(io.weights,nullptr,io.input,io.output,b.request.m,1,b.request.k,stream);
    require(result==0,"Generic Q8 consumer enqueue failed");
}
static std::vector<float>download(const Bank&b,unsigned arm,hipStream_t stream) {
    std::vector<float>v(b.blank.size());
    check(hipMemcpyAsync(v.data(),arm?b.db.data:b.da.data,v.size()*4,hipMemcpyDeviceToHost,stream));
    check(hipStreamSynchronize(stream));return v;
}
static void immutable(const Bank&b,hipStream_t stream) {
    std::vector<unsigned char>w(b.w.size()),x(b.x.size());
    check(hipMemcpyAsync(w.data(),b.dw.data,w.size(),hipMemcpyDeviceToHost,stream));
    check(hipMemcpyAsync(x.data(),b.dx.data,x.size(),hipMemcpyDeviceToHost,stream));
    check(hipStreamSynchronize(stream));require(w==b.w&&x==b.x,"Immutable encoded operand changed");
}
struct Archive {
    gzFile file=nullptr;
    uint64_t records=0;
    explicit Archive(const char*path) {
        int fd=open(path,O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);
        require(fd>=0,"Output archive already exists or cannot be opened");
        file=gzdopen(fd,"wb1");if(!file){::close(fd);throw std::runtime_error("Cannot open gzip archive");}
    }
    void bytes(const void*p,size_t n) {
        require(n<=unsigned(INT_MAX)&&gzwrite(file,p,unsigned(n))==int(n),"Short full-array write");
    }
    uint64_t record(const Bank&b,unsigned kind,uint64_t reference,
        const std::vector<float>&a,const std::vector<float>&c,bool operands) {
        require(a.size()==b.blank.size()&&c.size()==a.size(),"Archive output shape differs");
        uint64_t header[]={records,kind,b.request.m,b.request.k,b.plan.input_stride,b.pattern,
            b.bank,reference,operands?b.w.size():0,operands?b.x.size():0,a.size(),0};
        bytes(header,sizeof header);
        if(operands){bytes(b.w.data(),b.w.size());bytes(b.x.data(),b.x.size());}
        bytes(a.data(),a.size()*4);bytes(c.data(),c.size()*4);return records++;
    }
    bool close(){if(!file)return false;int result=gzclose(file);file=nullptr;return result==Z_OK;}
    ~Archive(){if(file)gzclose(file);}
};
static void verify(Bank&b,const std::vector<float>&a,const std::vector<float>&c,
    bool changed,uint64_t&rows) {
    require(lie_q8_reference_parent_bits(a.data(),a.size(),c.data(),c.size()),"Full output bit parity failed");
    for(size_t i=0;i<a.size();++i)if(i<Guard||i>=Guard+b.request.m)
        require(a[i]==GuardValue,"Output guard changed");
    auto v=b.view();lie_q8_reference_result result{};
    require(lie_q8_reference_check(&v,c.data()+Guard,b.request.m,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_PASS&&
        result.rows_checked==b.request.m,"Full-row encoded FP64 witness failed");
    rows+=result.rows_checked;
    auto wrong=c;uint32_t bits=std::bit_cast<uint32_t>(wrong[Guard+b.request.m/2]);
    wrong[Guard+b.request.m/2]=std::bit_cast<float>(bits^1u);
    require(!lie_q8_reference_parent_bits(a.data(),a.size(),wrong.data(),wrong.size()),"One-bit output defect accepted");
    if(changed)require(!b.previous.empty()&&b.previous!=c,"Graph ignored changed activation");
    b.previous=c;
}
struct NodeBinding {Bank*bank;unsigned arm;};
static void inspect_graph(hipGraph_t graph,hipStream_t stream,unsigned graph_id,const std::vector<NodeBinding>&bindings) {
    require(!bindings.empty()&&bindings.size()<=3,"Graph binding scope differs");
    for(unsigned j=0;j<bindings.size();++j) {
        const auto&b=bindings[j];auto io=b.bank->binding(b.arm);
        std::printf("{\"graph_bank\":%u,\"slot\":%u,\"arm\":%u,\"m\":%u,\"k\":%u,\"bank\":%u,\"weights\":%llu,\"input\":%llu,\"output\":%llu,\"weight_bytes\":%zu,\"input_bytes\":%zu,\"output_bytes\":%zu,\"input_stride\":%u}\n",
            graph_id,j,b.arm,b.bank->request.m,b.bank->request.k,b.bank->bank,
            (unsigned long long)(uintptr_t)io.weights,(unsigned long long)(uintptr_t)io.input,
            (unsigned long long)(uintptr_t)io.output,io.weight_bytes,io.input_bytes,io.output_bytes,b.bank->plan.input_stride);
    }
    size_t count=0;check(hipGraphGetNodes(graph,nullptr,&count));require(count==bindings.size(),"Unexpected graph node count");
    std::vector<hipGraphNode_t>nodes(count);check(hipGraphGetNodes(graph,nodes.data(),&count));
    std::vector<unsigned>ids(count);unsigned seen=0;
    for(size_t i=0;i<count;++i) {
        hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"Non-kernel graph node");
        hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));
        const char*name=hipKernelNameRefByPtr(p.func,stream);require(name,"Graph has no symbol");
        uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z},block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};bool found=false;
        for(unsigned j=0;j<bindings.size();++j) {
            const auto&v=bindings[j];auto io=v.bank->binding(v.arm);
            if(!(seen&(1u<<j))&&!std::strcmp(name,Names[v.arm])&&
                lie_q8_generic_cu_graph_node(&io,&v.bank->request,true,v.arm,p.kernelParams,8,grid,block,p.sharedMemBytes)) {
                seen|=1u<<j;ids[i]=j;found=true;
                std::printf("{\"graph_node\":%u,\"slot\":%u,\"arm\":%u,\"m\":%u,\"k\":%u,\"bank\":%u,\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%zu,\"symbol\":\"%s\",\"arguments\":[",
                    graph_id,j,v.arm,v.bank->request.m,v.bank->request.k,v.bank->bank,
                    grid[0],grid[1],grid[2],block[0],block[1],block[2],size_t(p.sharedMemBytes),name);
                for(unsigned arg=0;arg<8;++arg) {
                    if(arg<4){uintptr_t value;std::memcpy(&value,p.kernelParams[arg],sizeof value);
                        std::printf("%s%llu",arg?",":"",(unsigned long long)value);}
                    else{uint32_t value;std::memcpy(&value,p.kernelParams[arg],sizeof value);std::printf(",%u",value);}
                }
                std::puts("]}");break;
            }
        }
        require(found,"Wrong graph kernel, bank, geometry or eight-argument contract");
    }
    require(seen==(1u<<bindings.size())-1,"Missing graph bank");
    size_t edges=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&edges));require(edges==count-1,"Graph edge count differs");
    std::vector<hipGraphNode_t>from(edges),to(edges);check(hipGraphGetEdges(graph,from.data(),to.data(),&edges));unsigned edge_mask=0;
    for(size_t i=0;i<edges;++i) {
        auto a=std::find(nodes.begin(),nodes.end(),from[i]),b=std::find(nodes.begin(),nodes.end(),to[i]);
        require(a!=nodes.end()&&b!=nodes.end(),"Unknown graph edge");
        unsigned x=ids[size_t(a-nodes.begin())],y=ids[size_t(b-nodes.begin())];
        require(y==x+1&&!(edge_mask&(1u<<x)),"Wrong graph dependency");edge_mask|=1u<<x;
        std::printf("{\"graph_edge\":%u,\"from\":%u,\"to\":%u}\n",graph_id,x,y);
    }
    require(edge_mask==(1u<<(count-1))-1,"Missing graph dependency");
}
static void capture(Graph&g,hipStream_t stream,unsigned graph_id,const std::vector<NodeBinding>&bindings) {
    check(hipStreamSynchronize(stream));
    check(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));bool capturing=true;
    try {
        for(const auto&b:bindings)submit(*b.bank,b.arm,stream);
        check(hipStreamEndCapture(stream,&g.value));capturing=false;
        inspect_graph(g.value,stream,graph_id,bindings);
        check(hipGraphInstantiate(&g.exec,g.value,nullptr,nullptr,0));
    }catch(...) {
        if(capturing){hipGraph_t abandoned=nullptr;lie::hip_fixture::cleanup(hipStreamEndCapture(stream,&abandoned));
            if(abandoned)lie::hip_fixture::cleanup(hipGraphDestroy(abandoned));}
        throw;
    }
}
struct Totals {unsigned numerical_pairs=0,changed_graph_replays=0,graphs=0,timing_rows=0;uint64_t rows=0;};
static Totals qualify(Archive&archive) {
    Stream stream;
    // All allocations stay alive until the catch path has drained this stream.
    std::vector<std::unique_ptr<Bank>>banks;
    std::vector<std::unique_ptr<Graph>>graphs;
    Event begin,end;Totals totals;
    auto bank=[&](unsigned m,unsigned k,unsigned id)->Bank&{
        banks.push_back(std::make_unique<Bank>(m,k,id));return *banks.back();};
    auto graph=[&]()->Graph&{graphs.push_back(std::make_unique<Graph>());++totals.graphs;return *graphs.back();};
    auto numerical=[&](Bank&b,bool changed,unsigned kind){
        auto a=download(b,0,stream.value),c=download(b,1,stream.value);
        uint64_t record=archive.record(b,kind,0,a,c,true); // Preserve failures before asserting.
        verify(b,a,c,changed,totals.rows);immutable(b,stream.value);++totals.numerical_pairs;
        std::printf("{\"numerical_record\":%llu,\"m\":%u,\"k\":%u,\"rows_checked\":%u,\"changed_graph\":%s}\n",
            (unsigned long long)record,b.request.m,b.request.k,b.request.m,changed?"true":"false");
        return record;
    };
    try {
        archive.bytes("LIEQ8G01",8);
        for(const auto&s:Shapes) {
            auto&b=bank(s[0],s[1],0);
            for(unsigned pattern=0;pattern<5;++pattern) {
                b.prepare(pattern);b.upload(stream.value);submit(b,0,stream.value);submit(b,1,stream.value);
                numerical(b,false,0);if(pattern==0)b.reference=b.previous;
            }
            b.prepare(0);b.upload(stream.value);b.previous=b.reference;
            auto&g=graph();capture(g,stream.value,totals.graphs-1,{{&b,0},{&b,1}});
            for(unsigned replay=1;replay<=3;++replay) {
                b.prepare(0,replay);b.upload(stream.value);check(hipGraphLaunch(g.exec,stream.value));
                numerical(b,true,1);++totals.changed_graph_replays;
            }
        }
        for(size_t shape=0;shape<6;++shape) {
            const auto&s=Shapes[shape];std::array<Bank*,3>rotating;std::array<uint64_t,3>references;
            for(unsigned i=0;i<3;++i) {
                auto&b=bank(s[0],s[1],i+1);rotating[i]=&b;b.prepare(0);b.upload(stream.value);
                submit(b,0,stream.value);submit(b,1,stream.value);references[i]=numerical(b,false,2);b.reference=b.previous;
            }
            std::array<Graph*,2>chains;
            for(unsigned arm=0;arm<2;++arm) {
                auto&g=graph();chains[arm]=&g;std::vector<NodeBinding>bindings;
                for(auto*b:rotating)bindings.push_back({b,arm});
                capture(g,stream.value,totals.graphs-1,bindings);
            }
            for(bool captured:{false,true})for(unsigned round=0;round<14;++round) {
                float elapsed[2]{};
                for(unsigned order=0;order<2;++order) {
                    unsigned arm=(round+order)%2;
                    auto invoke=[&]{if(captured)check(hipGraphLaunch(chains[arm]->exec,stream.value));
                        else for(auto*b:rotating)submit(*b,arm,stream.value);};
                    for(unsigned i=0;i<8;++i)invoke();
                    check(hipStreamSynchronize(stream.value));
                    check(hipEventRecord(begin.value,stream.value));for(unsigned i=0;i<32;++i)invoke();
                    check(hipEventRecord(end.value,stream.value));check(hipEventSynchronize(end.value));
                    check(hipEventElapsedTime(&elapsed[arm],begin.value,end.value));
                    require(std::isfinite(elapsed[arm])&&elapsed[arm]>0,"Invalid operator timing");
                }
                for(unsigned i=0;i<3;++i) {
                    auto&b=*rotating[i];auto a=download(b,0,stream.value),c=download(b,1,stream.value);
                    archive.record(b,captured?4:3,references[i],a,c,false);
                    require(lie_q8_reference_parent_bits(b.reference.data(),b.reference.size(),a.data(),a.size())&&
                        lie_q8_reference_parent_bits(b.reference.data(),b.reference.size(),c.data(),c.size()),"Timed complete output changed");
                }
                std::printf("{\"timing_round\":%u,\"m\":%u,\"k\":%u,\"graph\":%s,\"warmup\":%s,\"first\":%u,\"calls_per_arm\":96,\"conditioning_calls_per_arm\":24,\"native_ms\":%.9g,\"candidate_ms\":%.9g}\n",
                    round,s[0],s[1],captured?"true":"false",round<2?"true":"false",round%2,elapsed[0],elapsed[1]);
                ++totals.timing_rows;
            }
            for(auto*b:rotating)immutable(*b,stream.value);
        }
        check(hipStreamSynchronize(stream.value));
    }catch(...) {
        lie::hip_fixture::cleanup(hipStreamSynchronize(stream.value));throw;
    }
    return totals;
}
int main(int argc,char**argv) {
    if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
        std::puts("{\"operator\":\"generic-q8-cu-mode\",\"target\":\"gfx1151\",\"wave\":32,\"numerical_pairs\":90,\"full_FP64_rows\":204408,\"graphs\":21,\"changed_input_graph_replays\":27,\"timing_rows\":168,\"array_records\":594,\"model_inference\":false,\"performance_qualified\":false}");return 0;
    }
    if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
    try {
        require(std::endian::native==std::endian::little,"Archive requires little endian");
        const char *images=std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
        require(images&&*images,"Loaded-code image custody directory is required");
        Archive archive(argv[2]);hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
        require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&
            (device.gcnArchName[7]=='\0'||device.gcnArchName[7]==':')&&device.warpSize==32,"Unexpected device");
        auto totals=qualify(archive);bool closed=archive.close();
        bool passed=totals.numerical_pairs==90&&totals.rows==204408&&totals.graphs==21&&totals.changed_graph_replays==27&&
            totals.timing_rows==168&&archive.records==594&&closed&&!lie::hip_fixture::cleanup_failed;
        std::printf("{\"complete\":%s,\"numerical_pairs\":%u,\"full_FP64_rows\":%llu,\"graphs\":%u,\"changed_input_graph_replays\":%u,\"timing_rows\":%u,\"array_records\":%llu,\"archive_closed\":%s,\"model_inference\":false}\n",
            passed?"true":"false",totals.numerical_pairs,(unsigned long long)totals.rows,totals.graphs,
            totals.changed_graph_replays,totals.timing_rows,(unsigned long long)archive.records,closed?"true":"false");
        return passed?0:1;
    }catch(const std::exception&error) {
        std::fprintf(stderr,"Generic Q8 CU qualification failed: %s\n",error.what());return 1;
    }
}
