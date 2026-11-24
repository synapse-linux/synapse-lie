// SPDX-License-Identifier: MIT
// CPU-only fault injection into the actual C17 owner and host-only HIP bridge.
// Mock transport/launches are not GPU, numerical-attention or model evidence.
#include "attention-mask-observer.h"
#include "lie/hip_qwen_attention.h"
#include <hip/hip_runtime_api.h>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

extern "C" bool __wrap_lie_hip_qwen_attention_wmma(const float*,const float*,const void*,const void*,
    const uint32_t*,uint32_t,float*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,
    void*,bool,lie_attention_refusal*);
extern "C" hipError_t __wrap_hipLaunchKernel(const void*,dim3,dim3,void**,size_t,hipStream_t);
extern "C" int lie_diag_prefill_run(int,char**,int(*)(int,char**));

namespace {
enum Fault {
    None,Refusal,Missing,Duplicate,OriginalStatus,OriginalSymbol,OriginalQ,OriginalGate,
    OriginalK,OriginalV,OriginalMask,OriginalWords,OriginalOut,OriginalStart,OriginalRows,
    OriginalFirst,OriginalStream,OriginalGrid,OriginalBlock,OriginalLds,
    CounterSymbol,CounterMask,CounterOut,CounterRows,CounterStart,CounterWords,
    CounterGroups,CounterBytes,CounterStream,CounterGrid,CounterBlock,CounterLds,
    CounterStatus,CaptureActive,CaptureError,Allocate,Copy1,Copy2,Copy3,Copy4,
    ChangedMask,Guard,FreeError,SyncError
};
Fault fault=None;
unsigned checks=0,injected=0,calls=0,launches=0,copies=0,syncs=0,frees=0,allocations=0;
unsigned image_calls=0,client_calls=0;
int client_exit=0;
bool image_ok=true;
int original_tag,late_tag,counter_tag,stream_tag;
lie_attn_mask_view forwarded{};
lie_attention_refusal *forwarded_refusal=nullptr;
std::filesystem::path root;
std::vector<std::string> events;
constexpr const char *Early=
    "_ZN3lie8qwen_hip9attention25WmmaCausalAttentionKernelILj4ELj16ELb1ELb0ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj";
constexpr const char *Late=
    "_ZN3lie8qwen_hip9attention25WmmaCausalAttentionKernelILj4ELj16ELb1ELb1ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj";
constexpr const char *Counter=
    "_Z31LieAttentionMaskUnionDiagnosticPKjP31lie_diag_attention_union_counts29lie_diag_attention_union_plan";
void need(bool value) {++checks;assert(value);}
void reset(Fault f=None) {fault=f;calls=launches=copies=syncs=frees=allocations=0;events.clear();}
std::string read(const std::filesystem::path &p) {
    std::ifstream in(p,std::ios::binary);need(bool(in));
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
std::filesystem::path directory() {
    static unsigned serial=0;
    auto p=root/std::to_string(++serial);need(std::filesystem::create_directory(p));return p;
}
struct Fixture {
    std::filesystem::path path=directory();
    lie_attn_mask_config config={7,2050,1,1,{8192,0,0,0}};
    std::vector<uint32_t> mask=std::vector<uint32_t>(size_t(config.rows)*config.mask_words,0x01234567);
    std::array<float,8> q{},gate{},out{};
    std::array<uint16_t,8> k{},v{};
    lie_attention_refusal refusal{};
    lie_attn_mask_view view() {
        return {reinterpret_cast<uintptr_t>(q.data()),reinterpret_cast<uintptr_t>(gate.data()),
            reinterpret_cast<uintptr_t>(k.data()),reinterpret_cast<uintptr_t>(v.data()),
            reinterpret_cast<uintptr_t>(mask.data()),reinterpret_cast<uintptr_t>(out.data()),
            reinterpret_cast<uintptr_t>(&stream_tag),config.rows,config.depths[0]-config.rows,
            config.mask_words,24,2,256,4,false};
    }
    void start() {need(lie_attn_mask_start(path.c_str(),config));}
    bool call() {
        auto a=view();forwarded=a;forwarded_refusal=&refusal;
        return __wrap_lie_hip_qwen_attention_wmma(q.data(),gate.data(),k.data(),v.data(),mask.data(),
            a.mask_words,out.data(),a.rows,a.start,a.heads,a.kv_heads,a.dim,a.ratio,
            reinterpret_cast<void*>(a.stream),false,&refusal);
    }
};
int client(int,char**) {++client_calls;return client_exit;}
}

extern "C" hipError_t hipMalloc(void **out,size_t bytes) {
    events.push_back("allocate");++allocations;if(fault==Allocate)return hipErrorOutOfMemory;
    *out=std::malloc(bytes);assert(*out);return hipSuccess;
}
extern "C" hipError_t hipFree(void *p) {
    events.push_back("free");++frees;std::free(p);return fault==FreeError?hipErrorInvalidValue:hipSuccess;
}
extern "C" hipError_t hipMemcpyAsync(void *out,const void *in,size_t n,hipMemcpyKind,hipStream_t s) {
    events.push_back("copy");assert(reinterpret_cast<uintptr_t>(s)==forwarded.stream);++copies;
    if(fault>=Copy1&&fault<=Copy4&&copies==unsigned(fault-Copy1+1))return hipErrorInvalidValue;
    std::memcpy(out,in,n);return hipSuccess;
}
extern "C" hipError_t hipStreamSynchronize(hipStream_t s) {
    events.push_back("wait");assert(reinterpret_cast<uintptr_t>(s)==forwarded.stream);++syncs;
    return fault==SyncError?hipErrorInvalidValue:hipSuccess;
}
extern "C" hipError_t hipStreamIsCapturing(hipStream_t s,hipStreamCaptureStatus *out) {
    events.push_back("capture");assert(reinterpret_cast<uintptr_t>(s)==forwarded.stream);
    *out=fault==CaptureActive?hipStreamCaptureStatusActive:hipStreamCaptureStatusNone;
    return fault==CaptureError?hipErrorInvalidValue:hipSuccess;
}
extern "C" const char *hipKernelNameRefByPtr(const void *fn,hipStream_t) {
    if(fn==&original_tag||fn==&late_tag)return fault==OriginalSymbol?"wrong-original":fn==&late_tag?Late:Early;
    if(fn==&counter_tag)return fault==CounterSymbol?"wrong-counter":Counter;
    return nullptr;
}
extern "C" hipError_t __real_hipLaunchKernel(const void *fn,dim3,dim3,void**,size_t,hipStream_t) {
    events.push_back(fn==&counter_tag?"counter":"original");++launches;
    if(((fn==&original_tag||fn==&late_tag)&&fault==OriginalStatus)||(fn==&counter_tag&&fault==CounterStatus))
        return hipErrorInvalidValue;
    return hipSuccess;
}
extern "C" bool __real_lie_hip_qwen_attention_wmma(const float *q,const float *gate,
    const void *k,const void *v,const uint32_t *mask,uint32_t words,float *out,uint32_t rows,
    uint32_t start,uint32_t heads,uint32_t kv_heads,uint32_t dim,uint32_t ratio,void *s,
    bool last,lie_attention_refusal *refusal) {
    events.push_back("entry");++calls;
    need(reinterpret_cast<uintptr_t>(q)==forwarded.q&&reinterpret_cast<uintptr_t>(gate)==forwarded.gate&&
        reinterpret_cast<uintptr_t>(k)==forwarded.k&&reinterpret_cast<uintptr_t>(v)==forwarded.v&&
        reinterpret_cast<uintptr_t>(mask)==forwarded.mask&&reinterpret_cast<uintptr_t>(out)==forwarded.out&&
        reinterpret_cast<uintptr_t>(s)==forwarded.stream&&words==forwarded.mask_words&&rows==forwarded.rows&&
        start==forwarded.start&&heads==forwarded.heads&&kv_heads==forwarded.kv_heads&&dim==forwarded.dim&&
        ratio==forwarded.ratio&&last==forwarded.last_only&&refusal==forwarded_refusal);
    if(fault==Refusal)return false;
    if(fault==Missing)return true;
    uint32_t first=0;dim3 grid((rows+3)/4,2,1),block(256);size_t lds=0;
    if(fault==OriginalQ)++q;if(fault==OriginalGate)++gate;
    if(fault==OriginalK)k=static_cast<const uint16_t*>(k)+1;
    if(fault==OriginalV)v=static_cast<const uint16_t*>(v)+1;
    if(fault==OriginalMask)++mask;if(fault==OriginalWords)++words;
    if(fault==OriginalOut)++out;if(fault==OriginalStart)++start;
    if(fault==OriginalRows)++rows;if(fault==OriginalFirst)++first;
    if(fault==OriginalStream)s=nullptr;if(fault==OriginalGrid)++grid.y;
    if(fault==OriginalBlock)++block.x;if(fault==OriginalLds)lds=4;
    void *args[]={&q,&gate,&k,&v,&mask,&words,&out,&start,&rows,&first};
    const auto *function=forwarded.start>=65536?&late_tag:&original_tag;
    const auto status=__wrap_hipLaunchKernel(function,grid,block,args,lds,static_cast<hipStream_t>(s));
    need(status==(fault==OriginalStatus?hipErrorInvalidValue:hipSuccess));
    if(fault==Duplicate)
        need(__wrap_hipLaunchKernel(function,grid,block,args,lds,static_cast<hipStream_t>(s))==hipSuccess);
    return true;
}
extern "C" int lie_diag_attention_union_submit(const lie_diag_attention_union_view *v,
    lie_diag_attention_union_counts *output,size_t bytes,void *s) {
    lie_diag_attention_union_plan p{};assert(lie_diag_attention_union_plan_make(v,output,bytes,&p));
    // Independent bit-at-a-time integer oracle for mock device transport.
    for(uint32_t group=0;group<p.groups;++group)for(uint32_t which=0;which<7;++which) {
        const uint32_t first=group*4+(which<4?which:which<6?2*(which-4):0);
        const uint32_t width=which<4?1:which<6?2:4;
        const uint32_t end=first+width<p.rows?first+width:p.rows;
        uint32_t total=0;
        if(first<p.rows)for(uint32_t b=0;b<(p.start_pos+end+3)/4;++b) {
            bool live=b>=(p.start_pos+first+1)/4;
            for(uint32_t row=first;row<end;++row)live|=((v->mask[size_t(row)*p.mask_words+b/32]>>(b%32))&1)!=0;
            total+=live;
        }
        output[group].blocks[which]=total;
    }
    if(fault==Guard)reinterpret_cast<uint32_t*>(output)[p.groups*7]^=1;
    if(fault==ChangedMask)const_cast<uint32_t*>(v->mask)[0]^=1;
    const uint32_t *mask=v->mask;dim3 grid(p.groups),block(32);size_t lds=0;
    if(fault==CounterMask)++mask;if(fault==CounterOut)++output;
    if(fault==CounterRows)++p.rows;if(fault==CounterStart)++p.start_pos;
    if(fault==CounterWords)++p.mask_words;if(fault==CounterGroups)++p.groups;
    if(fault==CounterBytes)++p.output_bytes;if(fault==CounterStream)s=nullptr;
    if(fault==CounterGrid)++grid.x;if(fault==CounterBlock)++block.x;
    if(fault==CounterLds)lds=4;
    void *args[]={&mask,&output,&p};
    const auto status=__wrap_hipLaunchKernel(&counter_tag,grid,block,args,lds,static_cast<hipStream_t>(s));
    need(status==(fault==CounterStatus?hipErrorInvalidValue:hipSuccess));
    // This matches the qualified submit ABI: enqueue wrapper returns0, while
    // the observed actual hipLaunchKernel result is independently checked.
    return 0;
}
extern "C" bool lie_attn_mask_capture_modules(const char*) {++image_calls;return image_ok;}

int main(int argc,char **argv) {
    if(argc==3&&!std::strcmp(argv[1],"--archive")) {
        root=argv[2];need(std::filesystem::is_directory(root));Fixture a;
        a.config.layers=2;a.config.depth_count=2;a.config.depths[1]=262144;
        reset();a.start();
        for(uint32_t depth:{8192u,262144u})for(unsigned layer=0;layer<2;++layer) {
            a.config.depths[0]=depth;need(a.call());
        }
        need(lie_attn_mask_finish(0)==0);return 0;
    }
    need(argc==1);
    char temporary[]="/tmp/lie-attention-observer-XXXXXX";need(mkdtemp(temporary)!=nullptr);root=temporary;
    need(unsetenv("LIE_DIAG_ATTN_MASK_DIRECTORY")==0);need(unsetenv("LIE_DIAG_PREFILL_BOUNDARIES")==0);
    for(int code:{0,7,19}) {
        client_exit=code;client_calls=0;
        need(lie_diag_prefill_run(0,nullptr,client)==code&&client_calls==1&&!lie_attn_mask_enabled());
    }
    need(lie_diag_prefill_run(0,nullptr,nullptr)==1);
    need(setenv("LIE_DIAG_PREFILL_BOUNDARIES","1",1)==0);client_calls=0;
    need(lie_diag_prefill_run(0,nullptr,client)==1&&client_calls==0);
    need(unsetenv("LIE_DIAG_PREFILL_BOUNDARIES")==0);
    {Fixture f;reset();need(f.call());need(calls==1&&launches==1&&!copies&&!allocations&&!syncs);}
    for(Fault f:{None,Refusal,Missing,Duplicate,OriginalStatus,OriginalSymbol,OriginalQ,OriginalGate,
        OriginalK,OriginalV,OriginalMask,OriginalWords,OriginalOut,OriginalStart,OriginalRows,
        OriginalFirst,OriginalStream,OriginalGrid,OriginalBlock,OriginalLds,CounterSymbol,
        CounterMask,CounterOut,CounterRows,CounterStart,CounterWords,CounterGroups,CounterBytes,
        CounterStream,CounterGrid,CounterBlock,CounterLds,CounterStatus,CaptureActive,CaptureError,
        Allocate,Copy1,Copy2,Copy3,Copy4,ChangedMask,Guard,FreeError}) {
        Fixture a;reset(f);a.start();const auto before=a.mask;
        need(a.call()==(f!=Refusal));need(calls==1);
        need(lie_attn_mask_finish(0)==(f==None?0:1));need(!lie_attn_mask_enabled());
        const auto meta=read(a.path/"masks.meta.json");
        need(meta.find(f==None?"\"complete\":true":"\"complete\":false")!=std::string::npos);
        if(f==None) {
            need(launches==2&&copies==4&&syncs==1&&allocations==1&&frees==1&&a.mask==before);
            need(events==std::vector<std::string>{"capture","entry","original","allocate",
                "copy","copy","counter","copy","copy","wait","free"});
        }
        else {++injected;need(lie_attn_mask_error()!=0);}
    }
    // Late specialization and all production depths; two call ordinals/depth.
    {Fixture a;a.config.layers=2;a.config.depth_count=4;a.config.depths[1]=32768;
        a.config.depths[2]=131072;a.config.depths[3]=262144;reset();a.start();
        for(uint32_t depth:{8192u,32768u,131072u,262144u})for(unsigned layer=0;layer<2;++layer) {
            a.config.depths[0]=depth;need(a.call());
        }
        need(calls==8&&launches==16&&lie_attn_mask_finish(0)==0);
    }
    // Invalid selected shapes, missing records, wrong owner and stale tickets.
    {Fixture a;auto c=a.config;c.depths[0]=262145;need(!lie_attn_mask_start(a.path.c_str(),c));}
    {Fixture a;reset();a.start();a.config.mask_words-=1;need(a.call());need(calls==1);
        need(lie_attn_mask_finish(23)==23&&lie_attn_mask_error()==LIE_ATTN_MASK_SCOPE);}
    uint64_t stale=0;
    {Fixture a;reset();a.start();lie_attn_mask_ticket t{};need(lie_attn_mask_begin(a.view(),&t));stale=t.sequence;
        need(lie_attn_mask_finish(0)==1&&lie_attn_mask_enabled());
        std::thread foreign([&] {assert(!lie_attn_mask_complete(t.sequence,0));});foreign.join();
        need(lie_attn_mask_error()==LIE_ATTN_MASK_INCOMPLETE);
        need(!lie_attn_mask_complete(t.sequence,1));need(lie_attn_mask_finish(7)==7&&!lie_attn_mask_enabled());}
    {Fixture a;reset();a.start();lie_attn_mask_ticket t{};need(lie_attn_mask_begin(a.view(),&t));
        need(t.sequence>stale);need(!lie_attn_mask_complete(stale,0));
        need(!lie_attn_mask_complete(t.sequence,1));need(lie_attn_mask_finish(0)==1);}
    {Fixture a;reset();a.start();need(lie_attn_mask_finish(0)==1);
        need(lie_attn_mask_error()==LIE_ATTN_MASK_INCOMPLETE);
        const auto preserved=read(a.path/"masks.bin");
        need(!lie_attn_mask_start(a.path.c_str(),a.config));
        need(read(a.path/"masks.bin")==preserved&&!lie_attn_mask_enabled());}
    {Fixture a;reset();a.start();lie_attn_mask_ticket t{};need(lie_attn_mask_begin(a.view(),&t));
        std::thread foreign([&] {assert(!lie_attn_mask_complete(t.sequence,0));});foreign.join();
        need(lie_attn_mask_error()==LIE_ATTN_MASK_OWNER);
        need(!lie_attn_mask_complete(t.sequence,1));need(lie_attn_mask_finish(0)==1);}
    {Fixture a;need(setenv("LIE_DIAG_ATTN_MASK_DIRECTORY",a.path.c_str(),1)==0);client_exit=7;client_calls=0;
        need(lie_diag_prefill_run(0,nullptr,client)==7&&client_calls==1&&image_calls==0);
        need(unsetenv("LIE_DIAG_ATTN_MASK_DIRECTORY")==0);}
    {Fixture a;need(setenv("LIE_DIAG_ATTN_MASK_DIRECTORY",a.path.c_str(),1)==0);client_exit=0;client_calls=0;
        image_ok=false;need(lie_diag_prefill_run(0,nullptr,client)==1&&client_calls==1&&image_calls==1);
        need(lie_attn_mask_error()==LIE_ATTN_MASK_MODULE);
        need(unsetenv("LIE_DIAG_ATTN_MASK_DIRECTORY")==0);image_ok=true;}
    // A failed sync cannot authorize releasing asynchronous borrowed buffers.
    // Deliberately retained child-only storage ends with the child process.
    const pid_t child=fork();need(child>=0);
    if(child==0) {
        Fixture a;reset(SyncError);a.start();assert(a.call());
        assert(calls==1&&syncs==1&&frees==0&&lie_attn_mask_error()==LIE_ATTN_MASK_TRANSPORT);
        assert(lie_attn_mask_finish(0)==1&&lie_attn_mask_enabled());_exit(0);
    }
    int status=0;need(waitpid(child,&status,0)==child&&WIFEXITED(status)&&WEXITSTATUS(status)==0);
    std::filesystem::remove_all(root);
    std::printf("attention-mask observer: %u CPU checks; %u injected bridge failures; GPU/model used: false\n",checks,injected);
    return 0;
}
