// SPDX-License-Identifier: MIT
// Full synthetic Q/gate/K/V qualifier. No model access or normal selector.
#include "attention-fixed-shape-oracle.h"
#include "hc-fixture-resources.hpp"
#include "capture-loaded-hip-code.hpp"
extern "C" {
#include "artifact_sha256.h"
bool lie_hip_qwen_attention_fixed_shape_probe(const void*,const void*,
    const lie_qwen_attention_projection_output*,uint32_t,void*);
}
#include <zlib.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include "attention-fixed-shape-symbols.h"

namespace {
constexpr unsigned G=32, Classes=3;
struct Case {unsigned rows,position,bank,rope;};
constexpr Case Cases[]={{1024,0,0,0},{1025,1,1,1},{2048,0,2,2},
    {2049,262144,0,1},{4096,4096,1,0},{6144,131072,2,2},{8192,262144,0,2}};
template<class T>std::string digest(const std::vector<T>&v) {
    lie_artifact_sha256 s;char text[65];lie_artifact_sha256_init(&s);
    lie_artifact_sha256_update(&s,v.data(),v.size()*sizeof(T));
    lie_artifact_sha256_finish(&s,text);return text;
}
void archive(gzFile f,const void*p,size_t n) {
    auto*b=static_cast<const unsigned char*>(p);
    while(n){unsigned chunk=unsigned(std::min(n,size_t(1<<24)));
        require(gzwrite(f,b,chunk)==int(chunk),"Attention archive write");b+=chunk;n-=chunk;}
}
template<class T>void archive(gzFile f,const std::vector<T>&v){archive(f,v.data(),v.size()*sizeof(T));}
uint16_t raw_half(int32_t n) {
    unsigned u=unsigned(n<0?-n:n);if(!u)return 0;
    const unsigned sign=n<0?0x8000:0;
    if(u<32)return uint16_t(sign|(u<<5));
    const unsigned b=31u-unsigned(std::countl_zero(u));
    unsigned exponent=b-4, significand;
    if(b<=10)significand=u<<(10-b);
    else {const unsigned shift=b-10,tail=u&((1u<<shift)-1),half=1u<<(shift-1);
        significand=u>>shift;if(tail>half||(tail==half&&(significand&1)))++significand;}
    if(significand==2048){significand=1024;++exponent;}
    return uint16_t(sign|(exponent<<10)|(significand&1023));
}
using Raw=std::vector<int32_t>;
std::map<unsigned,Raw> raw_cache;
const Raw& reference(unsigned wb,unsigned xb) {
    const unsigned key=wb*3+xb;auto found=raw_cache.find(key);
    if(found!=raw_cache.end())return found->second;
    Raw values(size_t(Classes)*LIE_AQ_M);
    for(unsigned token=0;token<Classes;++token)for(unsigned col=0;col<LIE_AQ_M;++col)
        require(lie_aq_raw_numerator(wb,xb,col,token,&values[size_t(token)*LIE_AQ_M+col]),"Attention raw reference");
    return raw_cache.emplace(key,std::move(values)).first->second;
}
struct Outputs {float*q=nullptr,*g=nullptr;uint16_t*k=nullptr,*v=nullptr;};
struct HostOutputs {std::vector<float>q,g;std::vector<uint16_t>k,v;};
struct Trial {
    Case c;Owned own;std::vector<uint8_t>w;std::vector<uint16_t>x;
    std::vector<float>qgamma,kgamma,frequencies;
    std::vector<int32_t>positions;std::vector<uint32_t>position;
    std::vector<float>blankq;std::vector<uint16_t>blankkv;
    uint8_t*dw=nullptr;uint16_t*dx=nullptr;float*dqg=nullptr,*dkg=nullptr,*df=nullptr;
    int32_t*dp=nullptr;uint32_t*dposition=nullptr;lie_qwen_device_rope*dr=nullptr;
    lie_qwen_device_rope host_rope=lie_qwen_device_rope_default(),device_rope=lie_qwen_device_rope_default();
    std::array<Outputs,2>outputs{};unsigned kvrows=0,padded=0;
    explicit Trial(Case value):c(value){}
    lie_aq_binding binding(unsigned arm)const {
        lie_aq_binding b{};b.rows=c.rows;b.position_value=c.position;
        // The three allocated post-tail canary rows remain in the borrowed
        // spans/whole-array checks; they are not logical context capacity.
        b.kv_rows=c.position+c.rows;
        b.theta=10000;b.eps=0.00001f;b.rope_value=device_rope;
        b.views[LIE_AQ_WEIGHTS]={dw+64,w.size()-128};b.views[LIE_AQ_INPUT]={dx+G,size_t(c.rows)*2560*2};
        b.views[LIE_AQ_Q_GAMMA]={dqg,1024};b.views[LIE_AQ_K_GAMMA]={dkg,1024};
        b.views[LIE_AQ_QUERY]={outputs[arm].q+G,size_t(padded)*6144*4};
        b.views[LIE_AQ_GATE]={outputs[arm].g+G,size_t(padded)*6144*4};
        b.views[LIE_AQ_KEYS]={outputs[arm].k+G,size_t(kvrows)*512*2};
        b.views[LIE_AQ_VALUES]={outputs[arm].v+G,size_t(kvrows)*512*2};
        b.views[LIE_AQ_POSITION]={dposition,4};
        if(dr){b.views[LIE_AQ_ROPE]={dr,sizeof(*dr)};b.views[LIE_AQ_ROPE_POSITIONS]={dp,positions.size()*4};
            if(df)b.views[LIE_AQ_ROPE_FREQUENCIES]={df,128};}
        else b.rope_value=lie_qwen_device_rope_default();
        return b;
    }
    void launch(unsigned arm) {
        const auto b=binding(arm);require(lie_aq_valid(&b),"Attention borrowed binding");
        const lie_qwen_attention_projection_output o={dqg,dkg,outputs[arm].q+G,outputs[arm].g+G,
            outputs[arm].k+G,outputs[arm].v+G,dposition,b.theta,b.eps,dr};
        require(arm?lie_hip_qwen_attention_fixed_shape_probe(dw+64,dx+G,&o,c.rows,own.stream):
            lie_hip_qwen_f16_attention(dw+64,dx+G,&o,c.rows,own.stream),"Attention enqueue refused");
        check(hipGetLastError());
    }
    void reset() {for(auto o:outputs){put(o.q,blankq);put(o.g,blankq);put(o.k,blankkv);put(o.v,blankkv);}}
    HostOutputs read(unsigned arm)const {auto o=outputs[arm];return{get(o.q,blankq.size()),get(o.g,blankq.size()),get(o.k,blankkv.size()),get(o.v,blankkv.size())};}
    void inputs(unsigned bank) {
        for(unsigned t=0;t<c.rows;++t)for(unsigned k=0;k<2560;++k)x[G+size_t(t)*2560+k]=lie_aq_input_word(bank,t%Classes,k);
        put(dx,x);
    }
    void init() {
        check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
        padded=(c.rows+127)/128*128+1;kvrows=c.position+c.rows+3;
        w.assign(size_t(13312)*80*34+128,0x5a);require(lie_aq_fill_weights(w.data()+64,w.size()-128,c.bank),"Attention weights");
        x.assign(size_t(c.rows)*2560+2*G,0x3555);qgamma.resize(256);kgamma.resize(256);
        for(unsigned i=0;i<256;++i){qgamma[i]=lie_aq_gamma(c.bank,i,false);kgamma[i]=lie_aq_gamma(c.bank,i,true);}
        position={c.position};blankq.assign(size_t(padded)*6144+2*G,-83.125f);
        blankkv.assign(size_t(kvrows)*512+2*G,0x7e55);
        dw=own.take<uint8_t>(w.size());dx=own.take<uint16_t>(x.size());
        dqg=own.take<float>(256);dkg=own.take<float>(256);dposition=own.take<uint32_t>(1);
        put(dw,w);put(dqg,qgamma);put(dkg,kgamma);put(dposition,position);
        for(auto&o:outputs){o.q=own.take<float>(blankq.size());o.g=own.take<float>(blankq.size());
            o.k=own.take<uint16_t>(blankkv.size());o.v=own.take<uint16_t>(blankkv.size());}
        if(c.rope){
            host_rope.prefix_length=c.position+c.rows/2;host_rope.delta=-17;
            positions.resize(size_t(host_rope.prefix_length)*3);
            for(unsigned i=0;i<host_rope.prefix_length;++i){positions[size_t(i)*3]=int32_t(i);positions[size_t(i)*3+1]=-int32_t(i)-7;positions[size_t(i)*3+2]=int32_t(i/2)+23;}
            host_rope.positions=positions.data();dp=own.take<int32_t>(positions.size());put(dp,positions);
            if(c.rope==2){frequencies.resize(32);for(unsigned i=0;i<32;++i)frequencies[i]=lie_aq_frequency(c.bank,i);
                df=own.take<float>(32);put(df,frequencies);host_rope.lie_frequencies=frequencies.data();host_rope.lie_rotary_dim=64;host_rope.lie_attention=1.125f;}
            device_rope=host_rope;device_rope.positions=dp;device_rope.lie_frequencies=df;
            dr=own.take<lie_qwen_device_rope>(1);put(dr,std::vector<lie_qwen_device_rope>{device_rope});
        }
        reset();inputs(c.bank);
    }
    void immutable()const {
        require(unchanged(dw,w)&&unchanged(dx,x)&&unchanged(dqg,qgamma)&&unchanged(dkg,kgamma)&&unchanged(dposition,position),"Attention immutable payload changed");
        if(dp)require(unchanged(dp,positions),"Attention mRoPE positions changed");
        if(df)require(unchanged(df,frequencies),"Attention frequencies changed");
        if(dr)require(unchanged(dr,std::vector<lie_qwen_device_rope>{device_rope}),"Attention RoPE descriptor changed");
    }
};
void graph(Trial&t,hipGraph_t g,unsigned arm) {
    size_t n=0;check(hipGraphGetNodes(g,nullptr,&n));require(n==1,"Attention graph count");hipGraphNode_t node=nullptr;check(hipGraphGetNodes(g,&node,&n));
    hipGraphNodeType type{};check(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Attention graph type");
    hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));
    const char*symbol=hipKernelNameRefByPtr(p.func,t.own.stream);require(symbol&&p.kernelParams,"Attention graph symbol/ABI");
    require(!std::strcmp(symbol,arm?AttentionPrivateSymbol:AttentionNativeSymbol),"Attention graph exact variant");
    const uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z},block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};
    const auto binding=t.binding(arm);
    require(lie_aq_graph_node(&binding,p.kernelParams,12,grid,block,p.sharedMemBytes),"Attention graph full arguments");
    size_t edges=0;check(hipGraphGetEdges(g,nullptr,nullptr,&edges));require(!edges,"Attention graph unexpected edge");
    std::printf("{\"graph\":true,\"rows\":%u,\"arm\":%u,\"symbol\":\"%s\",\"arguments\":12,\"argument_bytes\":160,\"descriptor_bytes\":72,\"grid\":[%u,52,1],\"block\":[256,1,1]}\n",t.c.rows,arm,symbol,p.gridDim.x);
}
struct Errors {
    double q=0,k=0,g=0,v=0;
    uint64_t checked=0,native_gate_v=0,untouched=0,gate_different=0,v_different=0;
};
Errors outputs(Trial&t,const HostOutputs& a,const HostOutputs& b,unsigned xb) {
    require(equal(a.q,b.q)&&equal(a.g,b.g)&&a.k==b.k&&a.v==b.v,"Attention full native/candidate mismatch");
    Errors errors;const auto&raw=reference(t.c.bank,xb);
    const lie_aq_reference_rope rp={t.dr?&t.host_rope:nullptr,t.positions.size(),t.frequencies.size()};
    for(unsigned token=0;token<t.c.rows;++token)for(unsigned head=0;head<52;++head) {
        lie_aq_reference_head ref{};
        require(lie_aq_reference_epilogue(raw.data()+size_t(token%Classes)*13312+head*256,head,t.c.position+token,
            head>=48?t.kgamma.data():t.qgamma.data(),0.00001f,10000,rp,&ref),"Attention FP64 oracle refused");
        for(unsigned col=0;col<256;++col) {
            const size_t qi=G+size_t(token)*6144+ref.head*256+col;
            const size_t ki=G+size_t(t.c.position+token)*512+ref.head*256+col;
            const int32_t exact=raw[size_t(token%Classes)*13312+head*256+col];
            if(ref.role==LIE_AQ_QUERY_ROLE){require(std::isfinite(a.q[qi])&&a.q[qi]!=t.blankq[qi],"Attention nonfinite/unwritten Q");errors.q=std::max(errors.q,std::abs(double(a.q[qi])-ref.values[col]));}
            else if(ref.role==LIE_AQ_KEY_ROLE){const double key=lie_aq_reference_half(a.k[ki]);require(std::isfinite(key),"Attention nonfinite K");errors.k=std::max(errors.k,std::abs(key-ref.values[col]));}
            else if(ref.role==LIE_AQ_GATE_ROLE){
                require(std::isfinite(a.g[qi])&&a.g[qi]!=t.blankq[qi],"Attention nonfinite/unwritten gate");
                const auto actual=std::bit_cast<uint32_t>(a.g[qi]);
                const float expected=float(double(exact)/524288.0);
                const auto expected_bits=std::bit_cast<uint32_t>(expected);
                errors.g=std::max(errors.g,std::abs(double(a.g[qi])-double(expected)));
                errors.gate_different+=actual!=expected_bits;
                ++errors.native_gate_v;}
            else {
                const double actual=lie_aq_reference_half(a.v[ki]);
                require(std::isfinite(actual),"Attention nonfinite/unwritten V");
                const uint16_t expected=raw_half(exact);
                errors.v=std::max(errors.v,std::abs(actual-lie_aq_reference_half(expected)));
                errors.v_different+=a.v[ki]!=expected;
                ++errors.native_gate_v;}
            ++errors.checked;
        }
    }
    for(size_t i=0;i<a.q.size();++i)if(i<G||i>=G+size_t(t.c.rows)*6144){require(a.q[i]==t.blankq[i]&&a.g[i]==t.blankq[i],"Attention query/gate tail clobber");errors.untouched+=2;}
    for(size_t i=0;i<a.k.size();++i)if(i<G+size_t(t.c.position)*512||i>=G+size_t(t.c.position+t.c.rows)*512){require(a.k[i]==t.blankkv[i]&&a.v[i]==t.blankkv[i],"Attention untouched KV clobber");errors.untouched+=2;}
    return errors;
}
void save(gzFile f,const Trial&t,const HostOutputs&a,const HostOutputs&b,unsigned epoch) {
    const uint64_t header[]={t.c.rows,t.c.position,t.c.bank,t.c.rope,epoch,a.q.size(),a.k.size(),G};archive(f,header,sizeof(header));
    // Lossless export-only head-major order keeps periodic synthetic rows in
    // the compressor window. Device storage, checks and timed work stay native.
    for(const auto*out:{&a,&b}){
        for(const auto*values:{&out->q,&out->g}) {
            archive(f,values->data(),G*4);
            for(unsigned head=0;head<24;++head)for(unsigned row=0;row<t.padded;++row)
                archive(f,values->data()+G+size_t(row)*6144+head*256,256*4);
            archive(f,values->data()+values->size()-G,G*4);
        }
        archive(f,out->k);archive(f,out->v);}
}
void run_case(Case c,gzFile f) {
    Trial t(c);bool retired=false;
    try {
        t.init();std::array<hipGraphExec_t,2>execs{};
        for(unsigned arm=0;arm<2;++arm){hipGraph_t g=nullptr;check(hipStreamBeginCapture(t.own.stream,hipStreamCaptureModeThreadLocal));t.launch(arm);check(hipStreamEndCapture(t.own.stream,&g));t.own.graphs.push_back(g);graph(t,g,arm);check(hipGraphInstantiate(&execs[arm],g,nullptr,nullptr,0));t.own.execs.push_back(execs[arm]);}
        std::string before;
        for(unsigned epoch=0;epoch<2;++epoch){const unsigned xb=(c.bank+epoch)%3;t.inputs(xb);t.reset();
            if(!epoch){t.launch(0);t.launch(1);}else for(auto e:execs)check(hipGraphLaunch(e,t.own.stream));
            check(hipStreamSynchronize(t.own.stream));auto a=t.read(0),b=t.read(1);
            // Preserve full arrays even when a subsequent numerical gate fails.
            save(f,t,a,b,epoch);
            const auto e=outputs(t,a,b,xb);t.immutable();
            const auto now=digest(a.g);require(epoch==0||before!=now,"Attention changed-input replay stale");before=now;
            std::printf("{\"numerics\":true,\"exactness_class\":\"exact-to-parent\",\"independent_raw_FP64_diagnostic_only\":true,\"rows\":%u,\"position\":%u,\"bank\":%u,\"rope\":%u,\"epoch\":%u,\"all_values_checked\":%llu,\"native_gate_V_values_checked\":%llu,\"untouched_values\":%llu,\"native_candidate_bits_equal\":true,\"q_max_FP64_error\":%.17g,\"k_max_FP64_error\":%.17g,\"gate_max_FP64_error\":%.17g,\"v_max_literal_half_error\":%.17g,\"gate_literal_different_values\":%llu,\"v_literal_half_different_values\":%llu,\"gate_sha256\":\"%s\",\"query_sha256\":\"%s\",\"input_sha256\":\"%s\",\"weights_sha256\":\"%s\",\"immutable_inputs_checked\":true}\n",c.rows,c.position,c.bank,c.rope,epoch,(unsigned long long)e.checked,(unsigned long long)e.native_gate_v,(unsigned long long)e.untouched,e.q,e.k,e.g,e.v,(unsigned long long)e.gate_different,(unsigned long long)e.v_different,now.c_str(),digest(a.q).c_str(),digest(t.x).c_str(),digest(t.w).c_str());std::fflush(stdout);
        }
        hipEvent_t start=nullptr,end=nullptr;check(hipEventCreate(&start));check(hipEventCreate(&end));t.own.events.push_back(start);t.own.events.push_back(end);
        for(unsigned round=0;round<6;++round)for(unsigned order=0;order<2;++order){const unsigned arm=(round%2+order)%2;
            for(unsigned n=0;n<8;++n)check(hipGraphLaunch(execs[arm],t.own.stream));check(hipStreamSynchronize(t.own.stream));
            check(hipEventRecord(start,t.own.stream));for(unsigned n=0;n<8;++n)check(hipGraphLaunch(execs[arm],t.own.stream));check(hipEventRecord(end,t.own.stream));check(hipEventSynchronize(end));float ms=0;check(hipEventElapsedTime(&ms,start,end));
            require(std::isfinite(ms)&&ms>0,"Attention timing sample");
            std::printf("{\"timing\":true,\"rows\":%u,\"round\":%u,\"order\":%u,\"arm\":%u,\"warmup_round\":%s,\"replays\":8,\"prewarm_replays\":8,\"complete_operator_ms\":%.9g}\n",c.rows,round,order,arm,round<2?"true":"false",ms);std::fflush(stdout);
        }
        auto a=t.read(0),b=t.read(1);outputs(t,a,b,(c.bank+1)%3);t.immutable();
        const bool closed=t.own.close();retired=true;require(closed,"Attention resource retirement");
    }catch(...){if(!retired)t.own.close();throw;}
}
}
int main(int argc,char**argv) {
    if(argc==2&&!std::strcmp(argv[1],"--build-info")){
        std::puts("{\"synthetic\":true,\"GPU_used\":false,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"attention-fixed-shape\",\"exactness_class\":\"exact-to-parent\",\"independent_raw_FP64_diagnostic_only\":true,\"cases\":7,\"epochs\":2,\"timing_rounds\":6,\"warmup_rounds\":2,\"replays\":8}");return 0;}
    if(argc==2&&!std::strcmp(argv[1],"--check-half-converter")) {
        unsigned checked=0;
        for(unsigned bits=0;bits<65536;++bits) {
            const double value=lie_aq_reference_half(uint16_t(bits)),n=value*524288.0;
            if(!std::isfinite(n)||std::abs(n)>13107200||std::trunc(n)!=n)continue;
            const uint16_t wanted=value==0?0:uint16_t(bits);
            require(raw_half(int32_t(n))==wanted,"Attention half literal roundtrip");++checked;
        }
        require(raw_half(524544)==0x3c00&&raw_half(525056)==0x3c02&&raw_half(524545)==0x3c01&&raw_half(-524544)==0xbc00,"Attention half tie-to-even");
        std::printf("{\"passed\":true,\"GPU_used\":false,\"half_literal_roundtrips\":%u,\"independent_ties\":4}\n",checked);return 0;
    }
    if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
    const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);if(fd<0)return 2;
    gzFile f=gzdopen(fd,"wb1");if(!f){close(fd);return 2;}bool passed=false;
    try{hipDeviceProp_t p{};check(hipGetDeviceProperties(&p,0));require(!std::strncmp(p.gcnArchName,"gfx1151",7)&&p.warpSize==32,"Attention target");
        archive(f,"LIEAQF02",8);for(auto c:Cases)run_case(c,f);
        lie::qualify::capture_loaded_images(std::filesystem::current_path());passed=true;
    }catch(const std::exception&e){
        std::fprintf(stderr,"Attention qualifier: %s\n",e.what());
        if(!std::filesystem::exists("loaded-codeobjects.json"))try{
            lie::qualify::capture_loaded_images(std::filesystem::current_path());
        }catch(const std::exception&capture){std::fprintf(stderr,"Attention failure module capture: %s\n",capture.what());}
    }
    const bool saved=gzclose(f)==Z_OK;std::printf("{\"passed\":%s,\"synthetic\":true,\"model_inference\":false,\"cases\":7}\n",passed&&saved?"true":"false");return passed&&saved?0:1;
}
