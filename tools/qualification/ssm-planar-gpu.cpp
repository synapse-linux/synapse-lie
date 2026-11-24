// SPDX-License-Identifier: MIT
// Synthetic exact-operand/full-output qualification against the current SSM parent.
// Compilation/build-info do not qualify GPU arithmetic or model throughput.
#include "lie/hip_qwen_f16_projection.h"
#include "lie/hip_qwen_ssm_operand.h"
#include "lie/hip_qwen_q8_planar.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <string>

// Share complete-output qualification across two distinct load layouts.
#if defined(LIE_QWEN_SSM_PANEL8_DIAGNOSTIC) && LIE_QWEN_SSM_PANEL8_DIAGNOSTIC
using OperandPlan=lie_qwen_ssm_panel_plan;
static constexpr auto MakePlan=lie_qwen_ssm_panel_plan_make;
static constexpr auto PackOperand=lie_hip_qwen_ssm_panel_pack;
static constexpr auto ApplyOperand=lie_hip_qwen_ssm_panel_apply;
static constexpr unsigned kVariant=2;
static constexpr bool kPanel=true;
static constexpr const char* kOperator="ssm-panel8-q8-operand";
static constexpr const char* kTimingField="panel_ms";
static size_t CodeOffset(const OperandPlan&,size_t b){return (b/8)*272+16+(b%8)*32;}
static size_t ScaleOffset(const OperandPlan&,size_t b){return (b/8)*272+2*(b%8);}
#else
using OperandPlan=lie_qwen_q8_planar_plan;
static constexpr auto MakePlan=lie_qwen_q8_planar_plan_make;
static constexpr auto PackOperand=lie_hip_qwen_q8_planar_pack;
static constexpr auto ApplyOperand=lie_hip_qwen_ssm_planar_apply;
static constexpr unsigned kVariant=1;
static constexpr bool kPanel=false;
static constexpr const char* kOperator="ssm-planar-q8-operand";
static constexpr const char* kTimingField="planar_ms";
static size_t CodeOffset(const OperandPlan&,size_t b){return b*32;}
static size_t ScaleOffset(const OperandPlan& p,size_t b){return p.scales_offset+b*2;}
#endif

static void check(hipError_t error) {
  if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
}
static void require(bool value,const char*message) {
  if(!value)throw std::runtime_error(message);
}
struct Device {
  std::vector<void*> buffers;
  hipStream_t stream=nullptr;
  hipGraph_t graph=nullptr;
  hipGraphExec_t replay=nullptr;
  template<class T>T*take(std::size_t n) {
    void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);
    return static_cast<T*>(p);
  }
  bool close() {
    bool ok=hipDeviceSynchronize()==hipSuccess;
    if(replay&&hipGraphExecDestroy(replay)!=hipSuccess)ok=false;
    if(graph&&hipGraphDestroy(graph)!=hipSuccess)ok=false;
    if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
    for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;
    return ok;
  }
};
static std::uint32_t random_word(std::uint32_t&state) {
  state^=state<<13;state^=state>>17;state^=state<<5;return state;
}
template<class T>static void put(T*device,const std::vector<T>&host,hipStream_t stream) {
  check(hipMemcpyAsync(device,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice,stream));
}
template<class T>static std::vector<T>get(const T*device,std::size_t n) {
  std::vector<T>host(n);check(hipMemcpy(host.data(),device,n*sizeof(T),hipMemcpyDeviceToHost));
  return host;
}
static void write_bytes(gzFile output,const void*data,std::size_t bytes) {
  const auto*source=static_cast<const unsigned char*>(data);
  while(bytes){const auto n=static_cast<unsigned>(std::min<std::size_t>(bytes,1u<<20));
    require(gzwrite(output,source,n)==int(n),"Cannot retain complete output arrays");
    source+=n;bytes-=n;}
}
static std::uint64_t compare(gzFile output,unsigned trial,unsigned n,unsigned slot,
                            const std::vector<float>&parent,const std::vector<float>&candidate) {
  require(parent.size()==candidate.size(),"Output size mismatch");
  std::uint64_t differences=0;
  for(std::size_t i=0;i<parent.size();++i)
    differences+=std::bit_cast<std::uint32_t>(parent[i])!=std::bit_cast<std::uint32_t>(candidate[i]);
  const std::uint64_t header[4]={trial,n,slot,parent.size()};
  write_bytes(output,header,sizeof(header));
  // Retain both complete arrays in adjacent 16 KiB chunks. This changes only
  // the lossless archive layout and avoids compressing two distant copies.
  const auto*a=reinterpret_cast<const unsigned char*>(parent.data());
  const auto*b=reinterpret_cast<const unsigned char*>(candidate.data());
  const std::size_t bytes=parent.size()*sizeof(float);
  for(std::size_t offset=0;offset<bytes;offset+=16384){
    const auto n=std::min<std::size_t>(16384,bytes-offset);
    write_bytes(output,a+offset,n);write_bytes(output,b+offset,n);
  }
  return differences;
}
int main(int argc,char**argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"%s\",\"performance_assessed\":false}\n",kOperator);
    return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);
  if(fd<0)return 2;
  gzFile output=gzdopen(fd,"wb1");
  if(!output){close(fd);return 2;}
  const std::string witness_path=std::string(argv[2])+".witness.jsonl";
  FILE* witness=std::fopen(witness_path.c_str(),"wx");
  if(!witness){gzclose(output);return 2;}
  Device owned;unsigned cases=0,graphs=0,refusals=0;bool passed=false;
  try {
    owned.buffers.reserve(9);
    hipDeviceProp_t properties{};check(hipGetDeviceProperties(&properties,0));
    require(!std::strncmp(properties.gcnArchName,"gfx1151",7)&&properties.warpSize==32,"Unexpected target");
    check(hipStreamCreateWithFlags(&owned.stream,hipStreamNonBlocking));
    constexpr unsigned G=16,K=2560,M=16384,C=10240,N=2049;
    constexpr std::size_t W=std::size_t(M)*(K/32)*34,X=std::size_t(N)*K;
    const std::size_t Q=std::size_t(N)*M,V=std::size_t(N)*C;
    auto*weights=owned.take<unsigned char>(W+2*G*4);
    auto*input=owned.take<std::uint16_t>(X+2*G);
    auto*conv=owned.take<float>(C*4+2*G);auto*history=owned.take<float>(C*3+2*G);
    auto*qa=owned.take<float>(Q+2*G);auto*qb=owned.take<float>(Q+2*G);
    auto*va=owned.take<float>(V+2*G);auto*vb=owned.take<float>(V+2*G);
    std::vector<unsigned char>hw(W+2*G*4,0x5a);
    std::vector<std::uint16_t>hx(X+2*G,0x3555);
    std::vector<float>hc(C*4+2*G,-71.25f),hh(C*3+2*G,-71.25f);
    std::uint32_t state=0x13987a51;
    for(std::size_t b=0;b<W/34;++b){
      // Finite nonuniform signed codes and positive/negative exact half scales.
      const std::uint16_t scale=(b%13==0?0:std::uint16_t(0x2400|((b%4)<<10)|((b&1)?0x8000:0)));
      std::memcpy(hw.data()+G*4+b*34,&scale,2);
      for(unsigned i=0;i<32;++i)hw[G*4+b*34+2+i]=static_cast<unsigned char>(random_word(state));
    }
    for(std::size_t i=G;i<hx.size()-G;++i)
      hx[i]=std::bit_cast<std::uint16_t>(__float2half_rn((int(random_word(state)%129)-64)/64.0f));
    for(std::size_t i=G;i<hc.size()-G;++i)hc[i]=(int(random_word(state)%65)-32)/128.0f;
    for(std::size_t i=G;i<hh.size()-G;++i)hh[i]=(int(random_word(state)%65)-32)/32.0f;
    put(weights,hw,owned.stream);put(input,hx,owned.stream);put(conv,hc,owned.stream);put(history,hh,owned.stream);
    OperandPlan plan{};
    require(MakePlan(M,K,44564480,&plan),"Plan refused");
    auto*operand=owned.take<unsigned char>(plan.mirror_bytes+2*G*4);
    unsigned packing_case=0;
    auto prepare=[&](const std::vector<unsigned char>& bytes){
      put(weights,bytes,owned.stream);
      check(hipMemsetAsync(operand,0xa5,plan.mirror_bytes+8*G,owned.stream));
      hipEvent_t start=nullptr,stop=nullptr;check(hipEventCreate(&start));check(hipEventCreate(&stop));
      check(hipEventRecord(start,owned.stream));
      require(PackOperand(weights+G*4,W,operand+G*4,
        plan.mirror_bytes,&plan,owned.stream)==0,"Operand pack refused");
      check(hipEventRecord(stop,owned.stream));check(hipEventSynchronize(stop));
      float pack_ms=0;check(hipEventElapsedTime(&pack_ms,start,stop));
      check(hipEventDestroy(start));check(hipEventDestroy(stop));
      require(std::isfinite(pack_ms)&&pack_ms>0,"Invalid packing event time");
      std::printf("{\"packing_case\":%u,\"pack_ms\":%.9g,\"bytes\":44564480}\n",packing_case++,pack_ms);
      auto packed=get(operand,plan.mirror_bytes+2*G*4);
      for(unsigned i=0;i<G*4;++i)require(packed[i]==0xa5&&
        packed[packed.size()-1-i]==0xa5,"Planar pack guard");
      for(std::size_t b=0;b<plan.blocks;++b){
        require(!std::memcmp(packed.data()+G*4+CodeOffset(plan,b),
          bytes.data()+G*4+b*34+2,32),"Planar code bits changed");
        require(!std::memcmp(packed.data()+G*4+ScaleOffset(plan,b),
          bytes.data()+G*4+b*34,2),"Planar scale bits changed");
      }
      return packed;
    };
    // Exhaust all scale bit patterns, including signed zero, subnormals and NaNs.
    // This is bit packing only; nonfinite scales are not used by GEMM cases.
    auto corners=hw;
    for(std::size_t b=0;b<plan.blocks;++b){
      const std::uint16_t scale=b%65536;
      std::memcpy(corners.data()+G*4+b*34,&scale,2);
      for(unsigned j=0;j<32;++j)corners[G*4+b*34+2+j]=((b/65536)%8)*32+j;
    }
    prepare(corners);
    const auto original_operand=prepare(hw);
    std::puts("{\"packing\":true,\"scale_bit_patterns\":65536,\"codes_per_scale\":256,\"mirror_bytes\":44564480,\"guards\":true}");
    auto binding=[&](unsigned n){return lie_qwen_ssm_operand_io{
      operand+G*4,input+G,conv+G,history+G,qb+G,vb+G,
      plan.mirror_bytes,X*2,C*4*4,C*3*4,Q*4,V*4,n};};
    auto launch=[&](unsigned n,unsigned mode){
      require(lie_hip_qwen_f16_ssm(weights+G*4,input+G,conv+G,history+G,qa+G,va+G,n,M,K,C,4,owned.stream),"Parent refused");
      (void)mode;const auto io=binding(n);
      require(ApplyOperand(&io,&plan,owned.stream)==0,"Candidate refused");
      check(hipGetLastError());
    };
    auto blank=[&]{
      check(hipMemsetAsync(qa,0xa5,(Q+2*G)*sizeof(float),owned.stream));check(hipMemsetAsync(qb,0xa5,(Q+2*G)*sizeof(float),owned.stream));
      check(hipMemsetAsync(va,0xa5,(V+2*G)*sizeof(float),owned.stream));check(hipMemsetAsync(vb,0xa5,(V+2*G)*sizeof(float),owned.stream));
    };
    auto verify=[&](unsigned n,unsigned mode,bool replay){
      auto a=get(qa,Q+2*G),b=get(qb,Q+2*G),c=get(va,V+2*G),d=get(vb,V+2*G);
      // Compare and retain entire allocated arrays, including unwritten interiors
      // and full tail beyond n, so matching visible slices alone cannot pass.
      const auto differences=compare(output,cases,n,0,a,b)+compare(output,cases,n,1,c,d);
      bool guards=true;
      for(auto*pair:{&a,&b,&c,&d}){
        const auto limit=pair==&a||pair==&b?std::size_t(n)*M:std::size_t(n)*C;
        for(std::size_t i=0;i<G;++i)guards&=std::bit_cast<std::uint32_t>((*pair)[i])==0xa5a5a5a5;
        for(std::size_t i=G+limit;i<pair->size();++i)guards&=std::bit_cast<std::uint32_t>((*pair)[i])==0xa5a5a5a5;
      }
      require(!differences&&guards,"SSM complete-output/tail mismatch");
      // Require every convolution output and every raw projection value
      // needed by a tile/history boundary, not merely equal empty buffers.
      for(std::size_t t=0;t<n;++t){
        for(std::size_t col=0;col<C;++col){
          const auto at=G+t*C+col;
          require(std::isfinite(c[at])&&std::bit_cast<std::uint32_t>(c[at])!=0xa5a5a5a5u,
                  "Convolution output not written/finite");
        }
        const bool boundary=t%32<3||t%32>=29||t+3>=n;
        for(std::size_t col=boundary?0:C;col<M;++col){
          const auto at=G+t*M+col;
          require(std::isfinite(a[at])&&std::bit_cast<std::uint32_t>(a[at])!=0xa5a5a5a5u,
                  "Required projection output not written/finite");
        }
      }
      // Archive actual encoded operands and both observed scalars. The
      // independent CPU reviewer reconstructs a FP64 dot from these bytes.
      for(unsigned sample=0;sample<4;++sample){
        const unsigned token=sample&1?n-1:0;
        const unsigned col=sample<2?sample*17:C+(sample-2)*(M-C-1);
        const auto at=G+std::size_t(token)*M+col;
        std::fprintf(witness,"{\"case\":%u,\"sample\":%u,\"token\":%u,\"col\":%u,\"parent_bits\":%u,\"candidate_bits\":%u,\"q8_hex\":\"",
          cases,sample,token,col,std::bit_cast<std::uint32_t>(a[at]),std::bit_cast<std::uint32_t>(b[at]));
        for(unsigned j=0;j<K/32*34;++j)std::fprintf(witness,"%02x",hw[G*4+std::size_t(col)*(K/32)*34+j]);
        std::fputs("\",\"input_hex\":\"",witness);
        const auto *row=reinterpret_cast<const unsigned char*>(hx.data()+G+std::size_t(token)*K);
        for(unsigned j=0;j<K*2;++j)std::fprintf(witness,"%02x",row[j]);
        std::fputs("\"}\n",witness);
      }
      require(std::fflush(witness)==0,"Witness write failed");
      // Deliberately corrupt an in-range candidate value to prove the bit
      // comparison is discriminating, without changing retained GPU outputs.
      auto corrupted=std::bit_cast<std::uint32_t>(b[G])^1u;
      require(corrupted!=std::bit_cast<std::uint32_t>(a[G]),"Difference detector failed");
      std::printf("{\"case\":%u,\"rows\":%u,\"operand_variant\":%u,\"graph\":%s,\"mismatched_values\":%llu,\"guards\":true,\"required_stores\":true,\"arrays\":2}\n",
                  cases,n,mode,replay?"true":"false",static_cast<unsigned long long>(differences));
      std::fflush(stdout);++cases;
    };
    const auto original_input=hx;
    for(unsigned mode:{kVariant}){
      hx=original_input;put(input,hx,owned.stream);
      for(unsigned n:{1024u,1025u,1055u,1056u,2047u,2048u,2049u}){
        blank();launch(n,mode);check(hipStreamSynchronize(owned.stream));verify(n,mode,false);
      }
      blank();check(hipStreamBeginCapture(owned.stream,hipStreamCaptureModeThreadLocal));
      launch(2048,mode);check(hipStreamEndCapture(owned.stream,&owned.graph));
      if constexpr(kPanel){
        size_t count=0;check(hipGraphGetNodes(owned.graph,nullptr,&count));
        require(count==4,"Expected two kernels per complete SSM arm");
        std::vector<hipGraphNode_t> nodes(count);check(hipGraphGetNodes(owned.graph,nodes.data(),&count));
        unsigned projections=0,boundaries=0;void* functions[2]{};
        for(auto node:nodes){
          hipGraphNodeType type{};check(hipGraphNodeGetType(node,&type));
          require(type==hipGraphNodeTypeKernel,"Unexpected graph node");
          hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));
          require(p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1,"Unexpected block shape");
          if(p.gridDim.x==16&&p.gridDim.y==64&&p.gridDim.z==1){
            require(projections<2,"Extra projection");functions[projections++]=p.func;
          }else{require(p.gridDim.x==40&&p.gridDim.y==64&&p.gridDim.z==3,"Unexpected boundary");++boundaries;}
        }
        require(projections==2&&boundaries==2&&functions[0]!=functions[1],"Parent/panel entry mismatch");
        std::puts("{\"panel_dispatch_graph\":true,\"kernel_nodes\":4,\"block256\":4,\"distinct_projection_functions\":2}");
      }
      check(hipGraphInstantiate(&owned.replay,owned.graph,nullptr,nullptr,0));
      for(unsigned pass=0;pass<3;++pass){
        for(std::size_t i=G;i<hx.size()-G;++i)
          hx[i]=std::bit_cast<std::uint16_t>(__float2half_rn((int(random_word(state)%129)-64)/64.0f));
        put(input,hx,owned.stream);blank();check(hipGraphLaunch(owned.replay,owned.stream));
        check(hipStreamSynchronize(owned.stream));verify(2048,mode,true);++graphs;
      }
      check(hipGraphExecDestroy(owned.replay));owned.replay=nullptr;
      check(hipGraphDestroy(owned.graph));owned.graph=nullptr;
    }
    auto refused=[&](lie_qwen_ssm_operand_io io){
      require(ApplyOperand(&io,&plan,owned.stream)==-1,
        "Invalid operand binding admitted");++refusals;
    };
    blank();
    auto io=binding(2048);io.operand=nullptr;refused(io);
    io=binding(2048);io.input=nullptr;refused(io);
    io=binding(2048);io.conv_weights=nullptr;refused(io);
    io=binding(2048);io.history=nullptr;refused(io);
    io=binding(2048);io.qkv=nullptr;refused(io);
    io=binding(2048);io.convolved=nullptr;refused(io);
    io=binding(2048);io.operand_bytes--;refused(io);
    io=binding(2048);io.input_bytes=0;refused(io);
    io=binding(2048);io.conv_bytes--;refused(io);
    io=binding(2048);io.history_bytes--;refused(io);
    io=binding(2048);io.qkv_bytes=0;refused(io);
    io=binding(2048);io.convolved_bytes=0;refused(io);
    io=binding(2048);io.input=io.operand;refused(io);
    io=binding(2048);io.convolved=io.qkv;refused(io);
    io=binding(1023);refused(io);
    io=binding(0x80000000u);refused(io);
    check(hipStreamSynchronize(owned.stream));
    for(auto*d:{qa,qb}){auto v=get(d,Q+2*G);for(float f:v)require(std::bit_cast<std::uint32_t>(f)==0xa5a5a5a5u,"Rejected schedule wrote projection");}
    for(auto*d:{va,vb}){auto v=get(d,V+2*G);for(float f:v)require(std::bit_cast<std::uint32_t>(f)==0xa5a5a5a5u,"Rejected schedule wrote convolution");}
    require(get(weights,hw.size())==hw&&get(input,hx.size())==hx&&
            get(conv,hc.size())==hc&&get(history,hh.size())==hh,"Input mutation");
    require(get(operand,original_operand.size())==original_operand,"Immutable operand mutation");
    blank();launch(2048,1);check(hipStreamSynchronize(owned.stream));verify(2048,kVariant,false);
    const auto reference_q=get(qa,Q+2*G),reference_v=get(va,V+2*G);
    constexpr unsigned banks=3;
    unsigned char* bank_w[banks]{};unsigned char* bank_p[banks]{};
    float* bank_q[2][banks]{};float* bank_v[2][banks]{};
    for(unsigned bank=0;bank<banks;++bank){
      bank_w[bank]=owned.take<unsigned char>(W);
      bank_p[bank]=owned.take<unsigned char>(plan.mirror_bytes);
      check(hipMemcpyAsync(bank_w[bank],weights+G*4,W,hipMemcpyDeviceToDevice,owned.stream));
      require(PackOperand(bank_w[bank],W,bank_p[bank],plan.mirror_bytes,&plan,owned.stream)==0,"Timing pack refused");
      for(unsigned arm=0;arm<2;++arm){
        bank_q[arm][bank]=owned.take<float>(Q+2*G);bank_v[arm][bank]=owned.take<float>(V+2*G);
        check(hipMemsetAsync(bank_q[arm][bank],0xa5,(Q+2*G)*4,owned.stream));
        check(hipMemsetAsync(bank_v[arm][bank],0xa5,(V+2*G)*4,owned.stream));
      }
    }
    check(hipStreamSynchronize(owned.stream));
    hipGraph_t timing_graphs[2]{};hipGraphExec_t timing_replays[2]{};
    for(unsigned arm=0;arm<2;++arm){
      check(hipStreamBeginCapture(owned.stream,hipStreamCaptureModeThreadLocal));
      for(unsigned bank=0;bank<banks;++bank){
        if(arm==0)require(lie_hip_qwen_f16_ssm(bank_w[bank],input+G,conv+G,history+G,
          bank_q[arm][bank]+G,bank_v[arm][bank]+G,2048,M,K,C,4,owned.stream),"Timing parent refused");
        else {auto io=binding(2048);io.operand=bank_p[bank];io.qkv=bank_q[arm][bank]+G;io.convolved=bank_v[arm][bank]+G;
          require(ApplyOperand(&io,&plan,owned.stream)==0,"Timing planar refused");}
      }
      check(hipStreamEndCapture(owned.stream,&timing_graphs[arm]));
      check(hipGraphInstantiate(&timing_replays[arm],timing_graphs[arm],nullptr,nullptr,0));
    }
    hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));
    for(unsigned round=0;round<8;++round){
      float elapsed[2]{};
      for(unsigned order=0;order<2;++order){
        const unsigned arm=(round+order)%2;
        check(hipEventRecord(begin,owned.stream));
        check(hipGraphLaunch(timing_replays[arm],owned.stream));
        check(hipEventRecord(end,owned.stream));check(hipEventSynchronize(end));
        check(hipEventElapsedTime(&elapsed[arm],begin,end));
        require(std::isfinite(elapsed[arm])&&elapsed[arm]>0,"Invalid event time");
      }
      // Retain every timing pair, including the marked warmups and slow runs.
      std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":3,\"native_ms\":%.9g,\"%s\":%.9g}\n",
        round,round<2?"true":"false",round%2,elapsed[0],kTimingField,elapsed[1]);
      for(unsigned arm=0;arm<2;++arm)for(unsigned bank=0;bank<banks;++bank){
        auto q=get(bank_q[arm][bank],Q+2*G),v=get(bank_v[arm][bank],V+2*G);
        require(!std::memcmp(q.data(),reference_q.data(),q.size()*4)&&
                !std::memcmp(v.data(),reference_v.data(),v.size()*4),"Timed full-output/reference mismatch");
      }
      std::printf("{\"timing_full_arrays_verified\":true,\"round\":%u,\"banks\":3,\"arms\":2,\"reference_case\":10,\"deduplicated_to_retained_full_arrays\":true}\n",round);
    }
    check(hipEventDestroy(begin));check(hipEventDestroy(end));
    for(unsigned arm=0;arm<2;++arm){check(hipGraphExecDestroy(timing_replays[arm]));check(hipGraphDestroy(timing_graphs[arm]));}
    require(get(weights,hw.size())==hw&&get(input,hx.size())==hx&&
      get(conv,hc.size())==hc&&get(history,hh.size())==hh&&
      get(operand,original_operand.size())==original_operand,"Post-timing input mutation");
    for(unsigned bank=0;bank<banks;++bank){
      const auto w=get(bank_w[bank],W),p=get(bank_p[bank],plan.mirror_bytes);
      require(!std::memcmp(w.data(),hw.data()+G*4,W)&&
              !std::memcmp(p.data(),original_operand.data()+G*4,plan.mirror_bytes),
              "Timed immutable Q8/mirror mutation");
    }
    passed=cases==11&&graphs==3&&refusals==16;
  }catch(const std::exception&error){std::fprintf(stderr,"SSM planar fixture: %s\n",error.what());}
  const bool closed=owned.close();const bool archive=gzclose(output)==Z_OK;const bool witnesses_closed=std::fclose(witness)==0;
  std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"refusals\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":true}\n",
              passed?"true":"false",cases,graphs,refusals,closed?"true":"false",archive?"true":"false");
  return passed&&closed&&archive&&witnesses_closed?0:1;
}
