// SPDX-License-Identifier: MIT
// Fixed operands: actual provider native singleton and grouped shared Q8 chain.
// No model execution, timing claim, alternate arithmetic or hidden tolerance.
#include "lie/hip_qwen_vector.h"
#include <hip/hip_runtime_api.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned K = 2560, Mid = 640, MaxRows = 8, Guard = 64;
constexpr float Canary = -83.125f;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
struct Resources {
  std::vector<void*> buffers;
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t executable = nullptr;
  std::uint8_t* take(std::size_t bytes) {
    void* p = nullptr; check(hipMalloc(&p, bytes)); buffers.push_back(p);
    return static_cast<std::uint8_t*>(p);
  }
  bool close_graph() {
    bool ok = true;
    if (executable) { ok = hipGraphExecDestroy(executable) == hipSuccess; executable = nullptr; }
    if (graph) { ok = hipGraphDestroy(graph) == hipSuccess && ok; graph = nullptr; }
    return ok;
  }
  bool close() {
    bool ok = hipDeviceSynchronize() == hipSuccess;
    ok = close_graph() && ok;
    if (stream) ok = hipStreamDestroy(stream) == hipSuccess && ok;
    for (void* p : buffers) ok = hipFree(p) == hipSuccess && ok;
    return ok;
  }
};
void put(std::uint8_t* p, const std::vector<std::uint8_t>& v) {
  check(hipMemcpy(p, v.data(), v.size(), hipMemcpyHostToDevice));
}
std::vector<std::uint8_t> get(const std::uint8_t* p, std::size_t bytes) {
  std::vector<std::uint8_t> v(bytes);
  check(hipMemcpy(v.data(), p, bytes, hipMemcpyDeviceToHost)); return v;
}
std::uint32_t random(std::uint32_t& v) { v ^= v<<13; v ^= v>>17; v ^= v<<5; return v; }
double half(const std::uint8_t* p) {
  std::uint16_t b; std::memcpy(&b, p, 2);
  unsigned e=(b>>10)&31, f=b&1023;
  double v=e?std::ldexp(1.0+f/1024.0,int(e)-15):std::ldexp(double(f),-24);
  return b&0x8000?-v:v;
}
float load_float(const std::uint8_t* p) { float v; std::memcpy(&v,p,4); return v; }
void store_float(std::uint8_t* p,float v) { std::memcpy(p,&v,4); }
std::size_t differences(const std::vector<std::uint8_t>& a,const std::vector<std::uint8_t>& b) {
  require(a.size()==b.size(),"Array size mismatch");
  std::size_t n=0;for(std::size_t i=0;i<a.size();++i)n+=a[i]!=b[i];return n;
}
struct Chain {
  std::uint8_t* p[4]{};
};
void launch(bool grouped,const std::uint8_t* up,const std::uint8_t* gate,
            const std::uint8_t* down,const float* input,const Chain& out,
            unsigned rows,std::size_t in_stride,std::size_t mid_stride,hipStream_t stream) {
  const unsigned step=grouped?rows:1;
  for(unsigned r=0;r<rows;r+=step) {
    auto* qin=out.p[0]+Guard+r*in_stride;
    auto* mid=reinterpret_cast<float*>(out.p[1]+Guard)+r*Mid;
    auto* qmid=out.p[2]+Guard+r*mid_stride;
    auto* result=reinterpret_cast<float*>(out.p[3]+Guard)+r*K;
    require(!lie_hip_qwen_quantize_q8_1_native(input+r*K,qin,step,K,stream),"Input quantization failed");
    require(!lie_hip_qwen_q8_vector_native(up,gate,qin,mid,Mid,step,K,stream),"Gated shared projection failed");
    require(!lie_hip_qwen_quantize_q8_1_native(mid,qmid,step,Mid,stream),"Intermediate quantization failed");
    require(!lie_hip_qwen_q8_vector_native(down,nullptr,qmid,result,K,step,Mid,stream),"Shared down failed");
  }
  check(hipGetLastError());
}
unsigned oracle(const std::vector<std::uint8_t>& weights,const std::vector<std::uint8_t>& quant,
                const std::vector<std::uint8_t>& output,unsigned rows,std::size_t stride) {
  unsigned failed=0;
  for(unsigned r=0;r<rows;++r)for(unsigned m:{0u,1u,1279u,2559u}) {
    double sum=0,magnitude=0;
    for(unsigned b=0;b<Mid/32;++b) {
      const auto* w=weights.data()+Guard+(m*(Mid/32)+b)*34;
      const auto* x=quant.data()+Guard+r*stride+b*36;
      const double scale=half(w)*half(x);
      for(unsigned k=0;k<32;++k) {
        const double v=scale*std::bit_cast<std::int8_t>(w[2+k])*std::bit_cast<std::int8_t>(x[4+k]);
        sum+=v;magnitude+=std::abs(v);
      }
    }
    failed+=std::abs(double(load_float(output.data()+Guard+(r*K+m)*4))-sum)>8e-6*magnitude+1e-8;
  }
  return failed;
}
}

int main(int argc,char**argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
    std::puts("{\"synthetic\":true,\"target\":\"gfx1151\",\"operator\":\"shared-q8-chain\",\"model_inference\":false}");return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  std::FILE* file=std::fopen(argv[2],"wbx");if(!file)return 2;
  Resources res;unsigned cases=0,graphs=0,failed=0;bool complete=false,immutable=true,detector=false;
  try {
    res.buffers.reserve(12);
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Requires gfx1151 wave32");
    check(hipStreamCreateWithFlags(&res.stream,hipStreamNonBlocking));
    lie_qwen_q8_1_plan a{},b{};
    require(lie_qwen_q8_1_contiguous(MaxRows,K,&a)&&lie_qwen_q8_1_contiguous(MaxRows,Mid,&b),"Invalid frozen shapes");
    const std::size_t strides[4]={a.bytes/MaxRows,Mid*4,b.bytes/MaxRows,K*4};
    std::vector<std::uint8_t> blank[4];Chain scalar,grouped;
    for(unsigned s=0;s<4;++s) {
      blank[s].assign(MaxRows*strides[s]+2*Guard,0xa5);
      if(s==1||s==3)for(std::size_t i=0;i<blank[s].size();i+=4)store_float(blank[s].data()+i,Canary);
      scalar.p[s]=res.take(blank[s].size());grouped.p[s]=res.take(blank[s].size());
    }
    const std::size_t weight_bytes=K*Mid/32*34;
    std::vector<std::uint8_t> up(weight_bytes+2*Guard),gate(up.size()),down(up.size()),x(MaxRows*K*4+2*Guard,0xa5);
    auto* du=res.take(up.size());auto* dg=res.take(gate.size());auto* dd=res.take(down.size());auto* dx=res.take(x.size());
    auto fill=[&](unsigned pattern) {
      std::uint32_t seed=0xb41a753u+pattern*173u;
      for(auto* w:{&up,&gate,&down}) {
        std::fill(w->begin(),w->end(),0xa5);
        for(std::size_t i=Guard;i<Guard+weight_bytes;i+=34) {
          const auto q=random(seed);
          const __half scale=__float2half(float(1+(q%8))/32768.0f);
          std::memcpy(w->data()+i,&scale,2);
          for(unsigned k=0;k<32;++k)(*w)[i+2+k]=static_cast<std::uint8_t>(random(seed)>>24);
          if(pattern==0)std::memset(w->data()+i,0,34);
          if(pattern==4) { const std::uint16_t sub=1+(q%1023);std::memcpy(w->data()+i,&sub,2); }
        }
      }
      for(unsigned i=0;i<MaxRows*K;++i) {
        const auto q=random(seed);float value=float(int(q%8193)-4096)/1024.0f;
        if(pattern==1)value=float(int(i%127)-63)*0.03125f;
        if(pattern==2&&i%17)value=0;
        if(pattern==3)value=i%2?-4.0f:4.0f;
        if(pattern==5)value=std::copysign(0.0f,value);
        if(pattern==6) { const float ties[]={-127,127,-1.5f,1.5f,-0.5f,0.5f,0,-0.0f};value=ties[i%8]; }
        if(pattern==7)value=std::ldexp(value,-int(i/K));
        if(pattern==8)value*=0.00001f;
        if(pattern==9)value=(i%3?1.0f:1e-5f)*(i/K+1);
        if(pattern==10)value=(i/32)%3?0.0f:value;
        store_float(x.data()+Guard+i*4,value);
      }
      put(du,up);put(dg,gate);put(dd,down);put(dx,x);
    };
    auto verify=[&](unsigned pattern,unsigned rows,unsigned replay) {
      unsigned oracle_failed=0;bool guards=true,finite=true;std::size_t diff=0;
      std::vector<std::uint8_t> sa[4],ga[4];
      for(unsigned s=0;s<4;++s) {
        sa[s]=get(scalar.p[s],blank[s].size());ga[s]=get(grouped.p[s],blank[s].size());
        diff+=differences(sa[s],ga[s]);
        for(std::size_t i=0;i<blank[s].size();++i)if(i<Guard||i>=Guard+rows*strides[s])guards&=sa[s][i]==blank[s][i]&&ga[s][i]==blank[s][i];
        if(s==1||s==3)for(std::size_t i=Guard;i<Guard+rows*strides[s];i+=4)finite&=std::isfinite(load_float(sa[s].data()+i))&&std::isfinite(load_float(ga[s].data()+i));
        const std::uint32_t header[6]={pattern,rows,replay,s,s%2?4u:1u,static_cast<std::uint32_t>(sa[s].size())};
        require(std::fwrite(header,sizeof(header),1,file)==1&&std::fwrite(sa[s].data(),1,sa[s].size(),file)==sa[s].size()&&std::fwrite(ga[s].data(),1,ga[s].size(),file)==ga[s].size(),"Retention failed");
      }
      oracle_failed=oracle(down,sa[2],sa[3],rows,strides[2])+oracle(down,ga[2],ga[3],rows,strides[2]);
      if(!detector) { auto bad=ga[3];bad[Guard]^=1;detector=differences(sa[3],bad)!=differences(sa[3],ga[3]); }
      immutable&=get(du,up.size())==up&&get(dg,gate.size())==gate&&get(dd,down.size())==down&&get(dx,x.size())==x;
      failed+=diff!=0||!guards||!finite||oracle_failed!=0;
      std::printf("{\"pattern\":%u,\"rows\":%u,\"replay\":%u,\"different_bytes\":%zu,\"guards\":%s,\"finite\":%s,\"fp64_failed\":%u}\n",pattern,rows,replay,diff,guards?"true":"false",finite?"true":"false",oracle_failed);
      std::fflush(stdout);
    };
    auto launch_pair=[&](unsigned rows) {
      launch(false,du+Guard,dg+Guard,dd+Guard,reinterpret_cast<float*>(dx+Guard),scalar,rows,strides[0],strides[2],res.stream);
      launch(true,du+Guard,dg+Guard,dd+Guard,reinterpret_cast<float*>(dx+Guard),grouped,rows,strides[0],strides[2],res.stream);
    };
    for(unsigned pattern=0;pattern<12;++pattern) {
      fill(pattern);
      for(unsigned rows=2;rows<=MaxRows;++rows) {
        for(unsigned s=0;s<4;++s){put(scalar.p[s],blank[s]);put(grouped.p[s],blank[s]);}
        launch_pair(rows);check(hipStreamSynchronize(res.stream));verify(pattern,rows,0);++cases;
      }
    }
    for(unsigned rows=2;rows<=MaxRows;++rows) {
      check(hipStreamBeginCapture(res.stream,hipStreamCaptureModeThreadLocal));
      launch_pair(rows);check(hipStreamEndCapture(res.stream,&res.graph));
      check(hipGraphInstantiate(&res.executable,res.graph,nullptr,nullptr,0));
      for(unsigned replay=1;replay<=3;++replay) {
        fill(11+replay);
        for(unsigned s=0;s<4;++s){put(scalar.p[s],blank[s]);put(grouped.p[s],blank[s]);}
        check(hipGraphLaunch(res.executable,res.stream));check(hipStreamSynchronize(res.stream));verify(12,rows,replay);++graphs;
      }
      require(res.close_graph(),"Graph retirement failed");
    }
    complete=true;
  }catch(const std::exception& e){std::fprintf(stderr,"Shared Q8 qualification: %s\n",e.what());}
  const bool saved=std::fclose(file)==0,retired=res.close();
  const bool passed=saved&&retired&&complete&&cases==84&&graphs==21&&!failed&&immutable&&detector;
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"failed_cases\":%u,\"detector_verified\":%s,\"inputs_unchanged\":%s,\"retired\":%s,\"passed\":%s}\n",complete?"true":"false",cases,graphs,failed,detector?"true":"false",immutable?"true":"false",retired?"true":"false",passed?"true":"false");
  return passed?0:1;
}
