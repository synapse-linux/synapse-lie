// SPDX-License-Identifier: MIT
// Qualification of the retained Gufo-derived top-k kernel; see gufo-NOTICE.
#include <hip/hip_runtime.h>
#include "lie/hip_qwen_token_ops.h"
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace {
constexpr unsigned capacity=9, experts=512, stride=513, used=10, guard=16;
constexpr std::uint32_t sentinel=0x7fc12345;
void require(bool x,const char* message) { if(!x) throw std::runtime_error(message); }
void check(hipError_t e) { if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
struct Buffer {
  std::uint32_t* raw{}; unsigned count;
  explicit Buffer(unsigned n):count(n+2*guard) { check(hipMalloc(&raw,count*4)); }
  ~Buffer() { if(raw) (void)hipFree(raw); }
  float* f() { return reinterpret_cast<float*>(raw+guard); }
  std::int32_t* i() { return reinterpret_cast<std::int32_t*>(raw+guard); }
  void put(const std::vector<std::uint32_t>& v) { require(v.size()==count,"Input count");check(hipMemcpy(raw,v.data(),count*4,hipMemcpyHostToDevice)); }
  std::vector<std::uint32_t> get() {std::vector<std::uint32_t> v(count);check(hipMemcpy(v.data(),raw,count*4,hipMemcpyDeviceToHost));return v;}
  void reset() {put(std::vector<std::uint32_t>(count,sentinel));}
};
std::uint32_t random(std::uint32_t& s) {s^=s<<13;s^=s>>17;s^=s<<5;return s;}
std::vector<std::uint32_t> inputs(unsigned pattern,unsigned salt) {
  std::vector<std::uint32_t> v(capacity*stride+2*guard,sentinel);
  std::uint32_t state=0x583711u+salt*7711u;
  for(unsigned r=0;r<capacity;++r) {
    for(unsigned e=0;e<experts;++e) {
      float x=0;
      switch(pattern) {
      case 0:x=0;break;
      case 1:x=float(int((e*37+r*63+salt*29)%512)-256)*0.125f;break;
      case 2:x=e==(r*73+salt*31)%512?0.0f:-1000.0f;break;
      case 3:x=float((e+r+salt)%4);break;
      case 4:x=float(int(random(state)%16384)-8192)*0.00390625f;break;
      case 5:x=1000.0f+float(int((e*137+r*23+salt*17)%512)-256)*0.125f;break;
      case 6:x=-1000.0f+float(int((e*19+r*41+salt*47)%512)-256)*0.125f;break;
      case 7:x=e<32?float((e+r+salt)%2)*0.5f:-20.0f;break;
      }
      v[guard+r*stride+e]=std::bit_cast<std::uint32_t>(x);
    }
    // Shared expert's gate must not enter the expert selection.
    v[guard+r*stride+512]=std::bit_cast<std::uint32_t>(10000.0f+float(r));
  }
  return v;
}
void launch(bool grouped,Buffer& x,Buffer& ids,Buffer& weights,unsigned rows,hipStream_t s) {
  if(grouped) require(lie_hip_qwen_router(x.f(),stride,ids.i(),weights.f(),rows,experts,used,s),"Grouped top-k rejected");
  else for(unsigned r=0;r<rows;++r)
    require(lie_hip_qwen_router(x.f()+r*stride,stride,ids.i()+r*used,weights.f()+r*used,1,experts,used,s),"Singleton top-k rejected");
  check(hipGetLastError());
}
void retain(std::FILE* file,unsigned pattern,unsigned rows,unsigned replay,unsigned stage,
            const std::vector<std::uint32_t>& a,const std::vector<std::uint32_t>& b) {
  require(a==b,"Bit parity failed");
  const std::uint32_t h[5]={pattern,rows,replay,stage,static_cast<unsigned>(a.size())};
  require(std::fwrite(h,sizeof h,1,file)==1&&std::fwrite(a.data(),4,a.size(),file)==a.size()&&
          std::fwrite(b.data(),4,b.size(),file)==b.size(),"Retention failed");
}
void boundary(const std::vector<std::uint32_t>& v,unsigned active) {
  for(unsigned i=0;i<v.size();++i)
    if(i<guard||i>=guard+active) require(v[i]==sentinel,"Guard/inactive-row write");
}
void assess(std::FILE* out,unsigned pattern,unsigned rows,unsigned replay,const std::vector<std::uint32_t>& input,
            Buffer& x,Buffer& ai,Buffer& aw,Buffer& bi,Buffer& bw) {
  auto a=ai.get(),b=bi.get(),c=aw.get(),d=bw.get();
  boundary(a,rows*used);boundary(b,rows*used);boundary(c,rows*used);boundary(d,rows*used);
  for(unsigned r=0;r<rows;++r) {
    float sum=0;
    for(unsigned j=0;j<used;++j) {
      unsigned k=guard+r*used+j;
      require(a[k]<experts,"Invalid expert index");
      for(unsigned k2=0;k2<j;++k2) require(a[k]!=a[guard+r*used+k2],"Duplicate expert");
      float f=std::bit_cast<float>(c[k]);require(std::isfinite(f)&&f>=0,"Invalid routing weight");sum+=f;
    }
    require(std::fabs(sum-1.0f)<0.00001f,"Invalid routing sum");
  }
  retain(out,pattern,rows,replay,0,a,b);retain(out,pattern,rows,replay,1,c,d);
  retain(out,pattern,rows,replay,2,input,x.get());
  auto wrong=b;wrong[guard]^=1;require(a!=wrong,"Oracle missed changed ID");
  wrong=d;wrong[guard]^=1;require(c!=wrong,"Oracle missed changed weight");
  std::printf("{\"pattern\":%u,\"rows\":%u,\"replay\":%u,\"bit_equal\":true,\"guards\":true,\"input_unchanged\":true,\"negative_controls\":2}\n",pattern,rows,replay);
}
}
int main(int argc,char** argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {std::puts("{\"synthetic\":true,\"target\":\"gfx1151\",\"operator\":\"router-topk-rows\",\"model_inference\":false}");return 0;}
  if(argc!=3||std::strcmp(argv[1],"--qualify")) return 2;
  std::FILE* out=std::fopen(argv[2],"wbx");if(!out)return 3;
  try {
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));require(std::strstr(prop.gcnArchName,"gfx1151")&&prop.warpSize==32,"Wrong device");
    hipStream_t stream{};check(hipStreamCreate(&stream));
    Buffer x(capacity*stride),ai(capacity*used),aw(capacity*used),bi(capacity*used),bw(capacity*used);
    for(unsigned rows=1;rows<=8;++rows) {
      for(unsigned pattern=0;pattern<8;++pattern) {
        auto input=inputs(pattern,0);x.put(input);ai.reset();aw.reset();bi.reset();bw.reset();
        launch(false,x,ai,aw,rows,stream);launch(true,x,bi,bw,rows,stream);check(hipStreamSynchronize(stream));
        assess(out,pattern,rows,0,input,x,ai,aw,bi,bw);
      }
      hipGraph_t graph{};hipGraphExec_t exec{};
      check(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
      launch(true,x,bi,bw,rows,stream);check(hipStreamEndCapture(stream,&graph));check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
      for(unsigned replay=1;replay<=3;++replay) {
        unsigned pattern=replay==3?7:replay;auto input=inputs(pattern,replay);x.put(input);
        ai.reset();aw.reset();bi.reset();bw.reset();launch(false,x,ai,aw,rows,stream);
        check(hipGraphLaunch(exec,stream));check(hipStreamSynchronize(stream));
        assess(out,pattern,rows,replay,input,x,ai,aw,bi,bw);
      }
      check(hipGraphExecDestroy(exec));check(hipGraphDestroy(graph));
    }
    require(!lie_hip_qwen_router(nullptr,stride,ai.i(),aw.f(),1,experts,used,stream),"Null input accepted");
    require(!lie_hip_qwen_router(x.f(),stride,ai.i(),aw.f(),0,experts,used,stream),"Empty rows accepted");
    check(hipStreamDestroy(stream));require(std::fclose(out)==0,"Retention close failed");out=nullptr;
    std::puts("{\"passed\":true,\"numeric_cases\":64,\"graph_replays\":24,\"full_array_pairs\":264,\"model_inference\":false,\"performance_assessed\":false}");return 0;
  } catch(const std::exception& e) {std::fprintf(stderr,"Qualification failed: %s\n",e.what());if(out)std::fclose(out);return 1;}
}
